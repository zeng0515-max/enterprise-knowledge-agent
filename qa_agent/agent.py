"""ReAct Agent：基于LangChain ReAct架构的智能问答代理

核心特性：
- 集成阿里云百炼qwen3.7-max LLM
- 自动加载tools.py中全部工具
- 严格遵循工具触发规则(trigger_rule)
- 内置结果反思机制（基础骨架：只做工具结果非空/非错误判定，不是 LLM 质量打分）
- 支持普通问答与SSE真流式输出（LLM .astream 增量下发，不先缓冲完整答案）
- 线程安全的会话记忆管理（条数上限 + 空闲 TTL 淘汰）
- 完整ReAct执行链路日志（便于调试工具调用行为）
"""
import os
import time
import asyncio
import functools
import threading
import logging
from typing import AsyncGenerator, Optional, Dict, Any, List, Tuple
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, ToolMessage, BaseMessage
)

from .tools import get_mcp_tools, call_tool
from .logger import log_model_call, log_qa, log_react_step, Timer

load_dotenv(override=False)

# -------------------------- 配置参数 --------------------------
MODEL_NAME = os.getenv("MODEL_NAME", "qwen3.7-max")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "60"))  # 单次LLM调用超时（秒）
AGENT_TIMEOUT = int(os.getenv("AGENT_TIMEOUT", "120"))  # 普通问答整体超时（秒）
MAX_ITERATIONS = 5  # ReAct最大迭代次数
MAX_HISTORY = 20  # 最大历史消息数
# 内存会话缓存条数上限（不是并发会话数，并发受线程池 max_workers 限制）
MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "1000"))
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", "3600"))  # 会话空闲过期时间（秒）
MAX_RESPONSE_LENGTH = 50000  # 最大响应长度
MAX_TOOL_OUTPUT_LENGTH = 8000  # 单个工具结果最多回填给 LLM 的字符数

# -------------------------- 系统Prompt：强化ReAct逻辑 --------------------------
# Git 写工具默认被 ALLOW_GIT_MODIFICATIONS=False 禁用，因此默认提示词里不列它们，
# 避免模型反复发起必然失败的调用。可通过 _build_system_prompt() 动态附加。
_SYSTEM_PROMPT_HEAD = (
    "你是一个严格遵循工具使用规则的智能助手。\n\n"
    "【核心指令】\n"
    "1. **必须使用工具**：当遇到以下场景，禁止直接回答，必须调用对应工具：\n"
    "   - 涉及知识库内容、文档查询、信息检索 → 调用 knowledge_base_search\n"
    "   - 涉及数学计算、公式求解、数值运算 → 调用 math_calculation\n"
    "   - 需要读取文件内容 → 调用 file_read\n"
    "   - 询问当前时间、日期 → 调用 get_current_time\n"
    "   - 涉及Git仓库操作、版本控制 → 调用相应的git_*工具\n"
    "2. **禁止凭空回答**：对于需要工具获取的信息，绝不依靠内部知识猜测\n"
    "3. **反思机制**：工具调用后评估结果是否足够回答问题，不足则继续调用\n"
    "4. **回答格式**：语言简洁，使用中文，避免markdown格式\n\n"
    "【可用工具】\n"
    "- knowledge_base_search(query, k): 检索知识库\n"
    "- math_calculation(expression): 数学计算\n"
    "- file_read(file_path): 读取文件\n"
    "- get_current_time(format): 获取当前时间\n"
    "- upload_pdf(file_bytes, file_name): 上传PDF\n"
    "- rebuild_knowledge_base(): 重建知识库\n"
    "- get_system_health(): 检查系统健康\n"
    "- get_system_stats(): 获取系统统计\n"
    "【Git工具（只读）】\n"
    "- git_status(repo_path): 查看Git仓库状态\n"
    "- git_log(repo_path, max_entries): 查看提交日志\n"
    "- git_diff(repo_path, file_path): 查看文件差异\n"
    "- git_branch(repo_path, all): 列出分支\n"
    "- git_show(repo_path, commit_hash): 查看提交详情\n"
    "- git_stash_list(repo_path): 查看暂存列表\n"
    "- git_remote(repo_path): 查看远程仓库配置\n"
    "- git_tag(repo_path): 查看标签列表\n"
)

_SYSTEM_PROMPT_GIT_MODIFY = (
    "【Git工具（修改）】\n"
    "- git_add(repo_path, file_path): 添加文件到暂存区\n"
    "- git_commit(repo_path, message): 提交更改\n"
    "- git_pull(repo_path, remote, branch): 拉取远程更新\n"
    "- git_push(repo_path, remote, branch): 推送提交\n"
    "- git_checkout(repo_path, branch): 切换分支\n"
    "- git_stash(repo_path, message): 暂存更改\n"
    "- git_stash_pop(repo_path, stash_index): 恢复暂存的更改\n"
)

_SYSTEM_PROMPT_TAIL = "\n【输出格式】\n直接输出答案，不需要解释思考过程。"


def _git_modifications_enabled() -> bool:
    """读取 Git 写工具开关（延迟导入，避免循环依赖）。"""
    try:
        from .git_tools import ALLOW_GIT_MODIFICATIONS
        return bool(ALLOW_GIT_MODIFICATIONS)
    except Exception:
        return False


def _build_system_prompt() -> str:
    """按当前 Git 写工具开关动态生成系统提示词。"""
    prompt = _SYSTEM_PROMPT_HEAD
    if _git_modifications_enabled():
        prompt += _SYSTEM_PROMPT_GIT_MODIFY
    return prompt + _SYSTEM_PROMPT_TAIL


# 默认提示词（Git 写工具禁用时）保留为常量，便于外部读取/断言
SYSTEM_PROMPT = _build_system_prompt()

# -------------------------- 线程池配置 --------------------------
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="agent")

# -------------------------- 会话记忆管理（条数上限 + 空闲 TTL） --------------------------
# session_id -> (last_access_monotonic, messages)
_session_store: Dict[str, Tuple[float, List[BaseMessage]]] = {}
_session_lock = threading.Lock()


def _session_ttl() -> float:
    """运行时读取 TTL，便于配置/测试覆盖。"""
    return float(SESSION_TTL_SECONDS)


def _evict_locked(now: float) -> None:
    """清理空闲超时的会话（调用方需持锁）。"""
    ttl = _session_ttl()
    if ttl <= 0:
        return
    expired = [sid for sid, (ts, _) in _session_store.items() if now - ts > ttl]
    for sid in expired:
        _session_store.pop(sid, None)


def get_history(session_id: str) -> List[BaseMessage]:
    """获取会话历史（线程安全；读取会刷新空闲计时）"""
    now = time.monotonic()
    with _session_lock:
        _evict_locked(now)
        entry = _session_store.get(session_id)
        if entry is None:
            return []
        ts, messages = entry
        ttl = _session_ttl()
        if ttl > 0 and now - ts > ttl:
            _session_store.pop(session_id, None)
            return []
        # 刷新空闲计时（滑动 TTL）
        _session_store[session_id] = (now, messages)
        return list(messages)


def save_history(session_id: str, messages: List[BaseMessage]):
    """保存会话历史（线程安全；超条数上限时淘汰最久未访问的会话）"""
    now = time.monotonic()
    with _session_lock:
        _evict_locked(now)

        if len(_session_store) >= MAX_SESSIONS and session_id not in _session_store:
            overflow = len(_session_store) - MAX_SESSIONS + 1
            oldest = sorted(
                _session_store.items(), key=lambda item: item[1][0]
            )[:overflow]
            for key, _ in oldest:
                _session_store.pop(key, None)

        # 过滤有效消息并限制数量
        history = [
            msg for msg in messages
            if isinstance(msg, (HumanMessage, AIMessage))
            and not (isinstance(msg, AIMessage) and msg.tool_calls)
        ]
        _session_store[session_id] = (now, history[-MAX_HISTORY:])


def clear_session(session_id: str):
    """清除会话（线程安全）"""
    with _session_lock:
        _session_store.pop(session_id, None)


def session_cache_size() -> int:
    """当前缓存中的会话条数（用于监控/测试）。"""
    with _session_lock:
        return len(_session_store)


# -------------------------- LLM初始化 --------------------------
_llm = None
_tools = None
_tool_map = None
_init_lock = threading.Lock()
_init_done = threading.Event()


def _init():
    """初始化LLM和工具（线程安全）"""
    global _llm, _tools, _tool_map
    if _init_done.is_set():
        return
    with _init_lock:
        if _init_done.is_set():
            return

        # 创建LLM实例（阿里云百炼qwen3.7-max）
        llm_kwargs: Dict[str, Any] = dict(
            model=MODEL_NAME,
            temperature=0.1,
            api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url=os.getenv("OPENAI_BASE_URL", ""),
            streaming=False,
            timeout=LLM_TIMEOUT,
            max_retries=2,
        )
        # 尽量让流式调用返回 usage（旧版 langchain-openai 没有该字段则跳过）
        if "stream_usage" in getattr(ChatOpenAI, "model_fields", {}):
            llm_kwargs["stream_usage"] = True
        _llm = ChatOpenAI(**llm_kwargs)

        # 加载工具
        _tools = get_mcp_tools()
        _tool_map = {t.name: t for t in _tools}

        _init_done.set()


def initialize() -> None:
    """显式初始化 LLM 与工具（供应用启动预热调用）。

    `_init()` 内部会构造 ChatOpenAI 并加载全部工具，属于阻塞操作；
    异步路径请通过 ``await asyncio.to_thread(initialize)`` 调用，
    避免首次流式请求在事件循环上阻塞。
    """
    _init()


def _extract_tokens(response) -> Tuple[int, int]:
    """提取token使用量"""
    usage = getattr(response, "usage_metadata", None)
    if usage:
        return usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    if hasattr(response, "token_usage"):
        tu = response.token_usage
        if tu:
            return tu.get("prompt_tokens", 0), tu.get("completion_tokens", 0)
    return 0, 0


# -------------------------- 工具调用与反思机制 --------------------------
def _reflect_on_result(question: str, tool_results: List[str]) -> bool:
    """反思工具调用结果是否足够回答问题

    说明：这是基础骨架，只判断工具结果是否为「非空且非错误提示」，
    不代表对回答质量或相关性的 LLM 打分。
    """
    if not tool_results:
        return False

    # 检查是否包含有效信息
    for result in tool_results:
        if result and result not in ["未找到", "不存在", "失败", "错误", "无效"]:
            return True

    return False


def _truncate_tool_output(text: Any) -> str:
    """限制工具结果回填长度，避免一次超长工具输出撑爆上下文。"""
    content = str(text)
    if len(content) > MAX_TOOL_OUTPUT_LENGTH:
        return content[:MAX_TOOL_OUTPUT_LENGTH] + "\n... (工具结果已截断)"
    return content


# -------------------------- ReAct核心执行逻辑（同步，供 ask() 使用） --------------------------
def _run_agent_sync(question: str, session_id: str) -> Tuple[str, int, int]:
    """同步执行ReAct循环（在线程池中运行）"""
    _init()

    history = get_history(session_id)
    system_prompt = _build_system_prompt()
    all_messages: List[BaseMessage] = [SystemMessage(content=system_prompt)] + history + [HumanMessage(content=question)]

    total_prompt_tokens = 0
    total_completion_tokens = 0
    tool_results: List[str] = []
    tool_calls_made: List[str] = []  # 记录调用过的工具名称

    for iteration in range(MAX_ITERATIONS):
        # 调用LLM判断是否需要工具调用
        llm_with_tools = _llm.bind_tools(_tools)
        response = llm_with_tools.invoke(all_messages)

        pt, ct = _extract_tokens(response)
        total_prompt_tokens += pt
        total_completion_tokens += ct

        # 分析模型响应内容作为Thought
        thought = response.content if response.content else "分析用户问题，决定是否调用工具"

        # 检查是否有工具调用
        if not response.tool_calls:
            # 没有工具调用，记录日志并直接返回回答
            log_react_step(
                session_id=session_id,
                iteration=iteration + 1,
                thought=thought,
                action="直接回答",
                action_params={"question": question[:50]},
                observation="无需调用工具，直接生成回答",
                reflection="当前信息足够，直接回答用户问题"
            )

            answer = response.content if response.content else "未生成有效回答"
            all_messages.append(AIMessage(content=answer))
            save_history(session_id, all_messages)
            return answer, total_prompt_tokens, total_completion_tokens

        # 处理工具调用
        all_messages.append(response)
        has_tool_error = False

        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            # 记录工具调用到列表
            tool_calls_made.append(tool_name)

            # 记录Action日志
            log_react_step(
                session_id=session_id,
                iteration=iteration + 1,
                thought=thought,
                action=tool_name,
                action_params=tool_args,
            )

            try:
                # 使用统一工具调用接口
                result = _truncate_tool_output(call_tool(tool_name, **tool_args))
                tool_results.append(result)
                all_messages.append(
                    ToolMessage(content=result, tool_call_id=tool_call["id"])
                )

                # 记录Observation日志
                log_react_step(
                    session_id=session_id,
                    iteration=iteration + 1,
                    observation=result,
                )

            except Exception as e:
                error_msg = f"工具调用失败 [{tool_name}]: {str(e)}"
                tool_results.append(error_msg)
                all_messages.append(
                    ToolMessage(content=error_msg, tool_call_id=tool_call["id"])
                )
                has_tool_error = True

                # 记录错误Observation日志
                log_react_step(
                    session_id=session_id,
                    iteration=iteration + 1,
                    observation=error_msg,
                )

        # 反思：检查工具结果是否足够回答问题
        is_enough = _reflect_on_result(question, tool_results)
        reflection_text = "工具返回结果足够，进入最终总结" if (is_enough and not has_tool_error) else \
                         "工具返回结果不足或有错误，继续迭代"

        # 记录Reflection日志
        log_react_step(
            session_id=session_id,
            iteration=iteration + 1,
            reflection=reflection_text,
        )

        if is_enough and not has_tool_error:
            # 工具结果足够，进入最终总结
            break

    # 最终总结：基于工具调用结果生成回答
    final_messages = all_messages + [HumanMessage(content=f"基于以下工具调用结果，总结回答问题：{question}")]
    final_response = _llm.invoke(final_messages)

    pt, ct = _extract_tokens(final_response)
    total_prompt_tokens += pt
    total_completion_tokens += ct

    # 构建最终回答（包含执行记录摘要）
    answer = final_response.content if final_response.content else "未能生成有效回答"

    # 如果调用过工具，追加执行记录摘要
    if tool_calls_made:
        tool_list = ", ".join(set(tool_calls_made))  # 去重
        execution_summary = f"\n\n【执行记录】调用工具列表：[{tool_list}]"
        answer += execution_summary

    all_messages.append(AIMessage(content=answer))
    save_history(session_id, all_messages)

    return answer, total_prompt_tokens, total_completion_tokens


# -------------------------- 异步问答接口 --------------------------
async def ask(question: str, session_id: str = "default") -> str:
    """异步问答接口（普通问答）"""
    if not question or not question.strip():
        return "请输入有效的问题"

    with Timer() as timer:
        try:
            loop = asyncio.get_running_loop()
            # 用 wait_for 真正施加整体超时；线程池里的任务无法强杀，
            # 但协程会立刻返回超时提示，不再无限等待。
            answer, prompt_tokens, completion_tokens = await asyncio.wait_for(
                loop.run_in_executor(
                    _executor, _run_agent_sync, question, session_id
                ),
                timeout=float(AGENT_TIMEOUT),
            )
        except (asyncio.TimeoutError, TimeoutError):
            logging.warning("ask 超时（%ss）", AGENT_TIMEOUT)
            return "请求超时，请稍后重试"
        except Exception as e:
            logging.error(f"ask 异常: {e}", exc_info=True)
            return f"请求出错: {str(e)}"

    # 限制响应长度
    if len(answer) > MAX_RESPONSE_LENGTH:
        answer = answer[:MAX_RESPONSE_LENGTH] + "\n... (响应已截断)"

    # 记录日志
    log_model_call(
        model=MODEL_NAME,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        response_time_ms=timer.elapsed_ms,
        question=question,
        answer=answer,
    )
    log_qa(question, answer, timer.elapsed_ms)

    return answer


# -------------------------- 流式问答接口（真流式） --------------------------
class _StreamTurn:
    """一次 LLM 流式调用的聚合结果。"""

    def __init__(self):
        self.chunks: List[Any] = []
        self.text_parts: List[str] = []
        self.aggregated = None
        self.timed_out = False

    def add(self, chunk) -> None:
        self.chunks.append(chunk)
        # AIMessageChunk 支持 +，用于聚合 tool_call_chunks / content
        self.aggregated = chunk if self.aggregated is None else self.aggregated + chunk

    @property
    def text(self) -> str:
        return "".join(self.text_parts)


def _chunk_text(chunk) -> str:
    """从流式 chunk 中取文本增量（兼容 str / 分段 content）。"""
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", "") or "")
        return "".join(parts)
    return ""


async def _stream_llm_turn(llm, messages: List[BaseMessage], turn: "_StreamTurn",
                          timeout: Optional[float] = None) -> AsyncGenerator[str, None]:
    """流式调用一次 LLM：逐个 delta 下发文本，同时聚合完整消息。

    - 拿到 chunk 立即 yield，不在本地缓冲完整答案；
    - 工具调用链路中，模型先输出的引导文字同样实时下发（不会重复输出）；
    - 超时由 asyncio.timeout 控制，超时后调用方检查 turn.timed_out。
    """
    timeout = float(LLM_TIMEOUT if timeout is None else timeout)
    try:
        async with asyncio.timeout(timeout):
            async for chunk in llm.astream(messages):
                turn.add(chunk)
                delta = _chunk_text(chunk)
                if delta:
                    turn.text_parts.append(delta)
                    yield delta
    except (asyncio.TimeoutError, TimeoutError):
        turn.timed_out = True


async def _ask_stream_impl(question: str, session_id: str = "default") -> AsyncGenerator[str, None]:
    """流式问答实现：LLM 的每个增量 chunk 立即下发。"""
    if not question or not question.strip():
        yield "请输入有效的问题"
        return

    # 初始化放到线程池：首次请求不再阻塞事件循环
    try:
        await asyncio.to_thread(initialize)
    except Exception as exc:
        logging.error("Agent 初始化失败: %s", exc, exc_info=True)
        yield f"请求出错: {exc}"
        return
    llm_with_tools = _llm.bind_tools(_tools)

    history = get_history(session_id)
    all_messages: List[BaseMessage] = [
        SystemMessage(content=_build_system_prompt())
    ] + history + [HumanMessage(content=question)]

    total_prompt_tokens = 0
    total_completion_tokens = 0
    full_response = ""
    tool_results: List[str] = []
    tool_calls_made: List[str] = []  # 记录调用过的工具名称

    with Timer() as timer:
        try:
            for iteration in range(MAX_ITERATIONS):
                turn = _StreamTurn()
                # 流式调用LLM判断是否需要工具调用
                async for delta in _stream_llm_turn(llm_with_tools, all_messages, turn):
                    full_response += delta
                    yield delta

                if turn.timed_out:
                    timeout_msg = "请求超时，请稍后重试"
                    if full_response:
                        timeout_msg = "\n\n" + timeout_msg
                    full_response += timeout_msg
                    yield timeout_msg
                    return

                response = turn.aggregated
                if response is None:
                    yield "未能生成有效回答"
                    return

                pt, ct = _extract_tokens(response)
                total_prompt_tokens += pt
                total_completion_tokens += ct

                # 分析模型响应内容作为Thought
                thought = response.content if response.content else "分析用户问题，决定是否调用工具"

                # 没有工具调用：本轮已实时下发的文本就是最终回答
                if not getattr(response, "tool_calls", None):
                    log_react_step(
                        session_id=session_id,
                        iteration=iteration + 1,
                        thought=thought,
                        action="直接回答",
                        action_params={"question": question[:50]},
                        observation="无需调用工具，直接生成回答",
                        reflection="当前信息足够，直接回答用户问题"
                    )
                    if not full_response:
                        full_response = "未能生成有效回答"
                        yield full_response
                    all_messages.append(AIMessage(content=full_response))
                    save_history(session_id, all_messages)
                    return

                # 处理工具调用
                if turn.text:
                    # 模型在工具调用前输出了引导文字，已经实时下发，这里只记日志
                    logging.getLogger(__name__).debug(
                        "模型在工具调用前输出 %d 字符引导文本", len(turn.text)
                    )
                all_messages.append(response)
                has_error = False

                for tool_call in response.tool_calls:
                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]

                    # 记录工具调用到列表
                    tool_calls_made.append(tool_name)

                    # 记录Action日志
                    log_react_step(
                        session_id=session_id,
                        iteration=iteration + 1,
                        thought=thought,
                        action=tool_name,
                        action_params=tool_args,
                    )

                    try:
                        task = functools.partial(call_tool, tool_name, **tool_args)
                        result = await asyncio.get_running_loop().run_in_executor(
                            _executor, task
                        )
                        result = _truncate_tool_output(result)
                        tool_results.append(result)
                        all_messages.append(
                            ToolMessage(content=result, tool_call_id=tool_call["id"])
                        )

                        # 记录Observation日志
                        log_react_step(
                            session_id=session_id,
                            iteration=iteration + 1,
                            observation=result,
                        )
                    except Exception:
                        error_msg = f"工具调用失败 [{tool_name}]"
                        tool_results.append(error_msg)
                        all_messages.append(
                            ToolMessage(content=error_msg, tool_call_id=tool_call["id"])
                        )
                        has_error = True

                        # 记录错误Observation日志
                        log_react_step(
                            session_id=session_id,
                            iteration=iteration + 1,
                            observation=error_msg,
                        )

                # 反思：如果结果足够且无错误，进入最终总结
                is_enough = _reflect_on_result(question, tool_results)
                reflection_text = "工具返回结果足够，进入最终总结" if (is_enough and not has_error) else \
                                 "工具返回结果不足或有错误，继续迭代"

                # 记录Reflection日志
                log_react_step(
                    session_id=session_id,
                    iteration=iteration + 1,
                    reflection=reflection_text,
                )

                if is_enough and not has_error:
                    break

            # 最终总结（同样是流式下发，不重新缓冲成一次性输出）
            final_messages = all_messages + [
                HumanMessage(content=f"基于工具调用结果，用简洁语言回答：{question}")
            ]
            final_turn = _StreamTurn()
            summary_text = ""
            async for delta in _stream_llm_turn(_llm, final_messages, final_turn):
                summary_text += delta
                full_response += delta
                yield delta

            if final_turn.timed_out:
                timeout_msg = "\n\n总结超时，请稍后重试"
                full_response += timeout_msg
                yield timeout_msg
                return

            pt, ct = _extract_tokens(final_turn.aggregated)
            total_prompt_tokens += pt
            total_completion_tokens += ct

            if not summary_text:
                fallback = "未能生成有效回答"
                full_response += fallback
                yield fallback
            else:
                # 如果调用过工具，追加执行记录摘要（在流结束后追加，不影响首字延迟）
                if tool_calls_made:
                    tool_list = ", ".join(set(tool_calls_made))  # 去重
                    execution_summary = f"\n\n【执行记录】调用工具列表：[{tool_list}]"
                    full_response += execution_summary
                    yield execution_summary

            all_messages.append(AIMessage(content=full_response))
            save_history(session_id, all_messages)

        except GeneratorExit:
            # 客户端断开：保留已生成的部分，不做额外输出
            raise
        except Exception as e:
            logging.error(f"ask_stream 异常: {e}", exc_info=True)
            full_response += f"请求出错: {str(e)}"
            yield f"请求出错: {str(e)}"
        finally:
            # 生成器正常结束、超时返回、异常、客户端断开都会记录一次日志
            try:
                elapsed_ms = (time.perf_counter() - timer.start) * 1000
                if len(full_response) > MAX_RESPONSE_LENGTH:
                    logging.warning(
                        "ask_stream 响应超过 %d 字符，日志中会截断", MAX_RESPONSE_LENGTH
                    )
                log_model_call(
                    model=MODEL_NAME,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    response_time_ms=elapsed_ms,
                    question=question,
                    answer=full_response or "(stream error)",
                )
                log_qa(question, full_response or "(stream error)", elapsed_ms)
            except Exception:
                logging.exception("ask_stream 日志记录失败")


async def ask_stream(question: str, session_id: str = "default") -> AsyncGenerator[str, None]:
    """流式问答接口（SSE 输出）：LLM 的每个增量 chunk 立即下发。

    外层仅做响应长度上限保护（超过 MAX_RESPONSE_LENGTH 后停止继续下发），
    不改变「边收边发」的顺序与时序。
    """
    emitted = 0
    truncated = False
    async for delta in _ask_stream_impl(question, session_id):
        if emitted + len(delta) <= MAX_RESPONSE_LENGTH:
            emitted += len(delta)
            yield delta
        elif not truncated:
            truncated = True
            yield "\n... (响应已截断)"



# -------------------------- MCP协议对接入口 --------------------------
def get_agent_info() -> Dict[str, Any]:
    """获取Agent信息（MCP协议兼容）"""
    _init()
    return {
        "name": "企业知识库智能问答Agent",
        "model": MODEL_NAME,
        "tools": [{"name": t.name, "description": t.description} for t in _tools],
        "capabilities": ["chat", "stream", "tools"],
    }

def call_agent_tool(tool_name: str, **kwargs) -> str:
    """调用Agent工具（MCP协议兼容）"""
    return call_tool(tool_name, **kwargs)
