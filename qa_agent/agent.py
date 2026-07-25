"""ReAct Agent：基于LangChain ReAct架构的智能问答代理

核心特性：
- 集成阿里云百炼qwen3.7-max LLM
- 自动加载tools.py中全部工具
- 严格遵循工具触发规则(trigger_rule)
- 内置结果反思机制
- 支持普通问答与SSE流式输出
- 线程安全的会话记忆管理
- 完整ReAct执行链路日志（便于调试工具调用行为）
"""
import os
import asyncio
import threading
import logging
from typing import AsyncGenerator, Optional, Dict, Any, List
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, ToolMessage, BaseMessage
)
from langchain_core.tools import BaseTool

from .tools import get_mcp_tools, call_tool
from .logger import log_model_call, log_qa, log_react_step, Timer

load_dotenv(override=True)

# -------------------------- 配置参数 --------------------------
MODEL_NAME = os.getenv("MODEL_NAME", "qwen3.7-max")
LLM_TIMEOUT = 60  # 单次LLM调用超时（秒）
MAX_ITERATIONS = 5  # ReAct最大迭代次数
MAX_HISTORY = 20  # 最大历史消息数
MAX_SESSIONS = 1000  # 最大会话数
MAX_RESPONSE_LENGTH = 50000  # 最大响应长度

# -------------------------- 系统Prompt：强化ReAct逻辑 --------------------------
SYSTEM_PROMPT = (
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
    "【Git工具（修改）】\n"
    "- git_add(repo_path, file_path): 添加文件到暂存区\n"
    "- git_commit(repo_path, message): 提交更改\n"
    "- git_pull(repo_path, remote, branch): 拉取远程更新\n"
    "- git_push(repo_path, remote, branch): 推送提交\n"
    "- git_checkout(repo_path, branch): 切换分支\n"
    "- git_stash(repo_path, message): 暂存更改\n"
    "- git_stash_pop(repo_path, stash_index): 恢复暂存的更改\n\n"
    "【输出格式】\n"
    "直接输出答案，不需要解释思考过程。"
)

# -------------------------- 线程池配置 --------------------------
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="agent")

# -------------------------- 会话记忆管理 --------------------------
_session_store: Dict[str, List[BaseMessage]] = {}
_session_lock = threading.Lock()

def get_history(session_id: str) -> List[BaseMessage]:
    """获取会话历史（线程安全）"""
    with _session_lock:
        return list(_session_store.get(session_id, []))

def save_history(session_id: str, messages: List[BaseMessage]):
    """保存会话历史（线程安全）"""
    with _session_lock:
        # 清理过期会话
        if len(_session_store) >= MAX_SESSIONS:
            oldest_keys = list(_session_store.keys())[:len(_session_store) - MAX_SESSIONS + 1]
            for key in oldest_keys:
                del _session_store[key]
        
        # 过滤有效消息并限制数量
        history = [
            msg for msg in messages
            if isinstance(msg, (HumanMessage, AIMessage))
            and not (isinstance(msg, AIMessage) and msg.tool_calls)
        ]
        _session_store[session_id] = history[-MAX_HISTORY:]

def clear_session(session_id: str):
    """清除会话（线程安全）"""
    with _session_lock:
        _session_store.pop(session_id, None)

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
        _llm = ChatOpenAI(
            model=MODEL_NAME,
            temperature=0.1,
            api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url=os.getenv("OPENAI_BASE_URL", ""),
            streaming=False,
            timeout=LLM_TIMEOUT,
            max_retries=2,
        )
        
        # 加载工具
        _tools = get_mcp_tools()
        _tool_map = {t.name: t for t in _tools}
        
        _init_done.set()

def _extract_tokens(response) -> tuple[int, int]:
    """提取token使用量"""
    usage = response.usage_metadata
    if usage:
        return usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    if hasattr(response, "token_usage"):
        tu = response.token_usage
        if tu:
            return tu.get("prompt_tokens", 0), tu.get("completion_tokens", 0)
    return 0, 0

# -------------------------- 工具调用与反思机制 --------------------------
def _reflect_on_result(question: str, tool_results: List[str]) -> bool:
    """反思工具调用结果是否足够回答问题"""
    if not tool_results:
        return False
    
    # 检查是否包含有效信息
    for result in tool_results:
        if result and result not in ["未找到", "不存在", "失败", "错误", "无效"]:
            return True
    
    return False

# -------------------------- ReAct核心执行逻辑 --------------------------
def _run_agent_sync(question: str, session_id: str) -> tuple[str, int, int]:
    """同步执行ReAct循环（在线程池中运行）"""
    _init()
    
    history = get_history(session_id)
    all_messages: List[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT)] + history + [HumanMessage(content=question)]
    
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
            all_messages.append(response)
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
                result = call_tool(tool_name, **tool_args)
                tool_results.append(result)
                all_messages.append(
                    ToolMessage(content=str(result), tool_call_id=tool_call["id"])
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
    
    all_messages.append(final_response)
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
            answer, prompt_tokens, completion_tokens = await loop.run_in_executor(
                _executor, _run_agent_sync, question, session_id
            )
        except asyncio.TimeoutError:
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

# -------------------------- 流式问答接口 --------------------------
async def ask_stream(question: str, session_id: str = "default") -> AsyncGenerator[str, None]:
    """流式问答接口（SSE输出）"""
    if not question or not question.strip():
        yield "请输入有效的问题"
        return
    
    _init()
    llm_with_tools = _llm.bind_tools(_tools)
    
    history = get_history(session_id)
    all_messages: List[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT)] + history + [HumanMessage(content=question)]
    
    total_prompt_tokens = 0
    total_completion_tokens = 0
    full_response = ""
    tool_results: List[str] = []
    tool_calls_made: List[str] = []  # 记录调用过的工具名称
    
    with Timer() as timer:
        try:
            loop = asyncio.get_running_loop()
            
            for iteration in range(MAX_ITERATIONS):
                # 调用LLM判断是否需要工具调用
                try:
                    response = await asyncio.wait_for(
                        loop.run_in_executor(_executor, llm_with_tools.invoke, all_messages),
                        timeout=LLM_TIMEOUT + 30,
                    )
                except asyncio.TimeoutError:
                    yield "请求超时，请稍后重试"
                    return
                
                pt, ct = _extract_tokens(response)
                total_prompt_tokens += pt
                total_completion_tokens += ct
                
                # 分析模型响应内容作为Thought
                thought = response.content if response.content else "分析用户问题，决定是否调用工具"
                
                # 没有工具调用，直接流式输出
                if not response.tool_calls:
                    # 记录日志
                    log_react_step(
                        session_id=session_id,
                        iteration=iteration + 1,
                        thought=thought,
                        action="直接回答",
                        action_params={"question": question[:50]},
                        observation="无需调用工具，直接生成回答",
                        reflection="当前信息足够，直接回答用户问题"
                    )
                    
                    if response.content:
                        full_response = response.content
                        if len(full_response) > MAX_RESPONSE_LENGTH:
                            full_response = full_response[:MAX_RESPONSE_LENGTH] + "\n... (响应已截断)"
                        for char in full_response:
                            yield char
                    else:
                        yield "未能生成有效回答"
                    all_messages.append(response)
                    save_history(session_id, all_messages)
                    return
                
                # 处理工具调用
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
                        result = await loop.run_in_executor(
                            _executor, call_tool, tool_name, **tool_args
                        )
                        tool_results.append(result)
                        all_messages.append(
                            ToolMessage(content=str(result), tool_call_id=tool_call["id"])
                        )
                        
                        # 记录Observation日志
                        log_react_step(
                            session_id=session_id,
                            iteration=iteration + 1,
                            observation=result,
                        )
                    except Exception as e:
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
            
            # 最终总结
            final_messages = all_messages + [
                HumanMessage(content=f"基于工具调用结果，用简洁语言回答：{question}")
            ]
            try:
                final_response = await asyncio.wait_for(
                    loop.run_in_executor(_executor, _llm.invoke, final_messages),
                    timeout=LLM_TIMEOUT,
                )
            except asyncio.TimeoutError:
                yield "总结超时，请稍后重试"
                return
            
            pt, ct = _extract_tokens(final_response)
            total_prompt_tokens += pt
            total_completion_tokens += ct
            
            if final_response.content:
                full_response = final_response.content
                if len(full_response) > MAX_RESPONSE_LENGTH:
                    full_response = full_response[:MAX_RESPONSE_LENGTH] + "\n... (响应已截断)"
                
                # 如果调用过工具，追加执行记录摘要
                if tool_calls_made:
                    tool_list = ", ".join(set(tool_calls_made))  # 去重
                    execution_summary = f"\n\n【执行记录】调用工具列表：[{tool_list}]"
                    full_response += execution_summary
                
                for char in full_response:
                    yield char
            else:
                yield "未能生成有效回答"
            
            all_messages.append(final_response)
            save_history(session_id, all_messages)
            
        except Exception as e:
            logging.error(f"ask_stream 异常: {e}", exc_info=True)
            yield f"请求出错: {str(e)}"
    
    # 记录日志
    log_model_call(
        model=MODEL_NAME,
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        response_time_ms=timer.elapsed_ms,
        question=question,
        answer=full_response or "(stream error)",
    )
    log_qa(question, full_response or "(stream error)", timer.elapsed_ms)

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