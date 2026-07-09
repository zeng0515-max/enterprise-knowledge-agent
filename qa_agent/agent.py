"""ReAct Agent：自主思考 + 工具调用 + 会话记忆"""
import os
import asyncio
import threading
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import AsyncGenerator

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

from .tools import get_agent_tools
from .logger import log_model_call, log_qa, Timer

load_dotenv(override=True)

MODEL_NAME = os.getenv("MODEL_NAME", "qwen3.7-max")
LLM_TIMEOUT = 60  # 单次LLM调用超时（秒）

# ---- 系统Prompt：简洁但包含格式要求 ----
SYSTEM_PROMPT = (
    "你是智能问答助手。优先用 document_search 检索知识库回答，"
    "知识库没有时用自身知识回答，末尾标注来源。\n\n"
    "【回答格式要求】\n"
    "1. 每个要点独占一行，要点之间空一行\n"
    "2. 用【】标注段落标题，标题独占一行\n"
    "3. 列表项用 · 开头，每项独占一行\n"
    "4. 不要使用 **、#、--- 等 markdown 符号\n"
    "5. 回答末尾用'来源：xxx'标注\n"
    "6. 语言简洁，避免冗长段落"
)

# ---- 线程池：避免同步LLM调用阻塞异步事件循环 ----
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="agent")


def create_llm(temperature: float = 0.1, streaming: bool = False) -> ChatOpenAI:
    """创建LLM实例"""
    return ChatOpenAI(
        model=MODEL_NAME,
        temperature=temperature,
        api_key=os.getenv("OPENAI_API_KEY", ""),
        base_url=os.getenv("OPENAI_BASE_URL", ""),
        streaming=streaming,
        timeout=LLM_TIMEOUT,
        max_retries=2,
    )


# ---- 会话记忆（内存存储，线程安全） ----
_session_store: dict[str, list] = {}
_session_lock = threading.Lock()
MAX_HISTORY = 20
MAX_SESSIONS = 1000  # 最大会话数，防止内存泄漏
MAX_RESPONSE_LENGTH = 50000  # 最大响应长度（字符），防止内存耗尽


def _get_history(session_id: str) -> list:
    with _session_lock:
        return list(_session_store.get(session_id, []))


def _save_history(session_id: str, messages: list):
    with _session_lock:
        # 清理过期会话（保留最近 MAX_SESSIONS 个）
        if len(_session_store) >= MAX_SESSIONS:
            oldest_keys = list(_session_store.keys())[:len(_session_store) - MAX_SESSIONS + 1]
            for key in oldest_keys:
                del _session_store[key]
        
        history = [
            msg for msg in messages
            if isinstance(msg, HumanMessage)
            or (isinstance(msg, AIMessage) and not msg.tool_calls)
        ]
        _session_store[session_id] = history[-MAX_HISTORY:]


def clear_session(session_id: str):
    with _session_lock:
        _session_store.pop(session_id, None)


# ---- 全局变量（用Event保证线程安全初始化） ----
_llm = None
_tools = None
_tool_map = None
_init_lock = threading.Lock()
_init_done = threading.Event()


def _init():
    global _llm, _tools, _tool_map
    if _init_done.is_set():
        return
    with _init_lock:
        if _init_done.is_set():
            return
        _llm = create_llm(streaming=False)
        _tools = get_agent_tools()
        _tool_map = {t.name: t for t in _tools}
        _init_done.set()


def _extract_tokens(response) -> tuple[int, int]:
    usage = response.usage_metadata
    if usage:
        return usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    if hasattr(response, "token_usage"):
        tu = response.token_usage
        if tu:
            return tu.get("prompt_tokens", 0), tu.get("completion_tokens", 0)
    return 0, 0


def _run_agent_sync(messages: list, session_id: str = "default") -> tuple[list, int, int]:
    """同步执行ReAct循环（在线程池中运行，不阻塞事件循环）"""
    _init()
    llm_with_tools = _llm.bind_tools(_tools)
    all_messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    total_prompt_tokens = 0
    total_completion_tokens = 0
    max_iterations = 5

    for _ in range(max_iterations):
        response = llm_with_tools.invoke(all_messages)

        pt, ct = _extract_tokens(response)
        total_prompt_tokens += pt
        total_completion_tokens += ct

        if not response.tool_calls:
            all_messages.append(response)
            break

        all_messages.append(response)
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool = _tool_map.get(tool_name)
            if tool:
                try:
                    result = tool.invoke(tool_args)
                    all_messages.append(
                        ToolMessage(content=str(result), tool_call_id=tool_call["id"])
                    )
                except Exception:
                    all_messages.append(
                        ToolMessage(content="工具执行出错", tool_call_id=tool_call["id"])
                    )
            else:
                all_messages.append(
                    ToolMessage(content="未知工具", tool_call_id=tool_call["id"])
                )

    _save_history(session_id, all_messages)
    return all_messages, total_prompt_tokens, total_completion_tokens


async def ask(question: str, session_id: str = "default") -> str:
    """异步问答接口（通过线程池执行同步LLM调用）"""
    history = _get_history(session_id)
    messages = history + [HumanMessage(content=question)]

    with Timer() as timer:
        loop = asyncio.get_running_loop()
        result_messages, prompt_tokens, completion_tokens = await loop.run_in_executor(
            _executor, _run_agent_sync, messages, session_id
        )

    answer = ""
    for msg in reversed(result_messages):
        if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            answer = msg.content
            break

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


async def ask_stream(question: str, session_id: str = "default") -> AsyncGenerator[str, None]:
    """流式问答接口（工具调用走线程池，最终回答走原生异步流）"""
    _init()
    llm_tool = _llm.bind_tools(_tools)

    history = _get_history(session_id)
    all_messages = [SystemMessage(content=SYSTEM_PROMPT)] + history + [HumanMessage(content=question)]

    full_response = ""
    total_prompt_tokens = 0
    total_completion_tokens = 0
    with Timer() as timer:
        try:
            loop = asyncio.get_running_loop()
            max_iterations = 5
            final_response = None

            # 多轮工具调用循环
            for iteration in range(max_iterations):
                # 在线程池中执行非流式调用，判断是否有工具调用（带超时保护）
                try:
                    response = await asyncio.wait_for(
                        loop.run_in_executor(_executor, llm_tool.invoke, all_messages),
                        timeout=LLM_TIMEOUT + 30,
                    )
                except asyncio.TimeoutError:
                    yield "请求超时，请稍后重试"
                    return

                pt, ct = _extract_tokens(response)
                total_prompt_tokens += pt
                total_completion_tokens += ct

                # 如果没有工具调用，保存最终回答（避免再次调用LLM）
                if not response.tool_calls:
                    final_response = response
                    break

                # 处理工具调用
                all_messages.append(response)
                for tool_call in response.tool_calls:
                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]
                    tool = _tool_map.get(tool_name)
                    if tool:
                        try:
                            result = await loop.run_in_executor(
                                _executor, tool.invoke, tool_args
                            )
                            all_messages.append(
                                ToolMessage(content=str(result), tool_call_id=tool_call["id"])
                            )
                        except Exception:
                            all_messages.append(
                                ToolMessage(content="工具执行出错", tool_call_id=tool_call["id"])
                            )
                    else:
                        all_messages.append(
                            ToolMessage(content="未知工具", tool_call_id=tool_call["id"])
                        )

            # 输出最终回答
            if final_response and final_response.content:
                # 使用工具调用循环中已获得的响应，避免重复调用LLM
                full_response = final_response.content
                if len(full_response) > MAX_RESPONSE_LENGTH:
                    full_response = full_response[:MAX_RESPONSE_LENGTH] + "\n... (响应已截断)"
                # 统一逐字符输出
                for char in full_response:
                    yield char
                all_messages.append(AIMessage(content=full_response))
                _save_history(session_id, all_messages)
            elif not final_response:
                # 超过最大迭代次数仍未得到最终回答
                yield "抱歉，处理过程过于复杂，请简化问题后重试"
            else:
                # final_response存在但content为空
                yield "抱歉，未能生成有效回答，请稍后重试"

        except Exception:
            logging.getLogger(__name__).error("ask_stream 异常", exc_info=True)
            yield "请求出错，请稍后重试"

    log_model_call(
        model=MODEL_NAME,
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        response_time_ms=timer.elapsed_ms,
        question=question,
        answer=full_response or "(stream error)",
    )
    log_qa(question, full_response or "(stream error)", timer.elapsed_ms)
