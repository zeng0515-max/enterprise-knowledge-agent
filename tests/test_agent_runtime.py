"""Agent 运行时行为测试：真流式、超时、会话 TTL、提示词与工具数量。"""
import asyncio
import threading
import time

import pytest
from langchain_core.messages import AIMessageChunk

import qa_agent.agent as agent


class FakeLLM:
    """按脚本产出 AIMessageChunk 的假 LLM（数字表示 await sleep 秒）。"""

    def __init__(self, turns):
        self._turns = list(turns)
        self.calls = 0

    def bind_tools(self, tools):
        return self

    async def astream(self, messages):
        self.calls += 1
        script = self._turns.pop(0)
        for item in script:
            if isinstance(item, (int, float)):
                await asyncio.sleep(item)
            else:
                yield item


def _patch_agent(monkeypatch, fake):
    done = threading.Event()
    done.set()
    monkeypatch.setattr(agent, "_init_done", done)
    monkeypatch.setattr(agent, "_llm", fake)
    monkeypatch.setattr(agent, "_tools", [])
    monkeypatch.setattr(agent, "_tool_map", {})
    # 测试不落盘日志
    monkeypatch.setattr(agent, "log_model_call", lambda **kwargs: None)
    monkeypatch.setattr(agent, "log_qa", lambda *args, **kwargs: None)
    monkeypatch.setattr(agent, "log_react_step", lambda **kwargs: None)


def test_ask_stream_yields_incrementally_not_after_full_answer(monkeypatch):
    """首字必须在完整答案生成前到达（证明边收边发）。"""
    fake = FakeLLM([[
        AIMessageChunk(content="你"),
        0.25,
        AIMessageChunk(content="好"),
    ]])
    _patch_agent(monkeypatch, fake)

    deltas = []
    stamps = []

    async def scenario():
        start = time.perf_counter()
        async for delta in agent.ask_stream("测试流式", "stream-incremental-1"):
            deltas.append(delta)
            stamps.append(time.perf_counter() - start)

    asyncio.run(scenario())

    assert deltas == ["你", "好"]
    # 首个增量应在 0.25s 的间隔之前到达
    assert stamps[0] < 0.2
    assert stamps[1] - stamps[0] >= 0.2


def test_ask_stream_tool_call_then_streams_final_summary(monkeypatch):
    tool_chunk = AIMessageChunk(
        content="",
        tool_call_chunks=[{
            "name": "math_calculation",
            "args": '{"expression": "6*7"}',
            "id": "call_1",
            "index": 0,
        }],
    )
    fake = FakeLLM([[tool_chunk], [AIMessageChunk(content="结果是 42")]])
    _patch_agent(monkeypatch, fake)

    async def scenario():
        chunks = []
        async for delta in agent.ask_stream("6*7 等于多少", "stream-tool-1"):
            chunks.append(delta)
        return chunks

    chunks = asyncio.run(scenario())
    text = "".join(chunks)
    assert "结果是 42" in text
    assert "【执行记录】调用工具列表：[math_calculation]" in text
    # 第一轮（工具决策）+ 第二轮（最终总结）
    assert fake.calls == 2


def test_ask_timeout_is_reachable(monkeypatch):
    """ask() 的 TimeoutError 分支必须真的能触发。"""
    def slow_agent(question, session_id):
        time.sleep(0.5)
        return "太晚了", 0, 0

    monkeypatch.setattr(agent, "AGENT_TIMEOUT", 0.05)
    monkeypatch.setattr(agent, "_run_agent_sync", slow_agent)

    started = time.perf_counter()
    result = asyncio.run(agent.ask("慢请求", "timeout-session"))
    elapsed = time.perf_counter() - started

    assert result == "请求超时，请稍后重试"
    assert elapsed < 0.4


def test_session_cache_expires_by_idle_ttl(monkeypatch):
    from langchain_core.messages import HumanMessage

    monkeypatch.setattr(agent, "SESSION_TTL_SECONDS", 0.2)
    agent.save_history("ttl-session", [HumanMessage(content="hi")])
    assert agent.get_history("ttl-session")

    time.sleep(0.3)
    assert agent.get_history("ttl-session") == []


def test_session_read_refreshes_idle_ttl(monkeypatch):
    from langchain_core.messages import HumanMessage

    monkeypatch.setattr(agent, "SESSION_TTL_SECONDS", 0.3)
    agent.save_history("ttl-refresh-session", [HumanMessage(content="hi")])
    time.sleep(0.2)
    assert agent.get_history("ttl-refresh-session")
    time.sleep(0.2)
    # 读取刷新了空闲计时，总时长 0.4s 但仍未过期
    assert agent.get_history("ttl-refresh-session")


def test_session_store_enforces_max_entries(monkeypatch):
    from langchain_core.messages import HumanMessage

    monkeypatch.setattr(agent, "MAX_SESSIONS", 3)
    monkeypatch.setattr(agent, "SESSION_TTL_SECONDS", 3600)
    for index in range(6):
        agent.save_history(f"max-session-{index}", [HumanMessage(content=str(index))])

    assert agent.session_cache_size() <= 3


def test_system_prompt_hides_disabled_git_write_tools(monkeypatch):
    import qa_agent.git_tools as git_tools

    monkeypatch.setattr(git_tools, "ALLOW_GIT_MODIFICATIONS", False)
    prompt = agent._build_system_prompt()
    assert "git_status" in prompt
    assert "git_commit" not in prompt
    assert "git_push" not in prompt

    monkeypatch.setattr(git_tools, "ALLOW_GIT_MODIFICATIONS", True)
    prompt_enabled = agent._build_system_prompt()
    assert "git_commit" in prompt_enabled
    assert "git_push" in prompt_enabled


def test_tool_inventory_counts():
    from qa_agent.tools import get_mcp_tools
    from qa_agent.git_tools import get_git_readonly_tools, get_git_modify_tools

    tools = get_mcp_tools()
    names = {tool.name for tool in tools}
    assert len(get_git_readonly_tools()) == 8
    assert len(get_git_modify_tools()) == 7
    assert len(tools) == 8 + 15
    assert "knowledge_base_search" in names
    assert "git_commit" in names


def test_ask_stream_rejects_blank_question():
    async def scenario():
        return [delta async for delta in agent.ask_stream("   ", "blank-session")]

    assert asyncio.run(scenario()) == ["请输入有效的问题"]


def test_first_stream_request_does_not_block_event_loop(monkeypatch):
    """首次流式请求的初始化必须跑在线程池，事件循环在初始化期间仍能调度任务。"""
    threads = []

    def slow_init():
        threads.append(threading.current_thread().name)
        time.sleep(0.2)

    monkeypatch.setattr(agent, "_init", slow_init)
    fake = FakeLLM([[AIMessageChunk(content="ok")]])
    _patch_agent(monkeypatch, fake)

    async def scenario():
        ticks = []

        async def ticker():
            while True:
                ticks.append(time.perf_counter())
                await asyncio.sleep(0.02)

        task = asyncio.create_task(ticker())
        try:
            chunks = [chunk async for chunk in agent.ask_stream("hi", "offloop-session")]
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        return chunks, ticks

    chunks, ticks = asyncio.run(scenario())

    assert "".join(chunks) == "ok"
    assert threads, "初始化没有被调用"
    assert threads[0] != threading.main_thread().name, "初始化不能跑在事件循环所在线程"
    # 0.2s 初始化期间事件循环仍持续调度 ticker
    assert len(ticks) >= 5


def test_init_runs_only_once_under_concurrent_first_requests(monkeypatch):
    """并发 5 个首次请求（线程池）只能构造一次 LLM / 加载一次工具。"""
    monkeypatch.setattr(agent, "_init_done", threading.Event())
    monkeypatch.setattr(agent, "_init_lock", threading.Lock())
    monkeypatch.setattr(agent, "_llm", None)
    monkeypatch.setattr(agent, "_tools", None)
    monkeypatch.setattr(agent, "_tool_map", None)

    created = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            created.append(kwargs)
            time.sleep(0.02)  # 放大竞争窗口

    monkeypatch.setattr(agent, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(agent, "get_mcp_tools", lambda: [])

    async def scenario():
        await asyncio.gather(*[asyncio.to_thread(agent.initialize) for _ in range(5)])

    asyncio.run(scenario())
    assert len(created) == 1
