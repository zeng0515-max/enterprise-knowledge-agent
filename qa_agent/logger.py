"""日志采集与Token统计模块

完整问答日志开关：
- ``LOG_FULL_QA=false``（默认）：只记录问题/答案的短预览，避免日志里落全量业务内容；
- ``LOG_FULL_QA=true``：记录较长的问题与答案正文（上限 2000/4000 字符）。
"""
import os
import json
import time
import threading
import glob
from datetime import datetime
from typing import Optional


LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "logs")
os.makedirs(LOG_DIR, exist_ok=True)

MAX_LOG_SIZE = 10 * 1024 * 1024  # 单日志文件最大 10MB


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _question_limit() -> int:
    return 2000 if _env_flag("LOG_FULL_QA") else 120


def _answer_limit() -> int:
    return 4000 if _env_flag("LOG_FULL_QA") else 200

# 日志写入锁，防止多线程并发写入导致数据交错
_log_lock = threading.Lock()


def _rotate_log_if_needed(log_file: str):
    """日志文件超过大小限制时自动轮转（兼容 Windows）"""
    if os.path.exists(log_file) and os.path.getsize(log_file) >= MAX_LOG_SIZE:
        rotated = log_file.replace(".jsonl", f"_{int(time.time())}.jsonl.bak")
        try:
            # Windows 下目标存在时 rename 会失败，先删除旧备份
            if os.path.exists(rotated):
                os.remove(rotated)
            os.rename(log_file, rotated)
        except OSError:
            pass


def log_model_call(
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    response_time_ms: float = 0,
    question: str = "",
    answer: str = "",
    error: Optional[str] = None,
):
    """记录一次模型调用"""
    entry = {
        "timestamp": datetime.now().isoformat(),
        "model": model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "response_time_ms": round(response_time_ms, 2),
        "question": question[:_question_limit()],
        "answer_preview": answer[:_answer_limit()],
        "error": error,
    }

    log_file = os.path.join(LOG_DIR, f"model_calls_{datetime.now():%Y%m%d}.jsonl")
    with _log_lock:
        _rotate_log_if_needed(log_file)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def log_qa(question: str, answer: str, response_time_ms: float):
    """记录一次问答"""
    entry = {
        "timestamp": datetime.now().isoformat(),
        "question": question[:_question_limit()],
        "answer_preview": answer[:_answer_limit()],
        "response_time_ms": round(response_time_ms, 2),
    }
    log_file = os.path.join(LOG_DIR, f"qa_{datetime.now():%Y%m%d}.jsonl")
    with _log_lock:
        _rotate_log_if_needed(log_file)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def log_react_step(
    session_id: str,
    iteration: int,
    thought: str = "",
    action: str = "",
    action_params: dict = None,
    observation: str = "",
    reflection: str = "",
):
    """记录ReAct执行链路日志"""
    entry = {
        "timestamp": datetime.now().isoformat(),
        "session_id": session_id,
        "iteration": iteration,
        "thought": thought[:500] if thought else "",
        "action": action,
        "action_params": action_params or {},
        "observation": observation[:1000] if observation else "",
        "reflection": reflection,
    }

    log_file = os.path.join(LOG_DIR, f"react_{datetime.now():%Y%m%d}.jsonl")
    with _log_lock:
        _rotate_log_if_needed(log_file)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    
    # 同时打印到控制台，方便调试
    print(f"\n=== ReAct 第{iteration}轮 ===")
    if thought:
        print(f"📝 Thought: {thought[:200]}..." if len(thought) > 200 else f"📝 Thought: {thought}")
    if action:
        print(f"⚡ Action: {action}")
        if action_params:
            print(f"   参数: {action_params}")
    if observation:
        print(f"🔍 Observation: {observation[:200]}..." if len(observation) > 200 else f"🔍 Observation: {observation}")
    if reflection:
        print(f"💭 Reflection: {reflection}")
    print("=" * 50)


def get_stats() -> dict:
    """从日志文件实时计算统计信息（重启不丢失）"""
    total_calls = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    total_response_time_ms = 0.0
    qa_count = 0

    # 从 model_calls 日志统计
    for log_file in glob.glob(os.path.join(LOG_DIR, "model_calls_*.jsonl")):
        try:
            with open(log_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        total_calls += 1
                        total_prompt_tokens += entry.get("prompt_tokens", 0)
                        total_completion_tokens += entry.get("completion_tokens", 0)
                        total_tokens += entry.get("total_tokens", 0)
                        total_response_time_ms += entry.get("response_time_ms", 0)
                    except json.JSONDecodeError:
                        continue
        except OSError:
            continue

    # 从 qa 日志统计
    for log_file in glob.glob(os.path.join(LOG_DIR, "qa_*.jsonl")):
        try:
            with open(log_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        json.loads(line)
                        qa_count += 1
                    except json.JSONDecodeError:
                        continue
        except OSError:
            continue

    avg_response_time_ms = 0
    if total_calls > 0:
        avg_response_time_ms = round(total_response_time_ms / total_calls, 2)

    return {
        "total_calls": total_calls,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_tokens,
        "total_response_time_ms": total_response_time_ms,
        "qa_count": qa_count,
        "avg_response_time_ms": avg_response_time_ms,
    }


class Timer:
    """计时上下文管理器"""

    def __init__(self):
        self.start = 0
        self.elapsed_ms = 0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed_ms = (time.perf_counter() - self.start) * 1000