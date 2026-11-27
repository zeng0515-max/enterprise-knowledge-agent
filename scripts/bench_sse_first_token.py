"""SSE 首字延迟基准脚本（对真实运行中的服务打点，不含 mock）。

用法：
    # 终端 1：启动服务（示例，端口 8000）
    .\\.venv\\Scripts\\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000

    # 终端 2：测量
    .\\.venv\\Scripts\\python.exe scripts\\bench_sse_first_token.py --question "用一句话介绍你自己"

环境变量：
    API_BASE  默认 http://127.0.0.1:8000
    API_KEY   服务端启用鉴权时必填（请求头 X-API-Key）

输出（JSON）：
    first_data_ms  首个非空 data 事件到达时间（相对请求开始）
    total_ms       流结束（[DONE]）时间
    chars          累积文本长度
    note           无有效 LLM Key 时服务端会先回错误文本，请结合内容判断

注意：只有配置了有效 LLM Key 时，first_data_ms 才是真实「首字延迟」；
LLM 返回 401/超时的情况下该数值只代表错误事件到达时间。
"""
import argparse
import json
import os
import sys
import time

import httpx


def main() -> int:
    parser = argparse.ArgumentParser(description="测量 /api/chat/stream 的首字延迟")
    parser.add_argument("--base", default=os.getenv("API_BASE", "http://127.0.0.1:8000"))
    parser.add_argument("--key", default=os.getenv("API_KEY", ""))
    parser.add_argument("--question", default="用一句话介绍你自己")
    parser.add_argument("--session", default="bench-sse-first-token")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    headers = {"Accept": "text/event-stream"}
    if args.key:
        headers["X-API-Key"] = args.key

    payload = {"question": args.question, "session_id": args.session}
    started = time.perf_counter()
    first_data_ms = None
    chars = 0
    text_parts = []
    status = None

    with httpx.Client(timeout=args.timeout) as client:
        with client.stream("POST", f"{args.base}/api/chat/stream",
                           json=payload, headers=headers) as response:
            status = response.status_code
            if status != 200:
                body = response.read().decode("utf-8", errors="replace")
                print(json.dumps({
                    "http_status": status,
                    "body": body[:500],
                    "first_data_ms": None,
                    "total_ms": round((time.perf_counter() - started) * 1000, 1),
                    "chars": 0,
                }, ensure_ascii=False))
                return 1

            for line in response.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data = line[len("data: "):]
                if data == "[DONE]":
                    break
                if first_data_ms is None:
                    first_data_ms = round((time.perf_counter() - started) * 1000, 1)
                data = data.replace("\\n", "\n")
                chars += len(data)
                text_parts.append(data)

    result = {
        "http_status": status,
        "first_data_ms": first_data_ms,
        "total_ms": round((time.perf_counter() - started) * 1000, 1),
        "chars": chars,
        "answer_head": "".join(text_parts)[:120],
        "base": args.base,
    }
    print(json.dumps(result, ensure_ascii=False))
    return 0 if first_data_ms is not None else 2


if __name__ == "__main__":
    sys.exit(main())
