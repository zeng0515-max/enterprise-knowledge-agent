"""API 安全与流式行为测试：鉴权、生产 fail-closed、限流、上传配额、SSE 逐块下发。"""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import app as app_module
from app import SlidingWindowRateLimiter


class _FakeRequest:
    """中间件单测用的最小请求对象（可塞入任意非 ASCII 头值）。"""

    def __init__(self, path, headers, method="POST"):
        self.method = method
        self.url = SimpleNamespace(path=path)
        self.headers = headers
        self.client = SimpleNamespace(host="127.0.0.1")


@pytest.fixture
def client():
    # 不使用 with：跳过 lifespan（避免生产配置校验影响单元测试）
    return TestClient(app_module.app)


@pytest.fixture
def dev_no_key(monkeypatch):
    """开发模式且未配置 API Key：业务接口放行。"""
    monkeypatch.setattr(app_module, "API_KEY", "")
    monkeypatch.setattr(app_module, "IS_PRODUCTION", False)
    monkeypatch.setattr(app_module, "RATE_LIMIT_ENABLED", False)


def _auth(monkeypatch, key="test-secret"):
    monkeypatch.setattr(app_module, "API_KEY", key)
    monkeypatch.setattr(app_module, "IS_PRODUCTION", False)
    monkeypatch.setattr(app_module, "RATE_LIMIT_ENABLED", False)
    return {"X-API-Key": key}


def test_health_is_public(client, monkeypatch):
    monkeypatch.setattr(app_module, "API_KEY", "test-secret")
    monkeypatch.setattr(app_module, "IS_PRODUCTION", False)
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_protected_endpoint_requires_api_key(client, monkeypatch):
    _auth(monkeypatch)

    unauthorized = client.get("/api/stats")
    assert unauthorized.status_code == 401
    assert "X-API-Key" in unauthorized.headers["WWW-Authenticate"]

    wrong = client.get("/api/stats", headers={"X-API-Key": "wrong"})
    assert wrong.status_code == 401

    authorized = client.get("/api/stats", headers={"X-API-Key": "test-secret"})
    assert authorized.status_code == 200


def test_production_without_api_key_fails_closed(client, monkeypatch):
    monkeypatch.setattr(app_module, "API_KEY", "")
    monkeypatch.setattr(app_module, "IS_PRODUCTION", True)
    monkeypatch.setattr(app_module, "RATE_LIMIT_ENABLED", False)

    response = client.get("/api/stats")
    assert response.status_code == 503
    # 健康探针保持公开，否则容器无法探活
    assert client.get("/api/health").status_code == 200


def test_dev_without_api_key_allows_requests(client, dev_no_key):
    assert client.get("/api/stats").status_code == 200


def test_rate_limit_returns_429_after_quota(client, monkeypatch):
    _auth(monkeypatch, key="rate-key")
    monkeypatch.setattr(app_module, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(app_module, "_rate_limiter", SlidingWindowRateLimiter(2, 60))
    headers = {"X-API-Key": "rate-key"}

    assert client.get("/api/stats", headers=headers).status_code == 200
    assert client.get("/api/stats", headers=headers).status_code == 200
    limited = client.get("/api/stats", headers=headers)
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 0

    # 重置限流器（等价于窗口过期）后恢复放行
    monkeypatch.setattr(app_module, "_rate_limiter", SlidingWindowRateLimiter(2, 60))
    assert client.get("/api/stats", headers=headers).status_code == 200


def test_rate_limiter_sliding_window_unit():
    limiter = SlidingWindowRateLimiter(2, window_seconds=1.0)
    assert limiter.check("k", now=100.0)[0] is True
    assert limiter.check("k", now=100.1)[0] is True
    allowed, retry_after, _ = limiter.check("k", now=100.2)
    assert allowed is False
    assert retry_after > 0
    # 窗口滑过后恢复
    assert limiter.check("k", now=101.5)[0] is True


def test_upload_single_file_cap(client, dev_no_key, monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(app_module, "MAX_UPLOAD_SIZE", 10)

    response = client.post(
        "/api/upload_pdf",
        files={"file": ("big.pdf", b"%PDF-1.4\n" + b"x" * 100, "application/pdf")},
    )

    assert response.status_code == 413
    assert list(tmp_path.glob("*.pdf")) == []


def test_upload_rejects_when_disk_quota_reached(client, dev_no_key, monkeypatch, tmp_path):
    (tmp_path / "existing.pdf").write_bytes(b"12345")
    monkeypatch.setattr(app_module, "UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(app_module, "MAX_UPLOAD_DIR_SIZE", 5)

    response = client.post(
        "/api/upload_pdf",
        files={"file": ("new.pdf", b"%PDF-1.4\nhello", "application/pdf")},
    )

    assert response.status_code == 507
    assert [p.name for p in tmp_path.glob("*.pdf")] == ["existing.pdf"]


def test_upload_rejects_when_upload_exceeds_remaining_quota(client, dev_no_key, monkeypatch, tmp_path):
    (tmp_path / "existing.pdf").write_bytes(b"12345")
    monkeypatch.setattr(app_module, "UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(app_module, "MAX_UPLOAD_DIR_SIZE", 20)
    monkeypatch.setattr(app_module, "MAX_UPLOAD_SIZE", 1024)

    response = client.post(
        "/api/upload_pdf",
        files={"file": ("new.pdf", b"%PDF-1.4\n" + b"y" * 100, "application/pdf")},
    )

    assert response.status_code == 507
    assert [p.name for p in tmp_path.glob("*.pdf")] == ["existing.pdf"]


def test_sse_endpoint_streams_first_chunk_before_generation_finishes(client, dev_no_key, monkeypatch):
    async def fake_stream(question, session_id):
        yield "第一段"
        await asyncio.sleep(0.3)
        yield "第二段"

    monkeypatch.setattr(app_module, "ask_stream", fake_stream)

    started = time.perf_counter()
    with client.stream(
        "POST", "/api/chat/stream", json={"question": "你好"}
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers.get("x-accel-buffering") == "no"
        lines = (line for line in response.iter_lines() if line)
        first = next(lines)
        first_at = time.perf_counter() - started
        remaining = list(lines)
        total = time.perf_counter() - started

    assert first == "data: 第一段"
    assert any(line == "data: 第二段" for line in remaining)
    assert remaining[-1] == "data: [DONE]"
    assert first_at < 0.25
    assert total - first_at >= 0.2


def test_sse_escapes_newlines_within_chunk(client, dev_no_key, monkeypatch):
    async def fake_stream(question, session_id):
        yield "第一行\n第二行"

    monkeypatch.setattr(app_module, "ask_stream", fake_stream)

    with client.stream("POST", "/api/chat/stream", json={"question": "hi"}) as response:
        payload = [line for line in response.iter_lines() if line]

    assert "data: 第一行\\n第二行" in payload


def test_non_ascii_api_key_header_returns_401_not_500(monkeypatch):
    """非 ASCII 的 X-API-Key 不能让 hmac.compare_digest 抛 TypeError（→500）。"""
    monkeypatch.setattr(app_module, "API_KEY", "test-secret")
    monkeypatch.setattr(app_module, "IS_PRODUCTION", False)
    monkeypatch.setattr(app_module, "RATE_LIMIT_ENABLED", False)

    async def call_next(request):
        return JSONResponse({"ok": True})

    request = _FakeRequest("/api/stats", {"X-API-Key": "密钥-café"})
    response = asyncio.run(app_module.security_middleware(request, call_next))

    assert response.status_code == 401


def test_lifespan_preheat_runs_off_event_loop(monkeypatch):
    monkeypatch.setattr(app_module, "IS_PRODUCTION", False)
    monkeypatch.setattr(app_module, "API_KEY", "")
    monkeypatch.setattr(app_module, "RATE_LIMIT_ENABLED", False)

    threads = []

    def fake_initialize():
        threads.append(threading.current_thread().name)

    monkeypatch.setattr(app_module, "initialize", fake_initialize)

    with TestClient(app_module.app) as client:
        assert client.get("/api/health").status_code == 200

    assert threads, "lifespan 没有触发预热"
    assert threads[0] != threading.main_thread().name


def test_lifespan_preheat_failure_does_not_block_startup(monkeypatch):
    monkeypatch.setattr(app_module, "IS_PRODUCTION", False)
    monkeypatch.setattr(app_module, "API_KEY", "")
    monkeypatch.setattr(app_module, "RATE_LIMIT_ENABLED", False)

    def boom():
        raise RuntimeError("invalid api key / network down")

    monkeypatch.setattr(app_module, "initialize", boom)

    with TestClient(app_module.app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/stats").status_code == 200
