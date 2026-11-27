"""FastAPI 后端服务：Agent问答接口 + 知识库管理 + 统计

安全与部署相关环境变量（详见 .env.example / README）：
- APP_ENV: development（默认）/ production
- API_KEY: 接口鉴权 Key，请求头 X-API-Key；生产未配置时 503 拒绝
- CORS_ORIGINS: 逗号分隔白名单；生产环境禁止 *
- RATE_LIMIT_ENABLED / RATE_LIMIT_PER_MINUTE / RATE_LIMIT_WINDOW_SECONDS
- MAX_UPLOAD_MB / MAX_UPLOAD_DIR_MB
"""
import os
import math
import hmac
import time
import uuid
import asyncio
import hashlib
import logging
import threading
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

# override=False：不覆盖系统/容器注入的环境变量，只补齐缺失项
load_dotenv(override=False)

from qa_agent.agent import ask, ask_stream, initialize
from qa_agent.vectorstore import build_vectorstore, search_documents, invalidate_cache
from qa_agent.logger import get_stats
from qa_agent.tools import validate_pdf_magic_bytes

logger = logging.getLogger(__name__)

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "data", "pdfs")
os.makedirs(UPLOAD_DIR, exist_ok=True)

MAX_UPLOAD_SIZE = int(os.getenv("MAX_UPLOAD_MB", "50")) * 1024 * 1024  # 单文件上限
MAX_UPLOAD_DIR_SIZE = int(os.getenv("MAX_UPLOAD_DIR_MB", "500")) * 1024 * 1024  # 磁盘总容量上限
UPLOAD_CHUNK_SIZE = 1024 * 1024
MAX_QUESTION_LENGTH = 2000  # 问题最大长度

# ---- 安全配置 ----
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
IS_PRODUCTION = APP_ENV in {"production", "prod"}
API_KEY = os.getenv("API_KEY", "").strip()
PUBLIC_PATHS = {"/api/health"}  # 仅健康检查免鉴权（供 Docker HEALTHCHECK / 负载均衡探活）

_CORS_ENV = os.getenv("CORS_ORIGINS", "").strip()
if _CORS_ENV:
    CORS_ORIGINS = [origin.strip() for origin in _CORS_ENV.split(",") if origin.strip()]
elif IS_PRODUCTION:
    # 生产环境不提供默认 *，必须显式配置；留空 = 不启用跨域
    CORS_ORIGINS = []
else:
    CORS_ORIGINS = ["*"]

RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
RATE_LIMIT_WINDOW_SECONDS = float(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))


class SlidingWindowRateLimiter:
    """按 key 的滑动窗口限流（内存实现）。"""

    def __init__(self, limit: int, window_seconds: float = 60.0):
        self.limit = max(1, int(limit))
        self.window = float(window_seconds)
        self._hits: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str, now: Optional[float] = None) -> Tuple[bool, float, int]:
        """返回 (是否放行, 建议等待秒数, 当前窗口内计数)。"""
        now = time.monotonic() if now is None else now
        cutoff = now - self.window
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self.limit:
                retry_after = max(0.0, hits[0] + self.window - now)
                return False, retry_after, len(hits)
            hits.append(now)
            if len(self._hits) > 10000:  # 防止 key 无界增长
                for stale_key in [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]:
                    self._hits.pop(stale_key, None)
            return True, 0.0, len(hits)


_rate_limiter = SlidingWindowRateLimiter(RATE_LIMIT_PER_MINUTE, RATE_LIMIT_WINDOW_SECONDS)


def _rate_limit_key(request: Request) -> str:
    """有 API Key 按 Key 限流，否则按客户端 IP；不落明文 Key。"""
    api_key = request.headers.get("X-API-Key", "")
    if api_key:
        return "key:" + hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    client = request.client.host if request.client else "unknown"
    return "ip:" + client


@asynccontextmanager
async def lifespan(app: FastAPI):
    if IS_PRODUCTION and not API_KEY:
        logger.error("APP_ENV=production 但未配置 API_KEY：所有受保护接口将返回 503（fail-closed）")
    if IS_PRODUCTION and "*" in CORS_ORIGINS:
        logger.error("生产环境检测到 CORS_ORIGINS=*，已拒绝启动。请配置显式域名白名单。")
        raise RuntimeError("生产环境禁止 CORS_ORIGINS=*")
    # 预热 LLM 与工具（阻塞操作放线程池）；失败只告警，绝不阻断服务启动
    try:
        await asyncio.to_thread(initialize)
    except Exception:
        logger.warning("Agent 预热失败，服务继续启动（首次请求会重试初始化）", exc_info=True)
    yield


app = FastAPI(title="企业知识库问答Agent", version="1.1.0", lifespan=lifespan)

# CORS：白名单来自环境变量；* 与 allow_credentials 互斥
_allow_all_origins = "*" in CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=not _allow_all_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["X-API-Key", "Content-Type", "Accept"],
    expose_headers=["Retry-After"],
)


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    """全接口 API Key 鉴权 + 按 Key/IP 限流。"""
    path = request.url.path
    # CORS 预检与健康检查放行
    if request.method == "OPTIONS" or path in PUBLIC_PATHS:
        return await call_next(request)

    if not API_KEY:
        if IS_PRODUCTION:
            # 生产 fail-closed：未配置 Key 时拒绝所有业务请求
            return JSONResponse(
                status_code=503,
                content={"detail": "服务未配置 API_KEY，已拒绝请求（生产 fail-closed）"},
            )
    else:
        provided = request.headers.get("X-API-Key", "")
        # 统一按 UTF-8 字节比较：任一侧含非 ASCII 字符时 hmac.compare_digest 对 str 会抛 TypeError
        provided_bytes = provided.encode("utf-8", errors="replace")
        expected_bytes = API_KEY.encode("utf-8", errors="replace")
        if not hmac.compare_digest(provided_bytes, expected_bytes):
            return JSONResponse(
                status_code=401,
                content={"detail": "无效或缺失的 API Key，请通过请求头 X-API-Key 提供"},
                headers={"WWW-Authenticate": "X-API-Key"},
            )

    if RATE_LIMIT_ENABLED:
        allowed, retry_after, _count = _rate_limiter.check(_rate_limit_key(request))
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": f"请求过于频繁，请 {math.ceil(retry_after)} 秒后重试"},
                headers={"Retry-After": str(int(math.ceil(retry_after)))},
            )

    return await call_next(request)


# ---- 请求/响应模型 ----
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_LENGTH)
    session_id: Optional[str] = Field(None, max_length=100, pattern=r'^[a-zA-Z0-9_.-]+$')


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    response_time_ms: float


class RebuildRequest(BaseModel):
    pdf_dir: Optional[str] = None


# ---- API 接口 ----
@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """普通问答接口"""
    session_id = req.session_id or str(uuid.uuid4())

    start = time.perf_counter()
    try:
        answer = await ask(req.question, session_id)
    except Exception:
        logger.exception("chat 请求处理失败")
        raise HTTPException(status_code=500, detail="Agent处理出错")
    elapsed = (time.perf_counter() - start) * 1000

    return ChatResponse(
        answer=answer,
        session_id=session_id,
        response_time_ms=round(elapsed, 2),
    )


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    """流式问答接口（SSE）：直接消费 Agent 的增量生成器下发，不做整段缓冲。"""
    session_id = req.session_id or str(uuid.uuid4())

    async def generate():
        try:
            async for chunk in ask_stream(req.question, session_id):
                if not chunk:
                    continue
                # SSE 单行 data：换行转义，前端还原
                escaped_chunk = chunk.replace("\n", "\\n")
                yield f"data: {escaped_chunk}\n\n"
        except Exception:
            logger.exception("chat_stream 流式生成失败")
            yield "data: 请求出错\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 关闭 Nginx 缓冲，保证逐块下发
        },
    )


def _dir_size(path: str) -> int:
    """统计目录占用（字节），用于上传总容量限制。"""
    total = 0
    try:
        for dirpath, _dirnames, filenames in os.walk(path):
            for filename in filenames:
                file_path = os.path.join(dirpath, filename)
                try:
                    total += os.path.getsize(file_path)
                except OSError:
                    continue
    except OSError:
        return total
    return total


@app.post("/api/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """上传PDF文件到知识库目录（单文件大小 + 磁盘总容量双上限）"""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="只支持PDF文件")

    # 文件名安全校验：防止路径穿越攻击
    filename = os.path.basename(file.filename)
    if not filename or filename != file.filename:
        raise HTTPException(status_code=400, detail="非法文件名")

    used_size = await asyncio.to_thread(_dir_size, UPLOAD_DIR)
    if used_size >= MAX_UPLOAD_DIR_SIZE:
        raise HTTPException(
            status_code=507,
            detail=f"知识库存储空间已满（上限 {MAX_UPLOAD_DIR_SIZE // (1024 * 1024)}MB），请先清理旧文件",
        )
    remaining_budget = MAX_UPLOAD_DIR_SIZE - used_size

    # 处理重名
    filepath = os.path.join(UPLOAD_DIR, filename)
    if os.path.exists(filepath):
        name, ext = os.path.splitext(filename)
        filepath = os.path.join(UPLOAD_DIR, f"{name}_{uuid.uuid4().hex[:8]}{ext}")

    total_size = 0
    first_chunk = True
    too_large = False
    over_quota = False
    invalid_pdf = False

    try:
        with open(filepath, "wb") as out_file:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                if first_chunk:
                    if not validate_pdf_magic_bytes(chunk):
                        invalid_pdf = True
                        break
                    first_chunk = False
                total_size += len(chunk)
                if total_size > MAX_UPLOAD_SIZE:
                    too_large = True
                    break
                if total_size > remaining_budget:
                    over_quota = True
                    break
                out_file.write(chunk)
    except OSError:
        logger.exception("upload_pdf 文件写入失败: %s", filepath)
        _remove_uploaded_file(filepath)
        raise HTTPException(status_code=500, detail="文件保存失败")
    finally:
        await file.close()

    if too_large:
        _remove_uploaded_file(filepath)
        raise HTTPException(
            status_code=413,
            detail=f"文件过大，单文件最大支持 {MAX_UPLOAD_SIZE // (1024*1024)}MB",
        )
    if over_quota:
        _remove_uploaded_file(filepath)
        raise HTTPException(
            status_code=507,
            detail=f"上传后超出知识库存储上限（{MAX_UPLOAD_DIR_SIZE // (1024*1024)}MB），请先清理旧文件",
        )
    if invalid_pdf or first_chunk or total_size < 5:
        _remove_uploaded_file(filepath)
        raise HTTPException(status_code=400, detail="文件不是有效的PDF格式")

    return {"message": f"文件 {filename} 上传成功", "size": total_size}


def _remove_uploaded_file(filepath: str) -> None:
    """上传失败时清理半成品文件。"""
    try:
        if os.path.exists(filepath):
            os.remove(filepath)
    except OSError:
        logger.exception("清理上传文件失败: %s", filepath)


@app.post("/api/rebuild_kb")
async def rebuild_kb(req: RebuildRequest = RebuildRequest()):
    """重新构建知识库"""
    pdf_dir = req.pdf_dir or UPLOAD_DIR
    # 安全校验：限制只能使用默认上传目录或已知的安全目录
    base_dir = Path(UPLOAD_DIR).resolve()
    candidate = Path(pdf_dir).resolve()
    try:
        candidate.relative_to(base_dir)
    except ValueError:
        raise HTTPException(status_code=400, detail="非法的PDF目录路径")
    pdf_path = str(candidate)
    try:
        collection = await asyncio.to_thread(build_vectorstore, pdf_path)
        count = collection.count()
        # 清除向量数据库缓存，确保下次检索使用新数据
        invalidate_cache()
        return {"message": "知识库重建成功", "chunk_count": count}
    except Exception:
        logger.exception("知识库构建失败: %s", pdf_path)
        raise HTTPException(status_code=500, detail="知识库构建失败")


MAX_SEARCH_LENGTH = 500  # 搜索关键词最大长度


@app.get("/api/search")
async def search(q: str = "", k: int = 4):
    """直接检索知识库（不经过Agent）"""
    # 参数校验
    if not q or len(q) > MAX_SEARCH_LENGTH:
        raise HTTPException(status_code=400, detail=f"搜索关键词长度必须在1-{MAX_SEARCH_LENGTH}之间")
    if k < 1 or k > 20:
        raise HTTPException(status_code=400, detail="k值必须在1-20之间")
    try:
        docs = await asyncio.to_thread(search_documents, q, k)
        results = []
        for doc in docs:
            results.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source_file", "未知"),
            })
        return {"results": results}
    except Exception:
        logger.exception("知识库检索失败")
        raise HTTPException(status_code=500, detail="检索失败")


@app.get("/api/stats")
async def stats():
    """获取Token消耗与问答统计"""
    return get_stats()


@app.get("/api/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
