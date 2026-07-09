"""FastAPI 后端服务：Agent问答接口 + 知识库管理 + 统计"""
import os
import uuid
import time
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional

load_dotenv(override=True)

from qa_agent.agent import ask, ask_stream
from qa_agent.vectorstore import build_vectorstore, search_documents, invalidate_cache
from qa_agent.logger import get_stats

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "data", "pdfs")
os.makedirs(UPLOAD_DIR, exist_ok=True)

MAX_UPLOAD_SIZE = 200 * 1024 * 1024  # 200MB
MAX_QUESTION_LENGTH = 2000  # 问题最大长度


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="企业知识库问答Agent", version="1.0.0", lifespan=lifespan)

# CORS 配置：生产环境应限制 allow_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO: 生产环境改为具体域名
    allow_methods=["*"],
    allow_headers=["*"],
)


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
        raise HTTPException(status_code=500, detail="Agent处理出错")
    elapsed = (time.perf_counter() - start) * 1000

    return ChatResponse(
        answer=answer,
        session_id=session_id,
        response_time_ms=round(elapsed, 2),
    )


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    """流式问答接口（SSE）"""
    session_id = req.session_id or str(uuid.uuid4())

    async def generate():
        try:
            async for chunk in ask_stream(req.question, session_id):
                # 跳过空chunk，避免发送空SSE事件导致前端无响应
                if not chunk:
                    continue
                # SSE 标准：每个 chunk 作为单个 data 行发送，用 \n\n 标记事件结束
                # 将 chunk 中的换行符编码为 \\n，保持单行格式
                escaped_chunk = chunk.replace("\n", "\\n")
                yield f"data: {escaped_chunk}\n\n"
        except Exception:
            yield "data: 请求出错\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/api/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """上传PDF文件到知识库目录"""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="只支持PDF文件")

    # 文件名安全校验：防止路径穿越攻击
    filename = os.path.basename(file.filename)
    if not filename or filename != file.filename:
        raise HTTPException(status_code=400, detail="非法文件名")

    # 读取并校验大小
    content = await file.read()
    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"文件过大，最大支持 {MAX_UPLOAD_SIZE // (1024*1024)}MB",
        )

    # PDF文件头校验（魔数：%PDF）
    if len(content) < 5 or not content[:5].startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="文件不是有效的PDF格式")

    # 处理重名
    filepath = os.path.join(UPLOAD_DIR, filename)
    if os.path.exists(filepath):
        name, ext = os.path.splitext(filename)
        filepath = os.path.join(UPLOAD_DIR, f"{name}_{uuid.uuid4().hex[:8]}{ext}")

    with open(filepath, "wb") as f:
        f.write(content)

    return {"message": f"文件 {filename} 上传成功"}


@app.post("/api/rebuild_kb")
async def rebuild_kb(req: RebuildRequest = RebuildRequest()):
    """重新构建知识库"""
    pdf_dir = req.pdf_dir or UPLOAD_DIR
    # 安全校验：限制只能使用默认上传目录或已知的安全目录
    pdf_dir = os.path.normpath(pdf_dir)
    if not pdf_dir.startswith(os.path.normpath(UPLOAD_DIR)):
        raise HTTPException(status_code=400, detail="非法的PDF目录路径")
    try:
        collection = build_vectorstore(pdf_dir)
        count = collection.count()
        # 清除向量数据库缓存，确保下次检索使用新数据
        invalidate_cache()
        return {"message": "知识库重建成功", "chunk_count": count}
    except Exception:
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
        docs = search_documents(q, k)
        results = []
        for doc in docs:
            results.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source_file", "未知"),
            })
        return {"results": results}
    except Exception:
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
