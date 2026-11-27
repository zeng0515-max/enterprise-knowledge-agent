FROM python:3.11-slim

# 无缓冲输出 + 不生成 .pyc，方便容器日志与镜像瘦身
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 系统依赖：libgomp1 供 onnxruntime / hnswlib 运行时使用
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 依赖层（先装依赖，最大化层缓存）
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# 运行所需源码（tests/ 不进入镜像；.env 由 compose env_file / 运行时注入）
COPY qa_agent/ ./qa_agent/
COPY app.py frontend.py mcp_server.py mcp_client.py ./

# 数据目录 + 非 root 运行
RUN mkdir -p data/pdfs data/chroma_db data/logs data/files \
    && useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000 8501

# 镜像不一定有 curl，用标准库探活（/api/health 免鉴权）
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3).status == 200 else 1)"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
