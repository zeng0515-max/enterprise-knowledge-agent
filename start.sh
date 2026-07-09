#!/bin/bash
# 启动脚本：同时运行FastAPI后端和Streamlit前端

echo "========================================="
echo "  企业知识库问答Agent 启动中..."
echo "========================================="

# 启动FastAPI后端
echo "[1/2] 启动 FastAPI 后端 (端口 8000)..."
python app.py &
BACKEND_PID=$!

# 等待后端启动
sleep 3

# 启动Streamlit前端
echo "[2/2] 启动 Streamlit 前端 (端口 8501)..."
streamlit run frontend.py --server.port 8501 --server.address 0.0.0.0 --server.headless true &
FRONTEND_PID=$!

echo ""
echo "========================================="
echo "  服务已启动！"
echo "  FastAPI:  http://localhost:8000/docs"
echo "  Streamlit: http://localhost:8501"
echo "========================================="

# 等待进程
wait $BACKEND_PID $FRONTEND_PID
