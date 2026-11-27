"""Streamlit 前端 - 年轻化 UI 设计"""
import os
import re
import html as html_module
import streamlit as st
import requests
import time

st.set_page_config(
    page_title="AI 智能助手",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = os.getenv("API_BASE", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "").strip()


def _api_headers() -> dict:
    """后端启用 API Key 鉴权时，所有请求带上 X-API-Key。"""
    return {"X-API-Key": API_KEY} if API_KEY else {}

# ---- 年轻化 CSS 样式 ----
st.markdown("""
<style>
    /* ===== 全局 ===== */
    .stApp {
        background: #fafafa !important;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
    }

    /* ===== 主标题 ===== */
    .main-title {
        font-size: 1.8rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.1rem;
        background: linear-gradient(135deg, #6366f1, #ec4899, #f59e0b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: 1px;
    }

    .sub-title {
        text-align: center;
        color: #9ca3af;
        font-size: 0.8rem;
        margin-bottom: 1.5rem;
        font-weight: 400;
    }

    /* ===== 聊天气泡 - 用户 ===== */
    .user-bubble {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        padding: 12px 18px;
        border-radius: 20px 20px 6px 20px;
        margin: 6px 0;
        max-width: 72%;
        margin-left: auto;
        font-size: 0.95rem;
        line-height: 1.6;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.25);
    }

    /* ===== 聊天气泡 - AI (st.chat_message) ===== */
    .stChatMessage[data-testid="stChatMessage"]:nth-child(even) .stMarkdown,
    .stChatMessage .stMarkdown {
        background: white;
        color: #1f2937;
        padding: 18px 22px;
        border-radius: 6px 20px 20px 20px;
        margin: 6px 0;
        max-width: 82%;
        font-size: 0.95rem;
        line-height: 1.8;
        border: 1px solid #f3f4f6;
        box-shadow: 0 2px 12px rgba(0, 0, 0, 0.06);
    }

    .stChatMessage .stMarkdown strong {
        color: #6366f1;
        font-weight: 700;
    }

    .stChatMessage .stMarkdown hr {
        border: none;
        border-top: 1.5px dashed #e5e7eb;
        margin: 14px 0 10px 0;
    }

    .stChatMessage .stMarkdown p {
        margin: 5px 0;
        color: #374151;
    }

    .stChatMessage .stMarkdown ul,
    .stChatMessage .stMarkdown ol {
        padding-left: 22px;
        margin: 6px 0;
    }

    .stChatMessage .stMarkdown li {
        margin: 3px 0;
        color: #4b5563;
    }

    .stChatMessage .stMarkdown code {
        background: #f0f0ff;
        padding: 2px 7px;
        border-radius: 5px;
        font-size: 0.87em;
        color: #6366f1;
        font-family: 'SF Mono', 'Fira Code', monospace;
    }

    .stChatMessage .stMarkdown pre {
        background: #1e1e2e;
        padding: 14px 18px;
        border-radius: 10px;
        overflow-x: auto;
        margin: 10px 0;
    }

    .stChatMessage .stMarkdown pre code {
        background: none;
        padding: 0;
        color: #cdd6f4;
    }

    .stChatMessage .stMarkdown table {
        border-collapse: collapse;
        margin: 10px 0;
        width: 100%;
    }

    .stChatMessage .stMarkdown th,
    .stChatMessage .stMarkdown td {
        border: 1px solid #e5e7eb;
        padding: 9px 14px;
        text-align: left;
    }

    .stChatMessage .stMarkdown th {
        background: #f5f3ff;
        color: #6366f1;
        font-weight: 600;
    }

    /* ===== 侧边栏 ===== */
    section[data-testid="stSidebar"] {
        background: #ffffff !important;
        border-right: 1px solid #f3f4f6 !important;
    }

    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #6366f1 !important;
        font-weight: 700 !important;
    }

    section[data-testid="stSidebar"] .stMetric label {
        color: #9ca3af !important;
        font-size: 0.72rem !important;
    }

    section[data-testid="stSidebar"] .stMetric div[data-testid="stMetricValue"] {
        color: #1f2937 !important;
        font-weight: 700 !important;
    }

    section[data-testid="stSidebar"] .stSuccess {
        background: #f0fdf4 !important;
        border: 1px solid #bbf7d0 !important;
        border-radius: 10px !important;
    }

    section[data-testid="stSidebar"] .stSuccess div {
        color: #16a34a !important;
        font-weight: 500 !important;
    }

    /* ===== 输入框 ===== */
    div[data-testid="stChatInput"] {
        background: white !important;
        border: 2px solid #e5e7eb !important;
        border-radius: 16px !important;
        transition: border-color 0.2s !important;
    }

    div[data-testid="stChatInput"]:focus-within {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.1) !important;
    }

    div[data-testid="stChatInput"] textarea {
        color: #1f2937 !important;
        font-size: 1rem !important;
        background: transparent !important;
    }

    div[data-testid="stChatInput"] textarea::placeholder {
        color: #c4c4c4 !important;
    }

    div[data-testid="stChatInput"] button {
        background: #6366f1 !important;
        border-radius: 12px !important;
    }

    div[data-testid="stChatInput"] button svg {
        fill: white !important;
    }

    /* ===== 按钮 ===== */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 10px 20px !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        transition: all 0.2s ease !important;
        width: 100% !important;
        box-shadow: 0 2px 8px rgba(99, 102, 241, 0.2) !important;
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, #818cf8, #a78bfa) !important;
        box-shadow: 0 4px 16px rgba(99, 102, 241, 0.35) !important;
        transform: translateY(-1px) !important;
    }

    /* ===== 文件上传 ===== */
    section[data-testid="stFileUploader"] {
        background: #fafafa !important;
        border: 2px dashed #e5e7eb !important;
        border-radius: 14px !important;
        padding: 18px !important;
    }

    section[data-testid="stFileUploader"]:hover {
        border-color: #6366f1 !important;
        background: #f5f3ff !important;
    }

    /* ===== 隐藏 Streamlit branding ===== */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header[data-testid="stHeader"] { background: #fafafa !important; }

    /* ===== 滚动条 ===== */
    ::-webkit-scrollbar { width: 5px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #d1d5db; border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: #9ca3af; }

    /* ===== 分隔线 ===== */
    hr {
        border-color: #f3f4f6 !important;
    }

    /* ===== 欢迎动画 ===== */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .welcome-card {
        animation: fadeInUp 0.5s ease;
    }
</style>
""", unsafe_allow_html=True)


def check_backend():
    try:
        r = requests.get(f"{API_BASE}/api/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def call_api_stream(question: str, session_id: str):
    """流式请求，每次只 yield 新增的文本片段（使用二进制模式避免 UTF-8 截断）"""
    try:
        resp = requests.post(
            f"{API_BASE}/api/chat/stream",
            json={"question": question, "session_id": session_id},
            headers=_api_headers(),
            timeout=120,
            stream=True,
        )
        resp.raise_for_status()
    except requests.exceptions.HTTPError:
        yield "请求失败，请稍后重试"
        return
    except requests.exceptions.ConnectionError:
        yield "无法连接后端服务，请确认 app.py 已启动"
        return
    except requests.exceptions.Timeout:
        yield "请求超时，请稍后重试"
        return
    except requests.exceptions.RequestException:
        yield "网络异常，请稍后重试"
        return

    # 使用二进制模式，手动处理 UTF-8 解码，避免多字节字符被截断
    buffer = b""
    text_buffer = ""

    for chunk in resp.iter_content(chunk_size=512, decode_unicode=False):
        if not chunk:
            continue
        buffer += chunk
        # 尝试解码缓冲区中的完整 UTF-8 字符
        try:
            text = buffer.decode("utf-8")
            buffer = b""
        except UnicodeDecodeError:
            # UTF-8 字符被截断，保留缓冲区等待下一个 chunk
            if len(buffer) < 4:
                continue
            # 缓冲区超过 4 字节仍无法解码，说明数据有问题
            text = buffer.decode("utf-8", errors="replace")
            buffer = b""

        text_buffer += text
        # 按行分割，处理 SSE 格式（每行 data: xxx\n\n）
        while "\n" in text_buffer:
            line, text_buffer = text_buffer.split("\n", 1)
            line = line.strip()
            if line.startswith("data: "):
                data_line = line[6:]
                if data_line == "[DONE]":
                    return
                # 跳过空data行，避免前端无响应
                if not data_line:
                    continue
                # 将后端编码的 \\n 还原为换行符
                yield data_line.replace("\\n", "\n")
            elif line == "":
                # 空行（事件分隔符），跳过
                pass

    # 连接关闭时，处理残留缓冲数据（可能包含多行）
    text_buffer = text_buffer.strip()
    if text_buffer:
        for residual_line in text_buffer.split("\n"):
            residual_line = residual_line.strip()
            if residual_line.startswith("data: "):
                data_line = residual_line[6:]
                if data_line != "[DONE]" and data_line:
                    yield data_line.replace("\\n", "\n")


def upload_pdf(file) -> dict:
    resp = requests.post(
        f"{API_BASE}/api/upload_pdf",
        files={"file": (file.name, file.getvalue(), "application/pdf")},
        headers=_api_headers(),
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def rebuild_kb() -> dict:
    resp = requests.post(f"{API_BASE}/api/rebuild_kb", headers=_api_headers(), timeout=300)
    resp.raise_for_status()
    return resp.json()


def get_stats() -> dict:
    resp = requests.get(f"{API_BASE}/api/stats", headers=_api_headers(), timeout=10)
    resp.raise_for_status()
    return resp.json()


def clean_markdown(text: str) -> str:
    """清理 AI 输出中的 markdown 符号，确保美观显示"""
    # 移除 ** 和 *（加粗/斜体标记）
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    # 移除 # 标题标记
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    # 移除 --- 分隔线
    text = re.sub(r'\n---\n', '\n', text)
    # 移除行首的 - 列表标记（转为 · ）
    text = re.sub(r'^- ', '· ', text, flags=re.MULTILINE)
    # 修复中文名字中的异常连字符（如 "朝辉- 朝" → "朝辉 朝"）
    # 只匹配中文字符后的异常连字符，不影响英文连字符单词
    text = re.sub(r'([\u4e00-\u9fa5])-\s+([\u4e00-\u9fa5])', r'\1 \2', text)
    return text


# ---- 侧边栏 ----
with st.sidebar:
    st.markdown('<h1 style="color:#6366f1; font-size:1.3rem; margin-bottom:0.8rem; font-weight:800;">设置</h1>', unsafe_allow_html=True)

    if not check_backend():
        st.error("后端服务未启动！\n\n请先运行：`python app.py`")
        st.stop()

    st.success("已连接")
    st.divider()

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(time.time())

    if st.button("新对话", use_container_width=True):
        st.session_state.session_id = str(time.time())
        st.session_state.messages = []
        st.rerun()

    st.caption(f"会话ID: {st.session_state.session_id[:8]}...")
    st.divider()

    st.markdown('<h3 style="color:#6366f1; margin-bottom:0.5rem; font-weight:700;">知识库管理</h3>', unsafe_allow_html=True)

    uploaded = st.file_uploader("上传PDF文档", type=["pdf"], accept_multiple_files=True)
    if uploaded:
        for f in uploaded:
            with st.spinner(f"正在上传 {f.name}..."):
                try:
                    result = upload_pdf(f)
                    st.success(result["message"])
                except Exception:
                    st.error("上传失败，请检查文件格式")

    if st.button("重建知识库", use_container_width=True):
        with st.spinner("正在构建知识库..."):
            try:
                result = rebuild_kb()
                st.success(f"构建完成！共 {result['chunk_count']} 个文本块")
            except Exception:
                st.error("构建失败：知识库处理出错")

    st.divider()

    st.markdown('<h3 style="color:#6366f1; margin-bottom:0.5rem; font-weight:700;">使用统计</h3>', unsafe_allow_html=True)
    try:
        stats = get_stats()
        col1, col2 = st.columns(2)
        col1.metric("问答次数", stats.get("qa_count", 0))
        col2.metric("调用次数", stats.get("total_calls", 0))
        col3, col4 = st.columns(2)
        col3.metric("Token消耗", stats.get("total_tokens", 0))
        avg_ms = stats.get("avg_response_time_ms", 0)
        col4.metric("平均耗时", f"{avg_ms:.0f}ms")
    except Exception:
        st.info("暂无数据")


# ---- 主界面 ----
st.markdown('<div class="main-title">AI 智能助手</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">基于 LangChain + ReAct | 支持文档检索、数学计算、文件读取</div>', unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

# 欢迎卡片（无消息时显示）
if len(st.session_state.messages) == 0:
    st.markdown("""
    <div class="welcome-card" style="text-align:center; padding: 40px 20px;">
        <div style="font-size: 3rem; margin-bottom: 12px;">你好！</div>
        <div style="color: #6b7280; font-size: 1rem; line-height: 1.8;">
            我可以帮你：<br>
            <span style="color:#6366f1; font-weight:600;">知识问答</span> |
            <span style="color:#ec4899; font-weight:600;">数学计算</span> |
            <span style="color:#f59e0b; font-weight:600;">文件读取</span> |
            <span style="color:#10b981; font-weight:600;">日常聊天</span>
        </div>
        <div style="color: #d1d5db; font-size: 0.85rem; margin-top: 16px;">
            在下方输入你的问题吧
        </div>
    </div>
    """, unsafe_allow_html=True)

# 显示历史消息
for msg in st.session_state.messages:
    if msg["role"] == "user":
        # XSS防护：对用户输入进行HTML转义
        safe_text = html_module.escape(msg["content"])
        st.markdown(f'<div class="user-bubble">{safe_text}</div>', unsafe_allow_html=True)
    else:
        # AI 回复：统一使用 st.chat_message 渲染，与流式输出保持一致
        with st.chat_message("assistant"):
            st.markdown(clean_markdown(msg["content"]))

# 输入框
if prompt := st.chat_input("输入你的问题..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    # XSS防护：对用户输入进行HTML转义
    safe_prompt = html_module.escape(prompt)
    st.markdown(f'<div class="user-bubble">{safe_prompt}</div>', unsafe_allow_html=True)

    with st.chat_message("assistant"):
        full_answer = ""
        try:
            for chunk in call_api_stream(prompt, st.session_state.session_id):
                full_answer += chunk
            # 流式接收完成后一次性渲染，避免 st.empty() 在 chat_message 内更新失败
            st.markdown(clean_markdown(full_answer))
            st.session_state.messages.append({"role": "assistant", "content": full_answer})
        except Exception:
            error_msg = "请求出错，请稍后重试"
            st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
