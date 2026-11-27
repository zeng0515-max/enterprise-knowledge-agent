# 企业知识库智能问答 Agent

基于 LangChain ReAct 架构的企业级 AI 问答系统，支持 PDF 文档检索、数学计算、文件读取等功能，采用前后端分离架构，通过 MCP 协议实现工具标准化。

## 功能特性

- 真流式问答：后端 `ask_stream` 调用 LLM `.astream()`，SSE 端点直接消费增量生成器逐块下发（不再「先拿完整答案再逐字符推送」）
- 知识库检索：上传 PDF 自动构建向量知识库（Chroma + DashScope text-embedding-v2），语义检索相关文档
- 多工具协作：8 个基础业务工具 + 15 个 Git 工具（8 只读 + 7 修改，修改类默认禁用）
- 会话记忆：多轮对话上下文，内存会话缓存上限 1000 条、空闲 TTL 淘汰
- MCP 协议：MCP Client 支持 SSE / stdio，MCP Server 当前支持 stdio；工具可被 MCP 客户端发现与调用
- 安全加固：全接口 API Key 鉴权、CORS 白名单、按 Key/IP 限流、上传双上限、路径穿越防护、PDF 魔数校验、AST 安全计算

## 技术栈

| 层级 | 技术 |
|------|------|
| 前端 | Streamlit / SSE 流式传输 |
| 后端 | FastAPI / Uvicorn |
| AI 引擎 | LangChain ReAct Agent |
| LLM | 阿里云百炼 qwen3.7-max |
| Embedding | DashScope text-embedding-v2（显式注入 Chroma，不回落到本地 ONNX） |
| 向量数据库 | ChromaDB 0.5.23 |
| 工具协议 | MCP (Model Context Protocol) |

## 项目结构

```
pythonProject3/
├── app.py                     # FastAPI 后端主入口（鉴权/限流/CORS/上传配额/SSE）
├── frontend.py                # Streamlit 前端界面
├── start.py                   # 本机一键启动脚本（后端 + 前端）
├── mcp_client.py              # MCP Client（SSE / 内存直连）
├── mcp_server.py              # MCP Server（stdio）
├── requirements.txt           # 运行依赖
├── requirements-dev.txt       # 开发/测试依赖
├── pytest.ini                 # pytest 收集规则（testpaths=tests）
├── Dockerfile                 # 后端镜像（非 root + HEALTHCHECK）
├── docker-compose.yml         # backend(8000) + frontend(8501)
├── .env.example               # 环境变量模板
├── .github/workflows/ci.yml   # CI：装依赖 + 跑 pytest
├── scripts/
│   └── bench_sse_first_token.py  # 首字延迟实测脚本
├── qa_agent/
│   ├── agent.py               # ReAct Agent 核心（同步 ask + 真流式 ask_stream）
│   ├── tools.py               # 8 个基础工具 + 工具注册
│   ├── git_tools.py           # 15 个 Git 工具（写操作默认禁用）
│   ├── vectorstore.py         # 向量库（显式 DashScope embedding function）
│   ├── logger.py              # 日志与统计（完整问答日志开关）
│   └── build_kb.py            # 知识库构建脚本
├── tests/                     # pytest 用例（鉴权/限流/流式/安全回归）
└── data/
    ├── pdfs/                  # PDF 文档目录
    ├── chroma_db/             # 向量数据库存储
    └── logs/                  # 日志文件
```

## 快速开始

### 1. 独立虚拟环境（推荐，Python 3.11）

```bash
# Windows
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# Linux / macOS
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> 运行依赖在 `requirements.txt`；`requirements-dev.txt` 额外包含 pytest / pytest-asyncio / pyyaml，仅在本地开发与 CI 使用：
> `pip install -r requirements.txt -r requirements-dev.txt`
>
> 请勿在混装多个 Python 发行版的全局环境里跑本项目：`import chromadb` 会因 onnxruntime DLL 混装而失败。

### 2. 配置环境变量

```bash
cp .env.example .env   # Windows: copy .env.example .env
```

最少填写 `OPENAI_API_KEY`；生产环境必须填写 `API_KEY` 并设置 `APP_ENV=production`。完整配置项见 [.env.example](.env.example)：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `MODEL_NAME` | 空 / 百炼兼容地址 / qwen3.7-max | LLM 配置 |
| `EMBEDDING_MODEL` | text-embedding-v2 | Embedding 模型 |
| `APP_ENV` | development | `production` 时未配置 `API_KEY` 则全部业务接口 503 |
| `API_KEY` | 空 | 接口鉴权 Key，请求头 `X-API-Key` |
| `CORS_ORIGINS` | 空（dev 时 `*`） | 逗号分隔白名单；生产禁止 `*` |
| `RATE_LIMIT_ENABLED` / `RATE_LIMIT_PER_MINUTE` / `RATE_LIMIT_WINDOW_SECONDS` | true / 60 / 60 | 按 Key（无 Key 按 IP）滑动窗口限流 |
| `MAX_UPLOAD_MB` / `MAX_UPLOAD_DIR_MB` | 50 / 500 | 单文件上限 / 上传目录总容量上限 |
| `AGENT_TIMEOUT` / `LLM_TIMEOUT` | 120 / 60 | 整体问答超时 / 单次 LLM 超时（秒） |
| `MAX_SESSIONS` / `SESSION_TTL_SECONDS` | 1000 / 3600 | 内存会话缓存条数上限 / 空闲过期秒数 |
| `LOG_FULL_QA` | false | true 时日志记录较长的问题/答案正文（默认只记短预览） |

### 3. 启动服务

```bash
python start.py                 # 本机一键：后端 8000 + 前端 8501 + 浏览器
```

或分别启动：

```bash
# 后端
python app.py
# 或：python -m uvicorn app:app --host 0.0.0.0 --port 8000

# 前端（新终端）
streamlit run frontend.py --server.port 8501
```

### 4. 使用

1. 打开 `http://localhost:8501`
2. 上传 PDF 文档，点击「重建知识库」构建向量索引
3. 输入问题，AI 实时流式回答

开启鉴权（`API_KEY` 非空）后，前端会从同一份 `.env` 读取 `API_KEY` 并在请求头带上 `X-API-Key`；直接调用 API 时请自行携带：

```bash
curl -H "X-API-Key: $API_KEY" http://localhost:8000/api/stats
```

## API 接口

除 `/api/health` 外，所有接口都需要请求头 `X-API-Key`（开发模式且未配置 `API_KEY` 时放行，见下）。

| 接口 | 方法 | 说明 |
|------|------|------|
| /api/chat | POST | 普通问答 |
| /api/chat/stream | POST | 流式问答（SSE，逐块下发） |
| /api/upload_pdf | POST | 上传 PDF（单文件 ≤ `MAX_UPLOAD_MB`，目录总容量 ≤ `MAX_UPLOAD_DIR_MB`） |
| /api/rebuild_kb | POST | 重建知识库 |
| /api/search | GET | 直接检索知识库 |
| /api/stats | GET | 获取使用统计 |
| /api/health | GET | 健康检查（公开，供容器探活） |

## 安全机制

- **鉴权**：全接口 `X-API-Key` + `hmac.compare_digest` 比对；开发模式（`APP_ENV=development`）未配置 Key 时放行，便于本地调试；生产环境未配置 Key 时返回 **503 fail-closed**（`/api/health` 例外）
- **CORS**：`CORS_ORIGINS` 白名单；生产环境禁止 `*`（启动即报错）；`*` 与 `allow_credentials` 互斥（命中 `*` 时强制 `allow_credentials=False`）
- **限流**：按 API Key（无 Key 按客户端 IP）滑动窗口，超限返回 429 + `Retry-After`
- **上传**：单文件上限 + 上传目录总容量上限，超限分别返回 413/507 并清理半成品文件；PDF 扩展名 + 魔数双重校验
- **路径穿越**：`pathlib.resolve().relative_to()` 严格目录边界校验
- **文件读取**：限定 `data/files` 目录 + 10000 字符上限
- **输入校验**：session_id 正则、搜索词长度、k 值范围、问题长度
- **错误处理**：统一返回通用提示，不暴露内部异常
- **XSS 防护**：前端对用户输入 `html.escape()`
- **数学计算**：AST 解析替代 `eval`，并限制节点数/深度/幂指数/结果位数

## SSE 流式与首字延迟

实现方式：

1. `qa_agent/agent.py::ask_stream` 用 `llm.astream()` 消费 LLM 增量；ReAct 工具链路在第一轮流式结果聚合出 `tool_calls` 后执行工具，最终总结轮同样用 `.astream()` 下发；
2. `app.py::chat_stream` 直接 `async for chunk in ask_stream(...)` 逐块写 SSE，不做整段缓冲；
3. `X-Accel-Buffering: no` 关闭反向代理缓冲；
4. LLM/工具初始化不在事件循环上做：服务启动时 lifespan 用 `asyncio.to_thread(initialize)` 预热（失败只告警、不阻断启动），`ask_stream` 首次请求同样走 `asyncio.to_thread(initialize)`，并发首次请求由双重检查锁保证只初始化一次。

**首字延迟实测状况（2026-11-27）**：本机 `.env` 中的 `OPENAI_API_KEY` 实测返回 `401 invalid_api_key`，因此**真实 LLM 首字延迟未测量**，README 不提供未经验证的数字。已验证的是「边收边发」的代码路径：

- `tests/test_api_security.py::test_sse_endpoint_streams_first_chunk_before_generation_finishes`：mock 生成器先产出首段、0.3s 后产出第二段，断言首个 SSE 事件在 0.25s 内到达且总时长显著更长；
- `tests/test_agent_runtime.py::test_ask_stream_yields_incrementally_not_after_full_answer`：mock LLM 两个 chunk 之间 sleep 0.25s，断言首字先到、第二个增量在后。

拿到有效 Key 后可这样测量（脚本已入库）：

```bash
# 终端 1
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
# 终端 2（服务端启用鉴权时设置 API_KEY）
.\.venv\Scripts\python.exe scripts\bench_sse_first_token.py --question "用一句话介绍你自己"
```

输出 `first_data_ms`（首个 `data:` 事件）与 `total_ms`（收到 `[DONE]`），二者差距体现流式收益。若首个 data 内容是「请求出错 / 401」，说明 Key 无效，该数值不代表首字延迟。

## 会话与并发

- 会话历史存在进程内存：`dict[session_id -> (last_access, messages)]`；
- **`MAX_SESSIONS=1000` 是缓存条数上限，不是并发会话数**；超过上限淘汰最久未访问的会话；
- 空闲超过 `SESSION_TTL_SECONDS`（默认 3600s）的会话在读写时被动淘汰；读取会刷新空闲计时；
- LLM 并发受 `ThreadPoolExecutor(max_workers=4)` 限制；多副本部署时各进程内存独立，需要共享会话请改用外部存储。

## 反思机制（如实说明）

`_reflect_on_result()` 是**基础骨架**：只判断工具结果是否为「非空且非错误提示」，决定是否进入下一轮/最终总结；它**不是 LLM 质量打分**，也不评估答案与问题的一致性。

## MCP 接入

```bash
# MCP Server（stdio）
python mcp_server.py

# MCP Client
python -c "from mcp_client import MCPToolAdapter"
```

- MCP Client 支持 **SSE**、**stdio** 与 **内存直连** 三种连接方式（`stdio_command` 参数拉起本地 Server 子进程）；
- MCP Server 当前仅实现 **stdio** transport（`mcp_server.py`）；
- 工具清单与 `qa_agent.get_agent_info()` 一致：8 个基础业务工具 + 15 个 Git 工具。

```python
# 三种连接方式示例
from mcp_client import MCPToolAdapter

sse = MCPToolAdapter(server_url="http://localhost:8001/sse")
stdio = MCPToolAdapter(stdio_command="python", stdio_args=["mcp_server.py"], stdio_cwd=".")
memory = MCPToolAdapter()  # 内存直连
```


Git 写工具（`git_add/commit/pull/push/checkout/stash/stash_pop`）默认被 `ALLOW_GIT_MODIFICATIONS=False` 禁用，调用会返回「Git修改操作已被管理员禁用」；默认系统提示词也不会列出这些工具，避免模型反复发起无效调用。

## 测试

```bash
pip install -r requirements-dev.txt
python -m pytest -q -p no:cacheprovider
```

测试覆盖：鉴权（401/503/公开健康检查）、限流 429、上传单文件/磁盘配额、SSE 逐块下发、真流式时序、`ask()` 超时、会话 TTL 淘汰、工具数量与 Git 写工具提示词裁剪、路径穿越、PDF 魔数、MCP stdio/内存直连、AST 计算防护。

CI：`.github/workflows/ci.yml` 在 push / PR 时安装 `requirements.txt + requirements-dev.txt` 并运行 pytest。

## 部署（Docker）

```bash
docker compose up --build -d
# 后端 http://localhost:8000，前端 http://localhost:8501
```

- Dockerfile 以非 root 用户（uid 10001）运行，`HEALTHCHECK` 用 Python 标准库探测 `/api/health`；
- compose 内 backend / frontend 共用同一镜像，不挂载宿主 docker socket；
- 容器挂载 `./data:/app/data`，Linux 宿主需保证该目录对 uid 10001 可写（如 `sudo chown -R 10001:10001 ./data`）；
- 生产环境请在 `.env` 设置 `APP_ENV=production`、`API_KEY`、显式 `CORS_ORIGINS`（禁止 `*`）。

> **构建状态**：本机未安装 Docker，`docker build` / `docker compose up` **未实测**；仅做了静态校验（compose YAML 可解析、Dockerfile 引用的文件均存在、命令与端口与 compose 一致）。

## 架构设计

```
用户 → Streamlit 前端 → SSE 流式请求 → FastAPI 后端（鉴权/限流/CORS）
                                             ↓
                                       ReAct Agent
                                   ───────┼───────
                                   ↓       ↓       ↓
                             LLM流式  工具调用  会话记忆(TTL)
                                   ↓
                             MCP Client
                                   ↓
                             具体工具实现
```

## License

MIT
