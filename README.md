# 企业知识库智能问答 Agent

基于 LangChain ReAct 架构的企业级 AI 问答系统，支持 PDF 文档检索、数学计算、文件读取等功能，采用前后端分离架构，通过 MCP 协议实现工具标准化。

## 功能特性

- 流式问答：SSE 实时流式输出，首字响应 < 1s
- 知识库检索：上传 PDF 自动构建向量知识库，语义检索相关文档
- 多工具协作：文档检索、数学计算、文件读取、时间查询
- 会话记忆：支持多轮对话，自动管理上下文
- MCP 协议：工具标准化，可被任何 MCP 客户端调用
- 安全加固：路径穿越防护、文件校验、输入限制、XSS 防护

## 技术栈

| 层级 | 技术 |
|------|------|
| 前端 | Streamlit / SSE 流式传输 |
| 后端 | FastAPI / Uvicorn |
| AI 引擎 | LangChain ReAct Agent |
| LLM | 阿里云百炼 qwen3.7-max |
| Embedding | DashScope text-embedding-v2 |
| 向量数据库 | ChromaDB |
| 工具协议 | MCP (Model Context Protocol) |

## 项目结构

```
pythonProject3/
├── app.py                  # FastAPI 后端主入口
├── frontend.py             # Streamlit 前端界面
├── start.py                # 一键启动脚本
├── mcp_server.py           # MCP 服务端
├── mcp_client.py           # MCP 客户端
├── requirements.txt        # 依赖列表
├── .env                    # 环境变量配置（不上传）
── qa_agent/
│   ├── agent.py            # ReAct Agent 核心
│   ├── tools.py            # 工具集（计算/检索/文件/时间）
│   ├── vectorstore.py      # 向量数据库模块
│   ├── logger.py           # 日志与统计
│   └── mcp_integration.py  # MCP 工具桥接层
└── data/
    ├── pdfs/               # PDF 文档目录
    ├── chroma_db/          # 向量数据库存储
    └── logs/               # 日志文件
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

创建 `.env` 文件：

```env
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
MODEL_NAME=qwen3.7-max
EMBEDDING_MODEL=text-embedding-v2
```

### 3. 启动服务

```bash
python start.py
```

自动启动后端（端口 8000）和前端（端口 8501），并打开浏览器。

或分别启动：

```bash
# 后端
python app.py

# 前端（新终端）
streamlit run frontend.py --server.port 8501
```

### 4. 使用

1. 打开浏览器访问 `http://localhost:8501`
2. 上传 PDF 文档到知识库
3. 点击"重建知识库"构建向量索引
4. 在输入框提问，AI 实时流式回答

## API 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| /api/chat | POST | 普通问答 |
| /api/chat/stream | POST | 流式问答（SSE） |
| /api/upload_pdf | POST | 上传 PDF 文档 |
| /api/rebuild_kb | POST | 重建知识库 |
| /api/search | GET | 直接检索知识库 |
| /api/stats | GET | 获取使用统计 |
| /api/health | GET | 健康检查 |

## 安全机制

- 文件上传：PDF 扩展名 + 文件头魔数校验
- 路径穿越：normpath + startswith 双重校验
- 文件读取：限定目录 + 10000 字符上限
- 输入校验：session_id 正则、搜索词长度、k 值范围
- 错误处理：统一返回通用提示，不暴露内部异常
- XSS 防护：用户输入 html.escape() 转义
- 数学计算：AST 解析替代 eval，防止代码注入

## 架构设计

```
用户 → Streamlit 前端 → SSE 流式请求 → FastAPI 后端
                                              ↓
                                        ReAct Agent
                                    ───────┼───────
                                    ↓       ↓       ↓
                              LLM推理  工具调用  会话记忆
                                    ↓
                              MCP工具桥接层
                                    ↓
                              MCP Server/Client
                                    ↓
                              具体工具实现
```

## License

MIT
