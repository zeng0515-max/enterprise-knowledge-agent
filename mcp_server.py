"""
MCP Server - 基于 MCP 协议的标准工具服务
将现有 4 个 Agent 工具封装为 MCP 标准 Tool，支持 SSE / stdio 传输

任何支持 MCP 的客户端（Claude Desktop、Coze、自定义 Agent）均可直接调用

启动方式:
    python mcp_server.py --transport sse        # SSE 模式 (默认)
    python mcp_server.py --transport stdio      # 标准输入输出模式
"""
import os
import sys
import argparse

# ============================================================
# 将项目路径加入 sys.path，以便导入 qa_agent 模块
# ============================================================
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

# 先加载 .env 为 qa_agent 提供 API Key
from dotenv import load_dotenv
load_dotenv(override=True)

from mcp.server.fastmcp import FastMCP

from qa_agent.tools import CalculatorTool, FileReadTool, TimeQueryTool
from qa_agent.vectorstore import search_documents


# ============================================================
# 工具注册函数
# ============================================================
def _register_tools(server: FastMCP):
    """将所有工具注册到指定的 FastMCP 实例"""

    _calculator_instance = CalculatorTool()
    _file_reader_instance = FileReadTool()
    _time_query_instance = TimeQueryTool()

    @server.tool()
    def document_search(query: str, k: int = 4) -> str:
        """从企业知识库中检索与问题相关的文档片段。

        Args:
            query: 检索关键词或问题描述
            k: 返回最相关的文档数量，默认 4，最大 20

        Returns:
            匹配的文档片段列表，每个片段包含内容和来源文件名
        """
        # 限制 k 的范围，防止性能问题
        k = max(1, min(k, 20))
        try:
            docs = search_documents(query, k)
        except Exception:
            return "知识库未初始化，请先上传PDF文档"
        if not docs:
            return "未在知识库中找到相关文档。"

        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source_file", "未知")
            results.append(f"[{i}] 来源: {source}\n{doc.page_content}")

        return "\n\n".join(results)

    @server.tool()
    def calculator(expression: str) -> str:
        """安全计算数学表达式，支持加减乘除、幂运算、括号等。

        使用 AST 解析，不执行任意 Python 代码，防止代码注入。

        Args:
            expression: 数学表达式字符串，例如 "2 * (3 + 4) ** 2"

        Returns:
            计算结果字符串
        """
        return _calculator_instance.invoke({"expression": expression})

    @server.tool()
    def file_reader(file_path: str) -> str:
        """读取指定文本文件的内容，支持 txt、csv、json、md 等格式。

        包含路径穿越安全防护，只允许读取项目 data/files/ 目录下的文件。

        Args:
            file_path: 文件名，例如 "notes.txt"

        Returns:
            文件内容文本
        """
        return _file_reader_instance.invoke({"file_path": file_path})

    @server.tool()
    def get_current_time() -> str:
        """获取当前日期和时间。

        Returns:
            格式化后的当前时间字符串，包含日期、时间和星期
        """
        return _time_query_instance.invoke({})


# ============================================================
# 创建 MCP Server 实例（直接传递关键字参数）
# ============================================================
def _create_mcp(host: str = "0.0.0.0", port: int = 8001) -> FastMCP:
    """创建 FastMCP 实例，直接传递配置参数"""
    server = FastMCP(
        "KnowledgeBaseAgent",
        host=host,
        port=port,
        debug=False,
        log_level="INFO",
        mount_path="/",
        sse_path="/sse",
        message_path="/messages/",
        streamable_http_path="/mcp",
        json_response=False,
        stateless_http=False,
        warn_on_duplicate_resources=True,
        warn_on_duplicate_tools=True,
        warn_on_duplicate_prompts=True,
    )
    _register_tools(server)
    return server


mcp = _create_mcp()


# ============================================================
# 启动入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MCP Server - 知识库 Agent 工具服务")
    parser.add_argument(
        "--transport",
        choices=["sse", "stdio"],
        default="sse",
        help="传输协议: sse (HTTP SSE) 或 stdio (标准输入输出)",
    )
    parser.add_argument("--port", type=int, default=8001, help="SSE 模式下的监听端口")
    parser.add_argument("--host", default="0.0.0.0", help="SSE 模式下的监听地址")

    args = parser.parse_args()

    # 重新创建实例以应用命令行参数
    mcp = _create_mcp(host=args.host, port=args.port)

    print("=" * 50)
    print("  MCP Server 启动中...")
    print(f"  传输协议: {args.transport}")
    if args.transport == "sse":
        print(f"  地址: http://{args.host}:{args.port}/sse")
    print("=" * 50)

    mcp.run(transport=args.transport)
