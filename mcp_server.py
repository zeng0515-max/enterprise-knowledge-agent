"""MCP Server - 基于 MCP 协议的工具服务。

通过 stdio transport 提供工具发现 (tools/list) 与工具调用 (tools/call)；
内存直连（测试用）由 mcp.shared.memory 直接挂载本模块的 server 对象实现。
"""
import asyncio
import os
import sys
from typing import Any

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from qa_agent.tools import get_mcp_tools, call_tool


server = Server("qa-agent-mcp")


@server.list_tools()
async def list_tools() -> list[Tool]:
    """列出所有可用工具。"""
    return [
        Tool(
            name=tool.name,
            description=tool.description,
            inputSchema=tool.args_schema.model_json_schema() if tool.args_schema else {"type": "object"},
        )
        for tool in get_mcp_tools()
    ]


@server.call_tool()
async def call_tool_mcp(tool_name: str, arguments: dict[str, Any] | None = None) -> list[TextContent]:
    """调用工具并返回 MCP 兼容结果。"""
    result = await asyncio.to_thread(call_tool, tool_name, **(arguments or {}))
    return [TextContent(type="text", text=str(result))]


# 保留 mcp 别名，方便内存直连和旧调用方使用。
mcp = server


async def main() -> None:
    """以 stdio transport 启动 MCP Server。"""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
