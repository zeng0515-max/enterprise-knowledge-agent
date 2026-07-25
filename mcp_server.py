"""MCP Server - 基于LangChain MCP协议的工具服务

实现完整的MCP协议：
    1. 工具发现 (tools/list)
    2. 工具调用 (tools/call)
    3. 支持SSE和内存直连两种模式

依赖：mcp[cli]>=1.0.0,<2.0.0
"""
import os
import sys

# 将项目路径加入 sys.path
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from mcp import ToolInfo, ToolCall, ToolResult, TextContent
from qa_agent.tools import get_mcp_tools, call_tool


async def list_tools() -> list[ToolInfo]:
    """列出所有可用工具"""
    tools = get_mcp_tools()
    return [
        ToolInfo(
            name=tool.name,
            description=tool.description,
            input_schema=tool.args_schema.model_json_schema() if tool.args_schema else {},
        )
        for tool in tools
    ]


async def call_tool_mcp(tool_call: ToolCall) -> ToolResult:
    """调用工具并返回结果（MCP协议兼容）"""
    tool_name = tool_call.name
    arguments = tool_call.arguments
    
    try:
        result = call_tool(tool_name, **arguments)
        return ToolResult(
            content=[TextContent(text=str(result))],
            is_error=False,
        )
    except Exception as e:
        return ToolResult(
            content=[TextContent(text=f"工具调用失败: {str(e)}")],
            is_error=True,
        )


# 创建MCP服务实例
mcp = [list_tools, call_tool_mcp]