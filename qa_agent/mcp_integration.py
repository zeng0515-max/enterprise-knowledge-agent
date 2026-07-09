"""
MCP 集成模块 - 将 MCP 工具接入现有 Agent 系统

提供 LangChain 兼容的工具接口，使现有 Agent 可以通过 MCP 协议调用工具
"""
import asyncio
from typing import Any, List, Optional, Type
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, create_model

# 复用 agent 模块的全局线程池，避免重复创建
from .agent import _executor as _agent_executor


class MCPToolWrapper(BaseTool):
    """
    MCP 工具包装器 - 将 MCP Server 的 Tool 转换为 LangChain BaseTool

    这样现有的 ReAct Agent 就可以通过 MCP 协议调用工具，
    实现"Agent 发现工具 -> 调用 MCP Server -> 执行 -> 返回结果"的完整链路
    """

    name: str = ""
    description: str = ""
    args_schema: Optional[Type[BaseModel]] = None
    mcp_client: Any = None  # MCPToolAdapter 实例
    mcp_tool_name: str = ""

    def _run(self, **kwargs) -> str:
        """同步调用 MCP 工具（兼容已有事件循环的线程）"""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # 没有运行中的事件循环，直接创建新的
            return asyncio.run(self.mcp_client.call_tool(self.mcp_tool_name, kwargs))

        # 已有运行中的事件循环，复用 agent 的全局线程池避免死锁
        future = _agent_executor.submit(
            asyncio.run,
            self.mcp_client.call_tool(self.mcp_tool_name, kwargs)
        )
        return future.result(timeout=60)

    async def _arun(self, **kwargs) -> str:
        """异步调用 MCP 工具"""
        return await self.mcp_client.call_tool(self.mcp_tool_name, kwargs)


async def load_mcp_tools(server_url: Optional[str] = None) -> List[BaseTool]:
    """
    从 MCP Server 加载所有工具，转换为 LangChain 兼容格式

    Args:
        server_url: MCP Server 地址，None 表示内存直连模式

    Returns:
        LangChain BaseTool 列表
    """
    from mcp_client import MCPToolAdapter

    # 创建并连接 MCP 客户端
    client = MCPToolAdapter(server_url)
    await client.connect()

    # 获取工具信息
    tools_info = client.get_tools_info()

    # 转换为 LangChain 工具
    langchain_tools = []
    for info in tools_info:
        # 动态创建 Pydantic Schema
        schema_dict = info.get("input_schema", {})
        properties = schema_dict.get("properties", {})
        required = schema_dict.get("required", [])

        # 构建字段定义
        fields = {}
        for prop_name, prop_info in properties.items():
            prop_type = prop_info.get("type", "string")
            prop_desc = prop_info.get("description", "")
            is_required = prop_name in required

            # 映射 JSON Schema 类型到 Python 类型
            type_map = {
                "string": str,
                "integer": int,
                "number": float,
                "boolean": bool,
            }
            python_type = type_map.get(prop_type, str)

            if is_required:
                fields[prop_name] = (python_type, Field(description=prop_desc))
            else:
                fields[prop_name] = (Optional[python_type], Field(default=None, description=prop_desc))

        # 动态创建 Schema 类（Pydantic v2 兼容）
        schema_name = f"{info['name']}_schema"
        schema_cls = create_model(schema_name, **fields)

        # 创建 LangChain 工具
        tool = MCPToolWrapper(
            name=info["name"],
            description=info["description"],
            args_schema=schema_cls,
            mcp_client=client,
            mcp_tool_name=info["name"],
        )
        langchain_tools.append(tool)

    return langchain_tools


async def cleanup_mcp_tools(tools: List[BaseTool]):
    """
    清理 MCP 工具资源，关闭客户端连接

    Args:
        tools: 由 load_mcp_tools 返回的工具列表
    """
    if not tools:
        return

    # 从第一个工具获取客户端实例（所有工具共享同一个客户端）
    client = getattr(tools[0], 'mcp_client', None)
    if client and hasattr(client, 'close'):
        try:
            await client.close()
        except Exception:
            pass


def get_mcp_tools_sync(server_url: Optional[str] = None) -> List[BaseTool]:
    """
    同步版本：从 MCP Server 加载工具（兼容已有事件循环）

    用于在同步上下文中快速获取工具列表
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # 没有运行中的事件循环，直接创建新的
        return asyncio.run(load_mcp_tools(server_url))

    # 已有运行中的事件循环，复用 agent 的全局线程池避免死锁
    future = _agent_executor.submit(asyncio.run, load_mcp_tools(server_url))
    return future.result(timeout=60)
