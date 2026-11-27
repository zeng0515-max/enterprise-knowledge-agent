"""
MCP Client - 接入现有 Agent 系统的 MCP 客户端

实现完整的 MCP 链路:
    Agent 发现工具 -> 调用 MCP Server -> 执行 -> 返回结果

支持三种连接方式:
    1. SSE: 连接远程 MCP Server (http://host:port/sse)
    2. stdio: 以子进程方式拉起本地 MCP Server（mcp_server.py）
    3. 内存直连: 直接连接本地 MCP Server 对象（无需网络，适合集成测试）
"""
import asyncio
import sys
import os
from typing import Any, Optional, Sequence

# 将项目路径加入 sys.path
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)


class MCPToolAdapter:
    """
    MCP 工具适配器 - 将 MCP Server 的 Tool 转换为 LangChain 兼容的工具格式

    实现完整的 MCP 链路:
        1. 连接 MCP Server (SSE / stdio / 内存直连)
        2. 发现所有可用工具 (tools/list)
        3. 调用工具并返回结果 (tools/call)
    """

    def __init__(
        self,
        server_url: Optional[str] = None,
        stdio_command: Optional[str] = None,
        stdio_args: Optional[Sequence[str]] = None,
        stdio_cwd: Optional[str] = None,
    ):
        """
        初始化 MCP 客户端

        Args:
            server_url: MCP Server 地址 (SSE 模式)，例如 "http://localhost:8001/sse"
            stdio_command: stdio 模式下要拉起的命令，例如 sys.executable
            stdio_args: stdio 模式的命令参数，例如 ["mcp_server.py"]
            stdio_cwd: stdio 子进程工作目录
            三者都不传时使用内存直连模式
        """
        self.server_url = server_url
        self.stdio_command = stdio_command
        self.stdio_args = list(stdio_args or [])
        self.stdio_cwd = stdio_cwd
        self._tools = []
        self._tool_map = {}

    async def connect(self):
        """连接到 MCP Server 并发现所有可用工具"""
        if self.stdio_command:
            await self._connect_stdio()
            return

        from mcp import ClientSession
        from mcp.client.sse import sse_client

        if self.server_url:
            # SSE 模式：连接远程 MCP Server，建立长连接
            self._sse_ctx = sse_client(self.server_url)
            self._sse_read, self._sse_write = await self._sse_ctx.__aenter__()
            try:
                self._sse_session = ClientSession(self._sse_read, self._sse_write)
                await self._sse_session.__aenter__()
                await self._sse_session.initialize()
                self._tools = await self._list_tools(self._sse_session)
                self._tool_map = {t.name: t for t in self._tools}
                print(f"[MCP Client] 已连接: {self.server_url}")
                print(f"[MCP Client] 发现 {len(self._tools)} 个工具: {[t.name for t in self._tools]}")
            except Exception:
                # 连接失败时清理已打开的资源
                await self.close()
                raise
        else:
            # 内存直连模式：直接导入并连接本地 MCP Server
            from mcp_server import server as local_server
            from mcp.shared.memory import create_connected_server_and_client_session

            self._memory_ctx = create_connected_server_and_client_session(local_server)
            try:
                self._memory_session = await self._memory_ctx.__aenter__()
                self._tools = await self._list_tools(self._memory_session)
                self._tool_map = {t.name: t for t in self._tools}
                print(f"[MCP Client] 内存直连模式")
                print(f"[MCP Client] 发现 {len(self._tools)} 个工具: {[t.name for t in self._tools]}")
            except Exception:
                await self.close()
                raise

    async def _connect_stdio(self):
        """stdio 模式：拉起本地 MCP Server 子进程并通过标准输入输出通信。"""
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        params = StdioServerParameters(
            command=self.stdio_command,
            args=self.stdio_args,
            cwd=self.stdio_cwd,
        )
        self._stdio_ctx = stdio_client(params)
        try:
            self._stdio_read, self._stdio_write = await self._stdio_ctx.__aenter__()
            self._stdio_session = ClientSession(self._stdio_read, self._stdio_write)
            await self._stdio_session.__aenter__()
            await self._stdio_session.initialize()
            self._tools = await self._list_tools(self._stdio_session)
            self._tool_map = {t.name: t for t in self._tools}
            print(f"[MCP Client] stdio 模式: {self.stdio_command} {' '.join(self.stdio_args)}")
            print(f"[MCP Client] 发现 {len(self._tools)} 个工具: {[t.name for t in self._tools]}")
        except Exception:
            await self.close()
            raise

    async def close(self):
        """关闭连接，释放资源"""
        for attr_name in ("_sse_session", "_stdio_session", "_memory_session"):
            session = getattr(self, attr_name, None)
            if session:
                try:
                    await session.__aexit__(None, None, None)
                except Exception:
                    pass
        for attr_name in ("_sse_ctx", "_stdio_ctx", "_memory_ctx"):
            ctx = getattr(self, attr_name, None)
            if ctx:
                try:
                    await ctx.__aexit__(None, None, None)
                except Exception:
                    pass

    async def _list_tools(self, session):
        """列出 MCP Server 上所有可用工具"""
        result = await session.list_tools()
        return result.tools

    async def call_tool(self, tool_name: str, arguments: dict) -> str:
        """
        调用 MCP 工具

        Args:
            tool_name: 工具名称
            arguments: 工具参数

        Returns:
            工具执行结果
        """
        if tool_name not in self._tool_map:
            return "错误：未知工具"

        # 复用 connect() 中建立的 session
        if self.stdio_command:
            # stdio 模式
            session = getattr(self, "_stdio_session", None)
            if not session:
                return "错误：stdio 连接未建立，请先调用 connect()"
            result = await session.call_tool(tool_name, arguments)
        elif self.server_url:
            # SSE 模式：使用 connect() 中建立的长连接
            if not hasattr(self, '_sse_session') or not self._sse_session:
                return "错误：SSE 连接未建立，请先调用 connect()"
            result = await self._sse_session.call_tool(tool_name, arguments)
        else:
            # 内存直连模式：使用 connect() 中建立的 session
            if not hasattr(self, '_memory_session') or not self._memory_session:
                return "错误：内存直连 session 未建立，请先调用 connect()"
            result = await self._memory_session.call_tool(tool_name, arguments)

        return self._format_result(result)

    def _format_result(self, result) -> str:
        """格式化 MCP 工具调用结果"""
        if hasattr(result, 'content'):
            texts = []
            for item in result.content:
                if hasattr(item, 'text'):
                    texts.append(item.text)
                else:
                    texts.append(str(item))
            return "\n".join(texts)
        return str(result)

    def get_tools_info(self) -> list:
        """获取所有工具的元信息（用于展示）"""
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.inputSchema,
            }
            for t in self._tools
        ]


