"""The agents' side of MCP: one session to our server, its tools converted to LangChain tools."""
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager

from fastmcp import Client, FastMCP
from fastmcp.telemetry import inject_trace_context
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.tools import load_mcp_tools

from src.core.config import settings


@asynccontextmanager
async def open_tools(allowed: Collection[str], server: str | FastMCP | None = None) -> AsyncIterator[list[BaseTool]]:
    """The allowed tools, usable inside the `async with`. Least privilege: an agent names the tools it needs and never
    sees the others. server: a URL (default: the one in settings) or, in tests, the FastMCP object itself.

    One session for the whole run: without it, langchain-mcp-adapters opens a new one for every tool call."""
    async with Client(server or f"http://{settings.mcp_host}:{settings.mcp_port}/mcp") as client:
        async def traced(request, _handler):
            # The adapters' own handler cannot send `_meta`, where the server looks for the caller's trace
            return await client.session.call_tool(request.name, request.args, meta=inject_trace_context())

        tools = [t for t in await load_mcp_tools(client.session, tool_interceptors=[traced]) if t.name in allowed]
        if missing := set(allowed) - {t.name for t in tools}:
            raise RuntimeError(f"The MCP server does not offer: {', '.join(sorted(missing))}")
        yield tools
