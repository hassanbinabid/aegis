"""
Phase 2 — Real MCP client wrapper around the Notion MCP server.

Replaces Phase 1's stubbed `tools.py` dispatch with an actual MCP session:
connect over stdio, `tools/list` for discovery, `tools/call` to execute.

--------------------------------------------------------------------------
IMPORTANT — read before assuming this hits live Notion:
This sandbox has no network path to Notion and no NOTION_TOKEN configured,
so MCP_SERVER_COMMAND below points at `fake_notion_server/server.py`, a
small local stand-in server that speaks the real MCP protocol (see that
file's docstring for exactly what is/isn't real). To point this at the
*actual* official Notion MCP server once you have a token and network
access, see NOTION_MCP_INTEGRATION.md — it's a one-line change here, no
changes needed anywhere else in agent/.
--------------------------------------------------------------------------

Design notes:
- One MCPToolClient instance per graph run (or per process) — it owns the
  stdio subprocess + ClientSession. Callers use it as an async context
  manager so the subprocess is always cleaned up.
- `list_tools()` returns the raw `mcp.types.Tool` objects (name,
  description, inputSchema). Nothing here decides which tools an agent is
  ALLOWED to use for a given task — that's `agent/tool_policy.py`'s job,
  kept separate on purpose so the allow-list can be unit tested without a
  live MCP connection.
- `call_tool()` does NOT validate args/response against a schema itself —
  that's `agent/mcp_schemas.py`'s job (called from `graph.py`'s tool node),
  again kept separate so "talk to MCP" and "validate against Pydantic"
  aren't tangled in one function.
"""

from __future__ import annotations

import os
import sys
from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import Tool

# --- Server launch config -------------------------------------------------
# Real official server (once you have NOTION_TOKEN + network access):
#   command="npx", args=["-y", "@notionhq/notion-mcp-server"],
#   env={"NOTION_TOKEN": os.environ["NOTION_TOKEN"], **os.environ}
#
# Local fake (this sandbox, no live Notion access — see module docstring):
_FAKE_SERVER_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "fake_notion_server",
    "server.py",
)

USE_LIVE_NOTION = os.environ.get("AEGIS_USE_LIVE_NOTION_MCP", "false").lower() == "true"

if USE_LIVE_NOTION:
    MCP_SERVER_PARAMS = StdioServerParameters(
        command="npx",
        args=["-y", "@notionhq/notion-mcp-server"],
        env={**os.environ, "NOTION_TOKEN": os.environ.get("NOTION_TOKEN", "")},
    )
else:
    MCP_SERVER_PARAMS = StdioServerParameters(
        command=sys.executable,
        args=[_FAKE_SERVER_PATH],
    )


class MCPToolClient:
    """Async-context-manager wrapper around one MCP ClientSession.

    Usage:
        async with MCPToolClient() as client:
            tools = await client.list_tools()
            result = await client.call_tool("query-data-source", {...})
    """

    def __init__(self, server_params: StdioServerParameters = MCP_SERVER_PARAMS):
        self._server_params = server_params
        self._exit_stack: AsyncExitStack | None = None
        self.session: ClientSession | None = None
        self._tools_cache: list[Tool] | None = None

    async def __aenter__(self) -> "MCPToolClient":
        self._exit_stack = AsyncExitStack()
        read, write = await self._exit_stack.enter_async_context(
            stdio_client(self._server_params)
        )
        self.session = await self._exit_stack.enter_async_context(
            ClientSession(read, write)
        )
        await self.session.initialize()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
        self.session = None
        self._exit_stack = None

    async def list_tools(self, force_refresh: bool = False) -> list[Tool]:
        """tools/list — discover what the connected MCP server exposes,
        including each tool's JSON Schema for its arguments."""
        if self._tools_cache is not None and not force_refresh:
            return self._tools_cache
        assert self.session is not None, "MCPToolClient used outside `async with`"
        result = await self.session.list_tools()
        self._tools_cache = result.tools
        return self._tools_cache

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """tools/call — execute a tool and return its text content.

        Raises RuntimeError if the MCP server itself reports the call as
        an error (isError=True) — that's distinct from "the tool ran and
        returned data describing an error", which is fine and just flows
        through as an Observation.
        """
        assert self.session is not None, "MCPToolClient used outside `async with`"
        result = await self.session.call_tool(name, arguments)
        text_parts = [
            block.text for block in result.content if getattr(block, "type", None) == "text"
        ]
        combined = "\n".join(text_parts) if text_parts else ""
        if result.isError:
            raise RuntimeError(f"MCP tool '{name}' reported an error: {combined}")
        return combined
