"""
Phase 2 — Real MCP tool dispatch, replacing Phase 1's stubbed functions.

Phase 1's `get_weather`/`get_time`/`delete_important_file` fake tools and
the `_TOOL_REGISTRY` dict are gone — there is no local tool implementation
anymore. Every action other than `final_answer` now means "call this named
tool on the connected MCP server", via `agent/mcp_client.py`.

`execute_tool()` here is the single choke point for everything Phase 2's
spec calls for on a tool call, in this order:
  1. Allow-list check (agent/tool_policy.py) — execution-time enforcement,
     defense-in-depth against a hallucinated/out-of-scope action even
     though the LLM was only shown allowed tools in its prompt.
  2. Call-argument validation (agent/mcp_schemas.py) against the tool's
     OWN input schema, as discovered from MCP `tools/list`.
  3. The actual MCP `tools/call`.
  4. Response validation (agent/mcp_schemas.py) against a hand-written
     Pydantic model for that tool.

Any failure at any of these steps becomes an Observation string describing
what went wrong (never a raw exception bubbling out of the graph) — same
"fail loud INTO the trace, not as a crash" philosophy as Phase 1's
`execute_tool`.

Phase 3 update: destructive-action detection and the interrupt()/HITL
pause now live in their own graph node — see agent/graph.py's
"destructive_guardrail" node and guardrails/destructive.py's
`is_destructive_action()` classifier. By the time `execute_tool()` is
called, any destructive action has already either been confirmed by a
human or never reached here at all. The old `DESTRUCTIVE_ACTIONS` tuple
that used to live in this module is gone — it was checked from inside
`graph.py`'s tool node, not from here, so nothing in this file actually
depended on it.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from agent.mcp_client import MCPToolClient
from agent.mcp_schemas import validate_call_arguments, validate_tool_response
from agent.state import ToolInfoDict
from agent.tool_policy import ToolNotAllowedError, check_allowed

def _find_tool_info(action: str, available_tools: list[ToolInfoDict]) -> ToolInfoDict:
    for tool in available_tools:
        if tool["name"] == action:
            return tool
    # Should not happen: build_react_decision_model() already constrains
    # `action` to names in available_tools. Fail loudly if this invariant
    # is ever broken rather than silently calling MCP with a guessed schema.
    raise KeyError(
        f"Action '{action}' was not found in this run's available_tools "
        f"({[t['name'] for t in available_tools]}) — this should be "
        f"impossible given schema validation in llm.py."
    )


async def execute_tool(
    mcp_client: MCPToolClient,
    task_type: str,
    action: str,
    action_input: dict[str, Any],
    available_tools: list[ToolInfoDict],
) -> str:
    """Validate, allow-list-check, call, and validate-response for one MCP
    tool invocation. Returns the Observation string to store in the
    scratchpad — always a string, never raises (failures are turned into
    descriptive Observation text so the agent can see and react to them)."""

    # 1. Allow-list check — execution-time, defense-in-depth.
    try:
        check_allowed(task_type, action)
    except ToolNotAllowedError as e:
        return f"BLOCKED by tool allow-list: {e}"

    tool_info = _find_tool_info(action, available_tools)

    # 2. Call-argument validation against the tool's own discovered schema.
    try:
        validated_args = validate_call_arguments(
            action, tool_info["input_schema"], action_input
        )
    except ValidationError as e:
        return (
            f"ERROR: action_input for '{action}' failed schema validation "
            f"before the call was made (no MCP call was sent): {e}"
        )

    # 3. The actual MCP call.
    try:
        raw_response = await mcp_client.call_tool(action, validated_args)
    except Exception as e:  # noqa: BLE001 — surfaced as an Observation, not a crash
        return f"ERROR: MCP call to '{action}' failed: {e}"

    # 4. Response validation against a hand-written per-tool schema.
    try:
        validated_response = validate_tool_response(action, raw_response)
    except ValueError as e:
        return (
            f"ERROR: response from '{action}' failed schema validation "
            f"after the call: {e}. Raw response was: {raw_response}"
        )

    return json.dumps(validated_response.model_dump(exclude_none=True))
