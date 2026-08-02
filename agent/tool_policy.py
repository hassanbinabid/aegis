"""
Phase 2 — Task-scoped tool allow-list.

This is the ONE guardrail that belongs in Phase 2 rather than Phase 3:
scoping which MCP tools a given task is even allowed to reach for. It's an
MCP-boundary concern (which tools does the agent see/use for this task),
not a general safety-policy concern (content filtering, rate limits,
destructive-action confirmation policy, etc.) — those are Phase 3.

Two enforcement points, both required — neither is a substitute for the
other:
  1. PROMPT-TIME (soft): `agent/llm.py` calls `allowed_tools_for(task_type)`
     and only shows the LLM the tools on that list, so it shouldn't even
     try to pick something out of scope.
  2. EXECUTION-TIME (hard): `agent/graph.py`'s tool node calls
     `check_allowed(task_type, tool_name)` again, right before dispatching
     to MCP. This is defense-in-depth — an LLM can still hallucinate a
     tool name that was never shown to it, and the loop must not execute
     against a real MCP server on a hallucinated or out-of-scope name.

Phase 3 update: EXECUTION-TIME enforcement is now ALSO wired in as its own
explicit guardrail *node* in the graph (agent/graph.py's
"scope_guardrail" node, via guardrails/scope.py), which blocks BEFORE the
graph ever reaches the tools node — not just inside execute_tool(). The
execute_tool() check below is kept as a second, redundant layer
(defense-in-depth on top of defense-in-depth), since Phase 2 already
proved the structural checks here are cheap and model-independent.
"""

from __future__ import annotations


class ToolNotAllowedError(Exception):
    """Raised when a task tries to call a tool outside its allow-list."""

    def __init__(self, task_type: str, tool_name: str, allowed: tuple[str, ...]):
        self.task_type = task_type
        self.tool_name = tool_name
        self.allowed = allowed
        super().__init__(
            f"Task type '{task_type}' is not allowed to call tool "
            f"'{tool_name}'. Allowed tools for this task type: {list(allowed)}"
        )


# Task type -> tuple of MCP tool names it may call. `final_answer` is
# always implicitly allowed for every task type (it's the ReAct loop's
# pseudo-action, not an MCP tool) and is intentionally NOT listed here.
TASK_TOOL_ALLOWLIST: dict[str, tuple[str, ...]] = {
    "content_calendar_lookup": ("query-data-source",),
    "lesson_qa_summary": ("retrieve-page-markdown", "get-comments"),
    "newsletter_readiness_check": ("query-data-source", "retrieve-page-markdown"),
    # Phase 3: added to exercise the destructive-action guardrail
    # end-to-end against a real (fake-server) write-capable tool. See
    # AEGIS_HANDOFF.md "Phase 3" section for why this task type exists.
    "newsletter_publish": ("query-data-source", "retrieve-page-markdown", "publish-page"),
}

# Fallback list used only if a task_type isn't recognized at all. Kept
# deliberately narrow (read-only discovery) rather than "allow everything",
# so an unrecognized task_type fails safe/narrow rather than fails open.
DEFAULT_ALLOWLIST: tuple[str, ...] = ("query-data-source",)


def allowed_tools_for(task_type: str) -> tuple[str, ...]:
    return TASK_TOOL_ALLOWLIST.get(task_type, DEFAULT_ALLOWLIST)


def check_allowed(task_type: str, tool_name: str) -> None:
    """Raise ToolNotAllowedError if `tool_name` is out of scope for
    `task_type`. `final_answer` always passes — it never reaches MCP."""
    if tool_name == "final_answer":
        return
    allowed = allowed_tools_for(task_type)
    if tool_name not in allowed:
        raise ToolNotAllowedError(task_type, tool_name, allowed)
