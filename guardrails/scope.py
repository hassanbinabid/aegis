"""
Phase 3 — Guardrail #2: scope guardrail (allow-list as an explicit graph
node, not just a check buried inside tool dispatch).

Phase 2 already enforced agent/tool_policy.py's task-scoped allow-list
inside agent/tools.py's execute_tool() — but that's one function call
deep inside the tools node, easy to miss in a trace and easy to
accidentally bypass if tools.py ever grows another call path. Phase 3
promotes this to its OWN node in the graph (see agent/graph.py's
"scope_guardrail" node) that runs BEFORE the tools node and can outright
prevent the graph from ever reaching it — block, not just log.

The agent/tools.py check is kept as a second, redundant layer
(defense-in-depth on top of defense-in-depth) rather than removed, per
the Phase 2 handoff's explicit finding that these structural checks are
cheap and worth keeping regardless of model size.
"""

from __future__ import annotations

from agent.tool_policy import ToolNotAllowedError, check_allowed


def enforce_scope(task_type: str, action: str) -> str | None:
    """Returns a block-message string if `action` is out of scope for
    `task_type` under the Phase 2 allow-list, or None if it's allowed."""
    try:
        check_allowed(task_type, action)
        return None
    except ToolNotAllowedError as e:
        return f"BLOCKED by scope guardrail (allow-list): {e}"
