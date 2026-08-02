"""
Phase 1 — LangGraph state schema for Aegis's single-agent ReAct loop.

Kept flat and JSON-serializable (no custom classes inside the TypedDict
values) because it has to survive being written to/read from the
LangGraph checkpointer between turns.
"""

from typing import Any, Literal, Optional, TypedDict


class ReActStepDict(TypedDict):
    """One Thought/Action/Observation triple, stored as a plain dict so it
    round-trips cleanly through the checkpointer."""

    thought: str
    action: str
    action_input: dict[str, Any]
    observation: Optional[str]  # None until the tool has actually run


AgentStatus = Literal[
    "running",
    "done",
    "max_iterations_reached",
    "awaiting_confirmation",
]


class ToolInfoDict(TypedDict):
    """Plain-dict mirror of an mcp.types.Tool, kept flat/JSON-serializable
    for the same checkpointer-round-tripping reason as ReActStepDict."""

    name: str
    description: str
    input_schema: dict[str, Any]


class AgentState(TypedDict):
    # The user's natural-language task, set once at the start of a run.
    task: str

    # Which task-type bucket this run belongs to (see agent/tool_policy.py)
    # — drives the task-scoped MCP tool allow-list. Set once at the start
    # of a run, same as `task`.
    task_type: str

    # Tools discovered from the MCP server for THIS run, already filtered
    # down to task_type's allow-list (see agent/tool_policy.py). Populated
    # once at the start of a run by the runner (scripts/run_agent.py),
    # since tool discovery is an async MCP call and graph nodes here are
    # sync. Re-discovering per-run (rather than caching forever) means a
    # tool schema change on the MCP server is picked up on the next run.
    available_tools: list[ToolInfoDict]

    # Ordered history of every ReAct step taken so far this run.
    scratchpad: list[ReActStepDict]

    # How many agent "thinking" steps have happened. Incremented once per
    # pass through the agent node (not per tool call).
    iteration: int

    # Hard ceiling on `iteration`. Phase 1 default is 8. Configurable per
    # run so tests can force the degrade-gracefully path with a low value.
    max_iterations: int

    # Set only when the agent emits a `final_answer` action, OR when the
    # iteration ceiling is hit (in which case this holds the graceful
    # degrade message instead of a real answer).
    final_answer: Optional[str]

    # Human-readable run status, mainly for the CLI runner + future
    # dashboard (Phase 5) to display.
    status: AgentStatus

    # --- Phase 4 (Memory) additions -----------------------------------
    # Whose long-term memory (Pinecone namespace) this run reads/writes.
    # Set once at the start of a run, same as `task`/`task_type`. Default
    # provided in new_initial_state() so every pre-Phase-4 call site
    # (existing tests, scripts) keeps working unmodified.
    user_id: str

    # Unique ID for this run, stamped onto every memory record this run
    # writes (episodic entries, preference/entity updates) so a human — or
    # a future Phase 5 dashboard — can trace a stored memory back to the
    # run that produced it. Auto-generated in new_initial_state() if not
    # supplied.
    run_id: str

    # Formatted natural-language block of recalled memories, built ONCE by
    # the "memory_retrieval" node before the ReAct loop starts, then held
    # constant for the rest of the run (agent/llm.py folds it into the
    # system prompt on every loop iteration, but it is never re-queried).
    # Empty string means "no memory store configured, or nothing relevant
    # was found" — both are valid and silent no-ops.
    memory_context: str
