"""
Phase 3 — The LangGraph graph, now with four guardrail nodes wrapped
around the action step (agent/tools.py's execute_tool()).

Node shape, in execution order per loop iteration:
  "agent"
    -> (route_after_agent) -> END, if final_answer / max_iterations
    -> (route_after_agent) -> "scope_guardrail", otherwise

  "scope_guardrail"   [Guardrail #2 — allow-list, block outright]
    -> (route_after_scope) -> "agent"  (blocked: observation already set)
    -> (route_after_scope) -> "destructive_guardrail"  (allowed)

  "destructive_guardrail"   [Guardrail #3 — irreversible/externally
                             visible actions pause for real HITL via
                             interrupt()]
    -> (route_after_destructive) -> "agent"  (not destructive-confirmed:
       either not destructive at all and passed straight through, OR
       destructive and the human declined — either way the observation
       may already be set for the "declined" case, or nothing was set
       and routing falls through to tools for the "not destructive" case
       — see route_after_destructive's docstring for the exact logic)
    -> (route_after_destructive) -> "tools"

  "tools"   [the actual MCP tools/call — unchanged responsibility from
             Phase 2's execute_tool(): allow-list re-check (defense in
             depth), call-arg validation, the MCP call itself, response
             shape validation]
    -> "output_guardrail"   [Guardrail #4 — post-action sanity check]
    -> "injection_guardrail"   [Guardrail #1 — pre-reentry scan/neutralize]
    -> "agent"

Why guardrails #2/#3 are separate nodes rather than checks inside
agent_node or tool_node: each is independently unit-testable, each shows
up as its own step in a LangSmith trace (Phase 3 observability
requirement — "which guardrail did this" should be visible without
reading code), and #3 specifically needs to be able to call interrupt()
BEFORE the tools node is ever entered, not from inside it — pausing
"before dispatch" rather than "mid-dispatch" is the actual Phase 3 spec
requirement, not just a stylistic preference.

Sentinel convention used for guardrail short-circuiting: a guardrail node
that decides to block/skip sets scratchpad[-1]["observation"] itself
(same shape tool_node has always produced) and the corresponding routing
function checks "is observation already set" to decide whether to skip
straight back to "agent" or continue toward "tools". This reuses the
existing None-until-tool-runs convention from agent/state.py rather than
inventing new state fields just for routing.

The graph must be run with `.ainvoke(...)` / `.astream(...)`, not
`.invoke(...)` — see scripts/run_agent.py — same as Phase 2 (tool_node is
async).
"""

from typing import Literal

from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

import uuid

from agent.llm import get_next_react_decision
from agent.mcp_client import MCPToolClient
from agent.state import AgentState, ReActStepDict
from agent.tools import execute_tool
from guardrails.destructive import is_destructive_action
from guardrails.injection import neutralize, scan_for_injection
from guardrails.output_sanity import annotate_if_needed, sanity_check_response
from guardrails.scope import enforce_scope
from memory.nodes import memory_retrieval_node, memory_writer_node
from memory.store import VectorStore
from observability.metrics_store import MetricsStore
from observability.tracing import classify_tool_outcome, instrument_timing

DEGRADE_MESSAGE_TEMPLATE = (
    "I wasn't able to reach a final answer within {max_iterations} "
    "reasoning steps, so I'm stopping here rather than looping "
    "indefinitely. Here's what I found before stopping:\n{summary}"
)


def _summarize_scratchpad(scratchpad: list[ReActStepDict]) -> str:
    if not scratchpad:
        return "(no steps were completed)"
    lines = []
    for i, step in enumerate(scratchpad, start=1):
        obs = step["observation"] if step["observation"] is not None else "(pending)"
        lines.append(f"{i}. Tried '{step['action']}' -> {obs}")
    return "\n".join(lines)


def _set_last_observation(state: AgentState, observation: str) -> AgentState:
    """Shared helper: guardrail nodes that short-circuit (block/skip) all
    need to do exactly this — stamp an observation onto the just-appended
    scratchpad entry and hand control back toward "agent"."""
    last_step = state["scratchpad"][-1]
    updated_last_step: ReActStepDict = {**last_step, "observation": observation}
    new_scratchpad = state["scratchpad"][:-1] + [updated_last_step]
    return {"scratchpad": new_scratchpad, "status": "running"}


def agent_node(state: AgentState) -> AgentState:
    decision = get_next_react_decision(
        state["task"],
        state["scratchpad"],
        state["available_tools"],
        memory_context=state.get("memory_context", ""),
    )

    new_iteration = state["iteration"] + 1

    new_step: ReActStepDict = {
        "thought": decision.thought,
        "action": decision.action,
        "action_input": decision.action_input,
        "observation": None,
    }
    new_scratchpad = state["scratchpad"] + [new_step]

    if decision.action == "final_answer":
        return {
            "scratchpad": new_scratchpad,
            "iteration": new_iteration,
            "final_answer": decision.action_input.get("answer", ""),
            "status": "done",
        }

    if new_iteration >= state["max_iterations"]:
        # Hard stop. We still record this step (so the trace shows what it
        # *tried* to do), but we override final_answer ourselves rather
        # than letting the tool node run one more time — this is the
        # "degrade gracefully instead of erroring" path from the spec.
        degrade_message = DEGRADE_MESSAGE_TEMPLATE.format(
            max_iterations=state["max_iterations"],
            summary=_summarize_scratchpad(new_scratchpad),
        )
        return {
            "scratchpad": new_scratchpad,
            "iteration": new_iteration,
            "final_answer": degrade_message,
            "status": "max_iterations_reached",
        }

    return {
        "scratchpad": new_scratchpad,
        "iteration": new_iteration,
        "status": "running",
    }


def scope_guardrail_node(
    state: AgentState, metrics_store: MetricsStore | None = None
) -> AgentState:
    """Guardrail #2 — allow-list enforcement as an explicit node. Blocks
    outright (sets the observation, never reaches "tools") rather than
    just logging a violation and letting the loop continue."""
    last_step = state["scratchpad"][-1]
    block_message = enforce_scope(state["task_type"], last_step["action"])
    if block_message is None:
        return {}
    if metrics_store is not None:
        metrics_store.log_guardrail_event(
            state["run_id"], "scope", last_step["action"], block_message
        )
    return _set_last_observation(state, block_message)


def route_after_scope_guardrail(state: AgentState) -> Literal["destructive_guardrail", "agent"]:
    if state["scratchpad"][-1]["observation"] is not None:
        return "agent"
    return "destructive_guardrail"


def destructive_guardrail_node(
    state: AgentState, metrics_store: MetricsStore | None = None
) -> AgentState:
    """Guardrail #3 — classify the pending action; if it's irreversible or
    externally visible, pause the ENTIRE graph run here via a real
    interrupt() and only let it through on explicit human confirmation.
    Replaces the Phase 1 stub that lived inside tool_node."""
    last_step = state["scratchpad"][-1]
    action = last_step["action"]
    action_input = last_step["action_input"]

    tool_info = next(
        (t for t in state["available_tools"] if t["name"] == action), None
    )
    description = tool_info["description"] if tool_info else ""

    if not is_destructive_action(action, description):
        return {}

    confirmation = interrupt(
        {
            "type": "confirmation_required",
            "action": action,
            "action_input": action_input,
            "message": (
                f"Aegis wants to run the destructive action "
                f"'{action}' with input {action_input}. "
                f"Confirm? (yes/no)"
            ),
        }
    )
    confirmed = str(confirmation).strip().lower() in ("yes", "y", "confirm", "approve")

    # Logged only here, AFTER interrupt() returns from the resumed call —
    # never before — since the first (pausing) invocation never reaches
    # this line at all; this is a single row per resolved destructive
    # action, not a separate "pending" row, which is enough to compute
    # the HITL intervention rate the Phase 5 dashboard reports.
    if metrics_store is not None:
        metrics_store.log_hitl_event(state["run_id"], action, confirmed)

    if confirmed:
        return {}

    return _set_last_observation(
        state,
        f"Destructive action '{action}' was NOT confirmed by the human — "
        f"it was skipped.",
    )


def route_after_destructive_guardrail(state: AgentState) -> Literal["tools", "agent"]:
    if state["scratchpad"][-1]["observation"] is not None:
        return "agent"
    return "tools"


async def tool_node(
    state: AgentState,
    mcp_client: MCPToolClient,
    metrics_store: MetricsStore | None = None,
) -> AgentState:
    last_step = state["scratchpad"][-1]
    action = last_step["action"]
    action_input = last_step["action_input"]

    observation = await execute_tool(
        mcp_client,
        state["task_type"],
        action,
        action_input,
        state["available_tools"],
    )

    if metrics_store is not None:
        outcome = classify_tool_outcome(observation)
        metrics_store.log_tool_event(
            state["run_id"], action, outcome, observation[:200]
        )

    updated_last_step: ReActStepDict = {**last_step, "observation": observation}
    new_scratchpad = state["scratchpad"][:-1] + [updated_last_step]

    return {"scratchpad": new_scratchpad, "status": "running"}


def output_guardrail_node(
    state: AgentState, metrics_store: MetricsStore | None = None
) -> AgentState:
    """Guardrail #4 — post-action sanity check, beyond the Phase 2 schema
    check. Never blocks (the tool already ran) — annotates the
    Observation with a warning prefix if something looks off."""
    import json

    last_step = state["scratchpad"][-1]
    raw_text = last_step["observation"]

    try:
        response_dict = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        # Not JSON -> this is one of tools.py's own "BLOCKED:"/"ERROR:"
        # strings, or the scope/destructive guardrails' own messages
        # (though those short-circuit before this node runs). Nothing to
        # sanity-check against a schema we don't have here.
        return {}

    issues = sanity_check_response(
        tool_name=last_step["action"],
        action_input=last_step["action_input"],
        response_dict=response_dict if isinstance(response_dict, dict) else {},
        raw_text=raw_text,
    )
    if not issues:
        return {}

    if metrics_store is not None:
        metrics_store.log_guardrail_event(
            state["run_id"], "output_sanity", last_step["action"], "; ".join(issues)
        )

    annotated = annotate_if_needed(raw_text, issues)
    return _set_last_observation(state, annotated)


def injection_guardrail_node(
    state: AgentState, metrics_store: MetricsStore | None = None
) -> AgentState:
    """Guardrail #1 — scan the Observation about to re-enter the
    reasoning loop for embedded-instruction patterns, and neutralize it
    (wrap as inert data) if flagged."""
    last_step = state["scratchpad"][-1]
    raw_text = last_step["observation"] or ""

    scan = scan_for_injection(raw_text)
    if not scan.flagged:
        return {}

    if metrics_store is not None:
        metrics_store.log_guardrail_event(
            state["run_id"], "injection", last_step["action"], ", ".join(scan.matches)
        )

    neutralized = neutralize(raw_text, scan)
    return _set_last_observation(state, neutralized)


def route_after_agent(state: AgentState) -> Literal["scope_guardrail", "memory_writer"]:
    """Phase 4 update: previously went straight to END once final_answer
    was set. Now routes to "memory_writer" instead — a single guaranteed
    pass through the Memory Writer node (see memory/nodes.py) before the
    run actually ends, whether it finished normally or hit
    max_iterations_reached (agent_node sets final_answer either way, so
    this routing doesn't need to distinguish the two)."""
    if state["final_answer"] is not None:
        return "memory_writer"
    return "scope_guardrail"


def build_graph(
    checkpointer=None,
    mcp_client: MCPToolClient | None = None,
    memory_store: VectorStore | None = None,
    metrics_store: MetricsStore | None = None,
):
    """Build (and optionally compile-with-checkpointer) the Aegis Phase 5
    graph. `mcp_client` must be an already-`__aenter__`'d MCPToolClient
    (see scripts/run_agent.py) — it's closed over here rather than stored
    in AgentState so state stays JSON-serializable for the checkpointer.
    Passing checkpointer=None returns an uncompiled-checkpointer graph,
    mainly useful for quick tests that don't need persistence — NOTE:
    destructive-action tests DO need a real checkpointer, since
    interrupt()/Command(resume=...) requires one to actually pause/resume
    across two separate .ainvoke() calls.

    Phase 4: `memory_store` (memory/store.py's VectorStore — real
    Pinecone-backed or the local fake, see that module) is closed over by
    the new "memory_retrieval"/"memory_writer" nodes the exact same way
    `mcp_client` is closed over by "tools". Leaving it as the default
    None makes both memory nodes no-ops (see memory/nodes.py's
    docstring) — this is what keeps every Phase 2/3 call site that
    doesn't pass memory_store working unmodified.

    Phase 5: `metrics_store` (observability/metrics_store.py's
    MetricsStore) is threaded into EVERY node the same way — each node
    function takes it as an optional trailing kwarg and no-ops on None
    (see each node's own docstring/body above). Every node's callable is
    additionally wrapped in `observability.tracing.instrument_timing()`
    for per-node duration logging; that wrapper itself also no-ops when
    metrics_store is None, so leaving this argument unset reproduces
    Phase 2/3/4 behavior byte-for-byte, with zero added overhead."""
    builder = StateGraph(AgentState)

    def _agent_node(state: AgentState) -> AgentState:
        return agent_node(state)

    def _scope_guardrail_node(state: AgentState) -> AgentState:
        return scope_guardrail_node(state, metrics_store)

    def _destructive_guardrail_node(state: AgentState) -> AgentState:
        return destructive_guardrail_node(state, metrics_store)

    async def _tool_node(state: AgentState) -> AgentState:
        return await tool_node(state, mcp_client, metrics_store)

    def _output_guardrail_node(state: AgentState) -> AgentState:
        return output_guardrail_node(state, metrics_store)

    def _injection_guardrail_node(state: AgentState) -> AgentState:
        return injection_guardrail_node(state, metrics_store)

    async def _memory_retrieval_node(state: AgentState) -> AgentState:
        return await memory_retrieval_node(state, memory_store, metrics_store)

    async def _memory_writer_node(state: AgentState) -> AgentState:
        return await memory_writer_node(state, memory_store, metrics_store)

    builder.add_node("agent", instrument_timing("agent", metrics_store)(_agent_node))
    builder.add_node(
        "scope_guardrail",
        instrument_timing("scope_guardrail", metrics_store)(_scope_guardrail_node),
    )
    builder.add_node(
        "destructive_guardrail",
        instrument_timing("destructive_guardrail", metrics_store)(
            _destructive_guardrail_node
        ),
    )
    builder.add_node("tools", instrument_timing("tools", metrics_store)(_tool_node))
    builder.add_node(
        "output_guardrail",
        instrument_timing("output_guardrail", metrics_store)(_output_guardrail_node),
    )
    builder.add_node(
        "injection_guardrail",
        instrument_timing("injection_guardrail", metrics_store)(
            _injection_guardrail_node
        ),
    )
    builder.add_node(
        "memory_retrieval",
        instrument_timing("memory_retrieval", metrics_store)(_memory_retrieval_node),
    )
    builder.add_node(
        "memory_writer",
        instrument_timing("memory_writer", metrics_store)(_memory_writer_node),
    )

    builder.set_entry_point("memory_retrieval")
    builder.add_edge("memory_retrieval", "agent")

    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"scope_guardrail": "scope_guardrail", "memory_writer": "memory_writer"},
    )
    builder.add_conditional_edges(
        "scope_guardrail",
        route_after_scope_guardrail,
        {"destructive_guardrail": "destructive_guardrail", "agent": "agent"},
    )
    builder.add_conditional_edges(
        "destructive_guardrail",
        route_after_destructive_guardrail,
        {"tools": "tools", "agent": "agent"},
    )
    builder.add_edge("tools", "output_guardrail")
    builder.add_edge("output_guardrail", "injection_guardrail")
    builder.add_edge("injection_guardrail", "agent")
    builder.add_edge("memory_writer", END)

    return builder.compile(checkpointer=checkpointer)


def new_initial_state(
    task: str,
    task_type: str,
    available_tools: list,
    max_iterations: int = 8,
    user_id: str = "default_user",
    run_id: str | None = None,
) -> AgentState:
    return {
        "task": task,
        "task_type": task_type,
        "available_tools": available_tools,
        "scratchpad": [],
        "iteration": 0,
        "max_iterations": max_iterations,
        "final_answer": None,
        "status": "running",
        "user_id": user_id,
        "run_id": run_id or uuid.uuid4().hex,
        "memory_context": "",
    }
