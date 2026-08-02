"""
Phase 4 — the two Memory graph nodes, kept in their own module (mirroring
guardrails/*.py's "pure, testable, imported into graph.py" pattern rather
than being inlined there).

Both nodes accept `store: VectorStore | None`. Passing None (the default
from build_graph()) makes both nodes true no-ops — memory_retrieval_node
sets memory_context="" (agent/llm.py already treats "" as "no memory
section in the prompt") and memory_writer_node does nothing at all. This
is what keeps every existing Phase 2/3 test (which calls
build_graph(checkpointer=..., mcp_client=...) with no memory_store
argument) passing byte-for-byte unmodified — see AEGIS_HANDOFF.md's
Phase 4 section for the full list of what was and wasn't touched.

Hardening pass: BOTH nodes also catch any exception the store itself
raises (e.g. memory/pinecone_store.py exhausting its retries against a
genuine Pinecone outage, or a non-retryable config error like a bad API
key) and degrade to the same behavior as `store is None`, rather than
letting it propagate and crash the whole graph run. Rationale: memory is
an enhancement to a run, not a precondition for one — a user should still
get their `final_answer` even if long-term memory is completely
unavailable that moment. This is a deliberate, wider net than
memory/writer.py's own narrower `except RuntimeError` (which only covers
the extraction LLM call) — anything from the store itself (embed/upsert/
query/update, live OR fake) is covered here too.
"""

from __future__ import annotations

import logging

from agent.state import AgentState
from memory.retrieval import build_memory_context
from memory.store import VectorStore
from memory.writer import persist_run_memories

logger = logging.getLogger("aegis.memory")


async def memory_retrieval_node(
    state: AgentState,
    store: VectorStore | None,
    metrics_store=None,
) -> AgentState:
    """Runs exactly once per run — this is the graph's entry point (see
    agent/graph.py's build_graph()), and no edge anywhere routes back to
    it, so "runs once, not per ReAct step" is a structural property of
    the graph shape, not something this function has to enforce itself.

    Phase 5: also where a run's row is opened in the metrics store (see
    observability/metrics_store.py) — this node sees the raw initial
    state (task/task_type/user_id/run_id) before anything else runs, and
    is the graph's entry point, so "log run start exactly once, right at
    the top" falls out of the same structural guarantee as the
    once-per-run memory read. `metrics_store=None` (the default) makes
    this a no-op, same as every other Phase 5 hook in this codebase."""
    if metrics_store is not None:
        metrics_store.start_run(
            state["run_id"], state["user_id"], state["task_type"], state["task"]
        )

    if store is None:
        if metrics_store is not None:
            metrics_store.log_memory_event(state["run_id"], "retrieval", False)
        return {"memory_context": ""}

    try:
        context, _records_used = await build_memory_context(
            store, state["user_id"], state["task"]
        )
        if metrics_store is not None:
            metrics_store.log_memory_event(
                state["run_id"], "retrieval", bool(context)
            )
        return {"memory_context": context}
    except Exception:
        logger.exception(
            "memory_retrieval_node: store failed (even after any internal "
            "retries) — proceeding with no recalled memory for this run "
            "rather than failing the run."
        )
        if metrics_store is not None:
            metrics_store.log_memory_event(state["run_id"], "retrieval", False)
        return {"memory_context": ""}


async def memory_writer_node(
    state: AgentState,
    store: VectorStore | None,
    metrics_store=None,
) -> AgentState:
    """Runs exactly once per run, after `final_answer` is set (see
    agent/graph.py's route_after_agent, which now routes to
    "memory_writer" instead of directly to END).

    Phase 5: also where a run's row is closed in the metrics store —
    this node sees the final `status`/`iteration` in state, and is
    guaranteed to run exactly once per run (see agent/graph.py), so this
    is the natural place to log run completion regardless of whether the
    memory write itself succeeds."""
    if store is None:
        if metrics_store is not None:
            metrics_store.end_run(state["run_id"], state["status"], state["iteration"])
        return {}

    try:
        await persist_run_memories(
            store,
            state["user_id"],
            state["run_id"],
            state["task"],
            state["task_type"],
            state["scratchpad"],
            state["final_answer"],
        )
    except Exception:
        logger.exception(
            "memory_writer_node: failed to persist this run's memory "
            "(even after any internal retries) — final_answer was already "
            "produced, so the run still completes; this run's memory "
            "updates are lost, not queued for retry. See AEGIS_HANDOFF.md "
            "'Known issues' for the tradeoff this implies."
        )
    finally:
        if metrics_store is not None:
            metrics_store.end_run(state["run_id"], state["status"], state["iteration"])
    return {}
