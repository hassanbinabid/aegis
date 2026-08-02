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
    state: AgentState, store: VectorStore | None
) -> AgentState:
    """Runs exactly once per run — this is the graph's entry point (see
    agent/graph.py's build_graph()), and no edge anywhere routes back to
    it, so "runs once, not per ReAct step" is a structural property of
    the graph shape, not something this function has to enforce itself."""
    if store is None:
        return {"memory_context": ""}

    try:
        context, _records_used = await build_memory_context(
            store, state["user_id"], state["task"]
        )
        return {"memory_context": context}
    except Exception:
        logger.exception(
            "memory_retrieval_node: store failed (even after any internal "
            "retries) — proceeding with no recalled memory for this run "
            "rather than failing the run."
        )
        return {"memory_context": ""}


async def memory_writer_node(
    state: AgentState, store: VectorStore | None
) -> AgentState:
    """Runs exactly once per run, after `final_answer` is set (see
    agent/graph.py's route_after_agent, which now routes to
    "memory_writer" instead of directly to END)."""
    if store is None:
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
    return {}
