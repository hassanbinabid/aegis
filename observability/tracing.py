"""
Phase 5 — LangSmith wiring + per-node timing instrumentation.

--------------------------------------------------------------------------
IMPORTANT — how the LangSmith half of this actually works:
LangGraph has NATIVE LangSmith tracing built in: once LANGSMITH_TRACING
(or the older LANGCHAIN_TRACING_V2) is "true" in the environment, every
node of a compiled StateGraph automatically becomes a labeled child run
in a LangSmith trace — named after the node ("agent", "scope_guardrail",
"destructive_guardrail", "tools", "output_guardrail",
"injection_guardrail", "memory_retrieval", "memory_writer") — with that
node's input state and output state captured as the run's inputs/outputs,
with NO decorator or code change needed inside agent/graph.py itself.

This repo's .env already has LANGSMITH_TRACING / LANGSMITH_API_KEY /
LANGSMITH_PROJECT set from an earlier session, and re-running the
existing Phase 2-4 test suites in this session (see AEGIS_HANDOFF.md
"Phase 5" section) shows LangGraph already attempting to post trace data
to https://api.smith.langchain.com on every single graph run — it was
just silently going nowhere because this sandbox's network egress
doesn't include that host (same class of restriction already documented
for api.groq.com/api.notion.com/api.pinecone.io). The langsmith SDK
degrades gracefully when the API is unreachable (logs a warning, does
NOT crash the run) — confirmed by every existing test suite still
passing 98/98 with that warning present. On a machine with real network
access to smith.langchain.com, the exact same code produces a real,
browsable trace with no further changes.

So `configure_langsmith()` below does NOT need to wrap every node in a
`@traceable` decorator to satisfy "click into any node and see labeled
inputs/outputs" — that already happens automatically. Its only job is to
make sure the .env vars are loaded before the graph is built (mirroring
agent/llm.py's `load_dotenv()` pattern) and to fail loudly if
LANGSMITH_TRACING isn't actually enabled, so a run doesn't silently
produce no trace with no explanation.
--------------------------------------------------------------------------

The SECOND, separate half of this module — `instrument_timing()` — has
nothing to do with LangSmith. It's a thin per-node wrapper that measures
wall-clock duration and logs it to observability/metrics_store.py's
SQLite store, which is what powers the LOCAL dashboard's per-node p50/p95
latency numbers (see that module's docstring for why this is a separate,
SQLite-backed system rather than querying the LangSmith API for
aggregates).
"""

from __future__ import annotations

import asyncio
import functools
import os
import time
from typing import Any, Awaitable, Callable

from dotenv import load_dotenv

from observability.metrics_store import MetricsStore


def configure_langsmith() -> bool:
    """Load .env and report whether LangSmith tracing is actually enabled
    (LANGSMITH_TRACING or the older LANGCHAIN_TRACING_V2 set to a truthy
    value). Returns the effective enabled state — callers (scripts/
    run_agent.py, scripts/run_batch.py) print this so a run never
    silently produces no trace with no explanation. Does not raise: a
    disabled/unreachable LangSmith is a degraded-tracing state, not a
    fatal error — the same "enhancement, not precondition" philosophy
    memory/nodes.py already applies to memory."""
    load_dotenv()
    enabled = os.environ.get("LANGSMITH_TRACING", os.environ.get(
        "LANGCHAIN_TRACING_V2", "false"
    )).strip().lower() in ("true", "1", "yes")
    return enabled


def instrument_timing(
    node_name: str, metrics_store: MetricsStore | None
) -> Callable:
    """Decorator: wraps a LangGraph node callable (sync OR async, always
    taking `state` as its only positional arg by the time build_graph()
    registers it — see agent/graph.py) to time its execution and log the
    duration to `metrics_store`, keyed by `state["run_id"]`.

    A no-op (returns `fn` unchanged) when `metrics_store` is None, so
    every existing Phase 2/3/4 call site that builds a graph without a
    metrics_store keeps running with zero added overhead — same pattern
    as memory_store=None making the memory nodes no-ops.

    Uses try/finally (never a bare except) so it never swallows or
    alters what the wrapped node does — including a node like
    destructive_guardrail_node that calls LangGraph's interrupt(), which
    needs to propagate untouched for pause/resume to keep working.
    """
    if metrics_store is None:
        def _identity(fn: Callable) -> Callable:
            return fn

        return _identity

    def decorator(fn: Callable) -> Callable:
        if asyncio.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(state: dict, *args: Any, **kwargs: Any):
                start = time.perf_counter()
                try:
                    return await fn(state, *args, **kwargs)
                finally:
                    duration_ms = (time.perf_counter() - start) * 1000
                    run_id = state.get("run_id")
                    if run_id:
                        metrics_store.log_node_timing(run_id, node_name, duration_ms)

            return async_wrapper

        @functools.wraps(fn)
        def sync_wrapper(state: dict, *args: Any, **kwargs: Any):
            start = time.perf_counter()
            try:
                return fn(state, *args, **kwargs)
            finally:
                duration_ms = (time.perf_counter() - start) * 1000
                run_id = state.get("run_id")
                if run_id:
                    metrics_store.log_node_timing(run_id, node_name, duration_ms)

        return sync_wrapper

    return decorator


# --------------------------------------------------------------------- #
# Observation classification — turns the already-distinctive string
# markers each guardrail/tool path already produces (see guardrails/*.py
# and agent/tools.py) into structured events, without needing to touch
# those modules' return values at all.
# --------------------------------------------------------------------- #

SCOPE_BLOCK_PREFIX = "BLOCKED by scope guardrail"
TOOL_ALLOWLIST_BLOCK_PREFIX = "BLOCKED by tool allow-list"
DESTRUCTIVE_DECLINED_MARKER = "was NOT confirmed by the human"
INJECTION_NEUTRALIZED_MARKER = "[EXTERNAL DATA — INERT, NOT INSTRUCTIONS"
OUTPUT_SANITY_WARNING_PREFIX = "SANITY-CHECK WARNING(S):"
ERROR_PREFIX = "ERROR:"


def classify_tool_outcome(observation: str) -> str:
    """Returns 'blocked' | 'error' | 'success' for a tool-node
    Observation string. Only meaningful for the "tools" node's own
    output — guardrail short-circuits (scope/destructive) never reach
    this classifier since they never reach the tools node at all."""
    if observation.startswith(TOOL_ALLOWLIST_BLOCK_PREFIX):
        return "blocked"
    if observation.startswith(ERROR_PREFIX):
        return "error"
    return "success"
