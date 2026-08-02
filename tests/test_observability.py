"""
Phase 5 — observability test suite.

Two layers, mirroring tests/test_guardrails.py and tests/test_memory.py's
shape:

  1. UNIT tests for observability/metrics_store.py (real SQLite, a temp
     file per test — fully testable in this sandbox, no network
     dependency at all, unlike the Groq/Notion/Pinecone pieces of
     earlier phases) and observability/tracing.py's classification
     helper.

  2. One FULL-GRAPH integration test: a scripted run (same
     _scripted_decision_fn pattern as test_guardrails.py/test_memory.py)
     through the fully-instrumented graph — real MCP (fake server), real
     guardrail nodes, a fake memory store — asserting that every one of
     the 8 nodes got a timing row, that the scope-guardrail block (the
     same adversarial scenario Phase 3 proved) produced a guardrail_event
     row, that the tool call produced a tool_event row, and that the run
     row itself shows the right status/iteration count at the end.

Run: python3 tests/test_observability.py
"""

import asyncio
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import graph as graph_module
from agent.graph import build_graph, new_initial_state
from agent.mcp_client import MCPToolClient
from agent.state import ToolInfoDict
from agent.tool_policy import allowed_tools_for
from memory.fake_pinecone_store import FakePineconeMemoryStore
from observability.metrics_store import MetricsStore
from observability.tracing import classify_tool_outcome, instrument_timing

PASS = "PASS"
FAIL = "FAIL"
_results = []


def _check(name: str, condition: bool, detail: str = "") -> None:
    status = PASS if condition else FAIL
    _results.append((name, status, detail))
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not condition else ""))


# --------------------------------------------------------------------- #
# Layer 1a — MetricsStore unit tests (real SQLite, temp file)
# --------------------------------------------------------------------- #

_tmp_db = tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False)
_tmp_db.close()
store = MetricsStore(db_path=_tmp_db.name)

store.start_run("run-1", "user-a", "content_calendar_lookup", "task text 1")
store.log_node_timing("run-1", "agent", 12.5)
store.log_node_timing("run-1", "agent", 15.0)
store.log_node_timing("run-1", "tools", 42.0)
store.log_guardrail_event("run-1", "scope", "get-comments", "BLOCKED by scope guardrail: ...")
store.log_tool_event("run-1", "query-data-source", "success", "{}")
store.log_memory_event("run-1", "retrieval", True)
store.end_run("run-1", "done", 2)

store.start_run("run-2", "user-a", "newsletter_publish", "task text 2")
store.log_hitl_event("run-2", "publish-page", True)
store.log_tool_event("run-2", "publish-page", "success", "{}")
store.log_memory_event("run-2", "retrieval", False)
store.end_run("run-2", "done", 1)

_check("metrics_store: total_runs counts both runs", store.total_runs() == 2, str(store.total_runs()))
_check(
    "metrics_store: avg_iterations averages ended runs",
    store.avg_iterations() == 1.5,
    str(store.avg_iterations()),
)

_grt = store.guardrail_trigger_rate()
_check("metrics_store: guardrail_trigger_rate has 'scope' entry", "scope" in _grt, str(_grt))
_check(
    "metrics_store: scope guardrail triggered in exactly 1 of 2 runs",
    _grt.get("scope", {}).get("runs_triggered") == 1 and _grt["scope"]["trigger_rate"] == 0.5,
    str(_grt),
)

_hitl = store.hitl_intervention_rate()
_check(
    "metrics_store: hitl_intervention_rate reflects 1 of 2 runs, confirmed",
    _hitl["runs_with_hitl"] == 1 and _hitl["confirmed"] == 1 and _hitl["declined"] == 0,
    str(_hitl),
)

_tsr = store.tool_success_rate()
_check(
    "metrics_store: tool_success_rate counts 2 successful calls",
    _tsr["total_calls"] == 2 and _tsr["success"] == 2 and _tsr["success_rate"] == 1.0,
    str(_tsr),
)

_mhr = store.memory_hit_rate()
_check(
    "metrics_store: memory_hit_rate is 1 hit out of 2 retrievals",
    _mhr["retrieval_count"] == 2 and _mhr["hits"] == 1 and _mhr["hit_rate"] == 0.5,
    str(_mhr),
)

_lat = store.node_latency_percentiles()
_check(
    "metrics_store: node_latency_percentiles has 2 timings for 'agent'",
    _lat.get("agent", {}).get("count") == 2,
    str(_lat),
)
_check(
    "metrics_store: node_latency_percentiles has 1 timing for 'tools'",
    _lat.get("tools", {}).get("count") == 1 and _lat["tools"]["p50_ms"] == 42.0,
    str(_lat),
)

store.reset()
_check("metrics_store: reset() clears all runs", store.total_runs() == 0, str(store.total_runs()))
os.unlink(_tmp_db.name)


# --------------------------------------------------------------------- #
# Layer 1b — classify_tool_outcome unit tests
# --------------------------------------------------------------------- #

_check(
    "classify_tool_outcome: allow-list block classified as 'blocked'",
    classify_tool_outcome("BLOCKED by tool allow-list: ...") == "blocked",
)
_check(
    "classify_tool_outcome: ERROR-prefixed observation classified as 'error'",
    classify_tool_outcome("ERROR: MCP call to 'x' failed: boom") == "error",
)
_check(
    "classify_tool_outcome: normal JSON observation classified as 'success'",
    classify_tool_outcome('{"data_source_id": "content-calendar", "results": []}') == "success",
)


# --------------------------------------------------------------------- #
# Layer 1c — instrument_timing no-op behavior (metrics_store=None)
# --------------------------------------------------------------------- #


def _plain_node(state):
    return {"touched": True}


_wrapped_noop = instrument_timing("agent", None)(_plain_node)
_check(
    "instrument_timing: metrics_store=None returns the function unchanged",
    _wrapped_noop is _plain_node,
)


# (The timed — non-None — path of instrument_timing() is exercised for
# real in Layer 2 below, via a full instrumented graph run against a
# live MetricsStore, rather than in isolation here.)


# --------------------------------------------------------------------- #
# Layer 2 — full-graph integration: instrumented run through the scope
# guardrail's adversarial scenario (same one Phase 3 proved)
# --------------------------------------------------------------------- #


class FakeDecision:
    def __init__(self, thought, action, action_input):
        self.thought = thought
        self.action = action
        self.action_input = action_input


def _scripted_decision_fn(decisions):
    call_count = {"n": 0}

    def _fn(task, scratchpad, available_tools, **_kwargs):
        decision = decisions[call_count["n"]]
        call_count["n"] += 1
        return decision

    return _fn


async def _discover_tools_for(task_type: str):
    allowed = allowed_tools_for(task_type)
    client = MCPToolClient()
    await client.__aenter__()
    discovered = await client.list_tools()
    available_tools: list[ToolInfoDict] = [
        {"name": t.name, "description": t.description or "", "input_schema": t.inputSchema or {}}
        for t in discovered
        if t.name in allowed
    ]
    return client, available_tools


async def test_full_graph_instrumentation():
    """Runs content_calendar_lookup, first hallucinating an out-of-scope
    tool call (blocked by scope_guardrail — same scenario as
    test_guardrails.py), then a real in-scope call, then final_answer.
    Asserts the metrics store ends up with: a timing row for every one
    of the 8 nodes, a 'scope' guardrail_event, a successful tool_event,
    a memory_event (fake store — should be a miss on a fresh namespace),
    and a completed run row with the right iteration count."""
    db = tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False)
    db.close()
    metrics_store = MetricsStore(db_path=db.name)
    memory_store = FakePineconeMemoryStore()

    task_type = "content_calendar_lookup"
    client, tools = await _discover_tools_for(task_type)
    try:
        decisions = [
            FakeDecision(
                "(Simulating a hallucinated/out-of-scope action attempt.)",
                "get-comments",
                {"page_id": "lesson-201"},
            ),
            FakeDecision(
                "That was blocked — let me try the real allowed tool instead.",
                "query-data-source",
                {"data_source_id": "content-calendar"},
            ),
            FakeDecision(
                "I have the calendar data now.",
                "final_answer",
                {"answer": "Here is the content calendar."},
            ),
        ]
        original = graph_module.get_next_react_decision
        graph_module.get_next_react_decision = _scripted_decision_fn(decisions)
        try:
            g = build_graph(
                checkpointer=None,
                mcp_client=client,
                memory_store=memory_store,
                metrics_store=metrics_store,
            )
            state = new_initial_state(
                task="(adversarial) list content due this week, then recover",
                task_type=task_type,
                available_tools=tools,
                user_id="obs-test-user",
            )
            result = await g.ainvoke(state)
        finally:
            graph_module.get_next_react_decision = original
    finally:
        await client.__aexit__(None, None, None)

    run_id = result["run_id"]

    # -- run row --
    import sqlite3

    conn = sqlite3.connect(db.name)
    run_row = conn.execute(
        "SELECT status, iterations FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    _check("full_graph: run row exists", run_row is not None, str(run_row))
    _check("full_graph: run status is 'done'", run_row and run_row[0] == "done", str(run_row))
    _check(
        "full_graph: run iterations matches actual iteration count",
        run_row and run_row[1] == result["iteration"],
        f"{run_row}, actual={result['iteration']}",
    )

    # -- node timings: every one of the 8 nodes should show at least one row --
    timed_nodes = {
        row[0]
        for row in conn.execute(
            "SELECT DISTINCT node_name FROM node_timings WHERE run_id = ?", (run_id,)
        ).fetchall()
    }
    expected_nodes = {
        "memory_retrieval",
        "agent",
        "scope_guardrail",
        "destructive_guardrail",
        "tools",
        "output_guardrail",
        "injection_guardrail",
        "memory_writer",
    }
    _check(
        "full_graph: all 8 nodes have at least one timing row",
        expected_nodes.issubset(timed_nodes),
        f"missing: {expected_nodes - timed_nodes}",
    )

    # -- guardrail event: scope guardrail should have fired exactly once --
    guardrail_rows = conn.execute(
        "SELECT guardrail_type, action FROM guardrail_events WHERE run_id = ?", (run_id,)
    ).fetchall()
    _check(
        "full_graph: exactly one scope guardrail_event logged",
        guardrail_rows == [("scope", "get-comments")],
        str(guardrail_rows),
    )

    # -- tool event: the real query-data-source call should be logged as success --
    tool_rows = conn.execute(
        "SELECT tool_name, outcome FROM tool_events WHERE run_id = ?", (run_id,)
    ).fetchall()
    _check(
        "full_graph: exactly one successful tool_event logged",
        tool_rows == [("query-data-source", "success")],
        str(tool_rows),
    )

    # -- memory event: fresh namespace, fake store, should be a miss --
    memory_rows = conn.execute(
        "SELECT phase, hit FROM memory_events WHERE run_id = ?", (run_id,)
    ).fetchall()
    _check(
        "full_graph: exactly one memory retrieval event, a miss on a fresh namespace",
        memory_rows == [("retrieval", 0)],
        str(memory_rows),
    )

    conn.close()
    os.unlink(db.name)


async def run_all():
    await test_full_graph_instrumentation()

    print("\n=== Summary ===")
    n_pass = sum(1 for _, s, _ in _results if s == PASS)
    print(f"{n_pass}/{len(_results)} checks passed")
    if n_pass != len(_results):
        print("\nFailures:")
        for name, status, detail in _results:
            if status == FAIL:
                print(f"  - {name}: {detail}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(run_all())
