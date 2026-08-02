"""
Phase 4 — memory test suite.

Acceptance criteria this file exists to prove (see AEGIS_HANDOFF.md's
Phase 4 section for the full write-up):

  1. A preference stated in "session 1" is correctly recalled and
     injected into the system context in "session 2" (a fresh graph run,
     same user_id, no scratchpad carryover between the two).
  2. A conflicting update in a later session triggers the
     conflict-resolution policy: the old value is marked superseded (not
     deleted), the new value becomes active, and an episodic conflict-log
     entry documents the change.
  3. Memory retrieval happens ONCE per run, not once per ReAct step —
     proven by counting store.query() calls across a run with several
     ReAct iterations before final_answer.

Uses FakePineconeMemoryStore (memory/fake_pinecone_store.py) — no network
needed — and monkeypatches both `agent.graph.get_next_react_decision`
(same pattern tests/test_guardrails.py already uses) and
`memory.writer.extract_memory_updates` (this file's equivalent scripted
stand-in for memory/extraction.py's real Groq call).

Run: python3 tests/test_memory.py
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import graph as graph_module
from agent.graph import build_graph, new_initial_state
from memory import writer as writer_module
from memory.extraction import ExtractedEpisodicEntry, ExtractedSlotFact, MemoryExtractionResult
from memory.fake_pinecone_store import FakePineconeMemoryStore

PASS = "PASS"
FAIL = "FAIL"
_results = []


def _check(name: str, condition: bool, detail: str = "") -> None:
    status = PASS if condition else FAIL
    _results.append((name, status, detail))
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not condition else ""))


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


def _scripted_extraction_fn(result: MemoryExtractionResult):
    def _fn(task, scratchpad, final_answer, model=None):
        return result

    return _fn


USER_ID = "hassan"

# --------------------------------------------------------------------- #
# Session 1 — a preference gets stated and persisted
# --------------------------------------------------------------------- #

SESSION_1_TASK = (
    "Draft this week's newsletter intro. Note: always write our "
    "newsletter copy in a casual, upbeat tone — no corporate-speak."
)

SESSION_1_EXTRACTION = MemoryExtractionResult(
    preferences=[
        ExtractedSlotFact(
            key="tone_voice",
            category="tone",
            text="Write newsletter copy in a casual, upbeat tone — avoid corporate-speak.",
        )
    ],
    entities=[],
    episodic=[
        ExtractedEpisodicEntry(
            text="Drafted the newsletter intro for this week.",
            category="publish_decision",
        )
    ],
)


async def test_session_1_stores_preference():
    store = FakePineconeMemoryStore()

    decisions = [
        FakeDecision(
            "This is a simple drafting task, I can answer directly.",
            "final_answer",
            {"answer": "Drafted a casual, upbeat intro for this week's newsletter."},
        ),
    ]
    original_decision_fn = graph_module.get_next_react_decision
    original_extraction_fn = writer_module.extract_memory_updates
    graph_module.get_next_react_decision = _scripted_decision_fn(decisions)
    writer_module.extract_memory_updates = _scripted_extraction_fn(SESSION_1_EXTRACTION)
    try:
        g = build_graph(checkpointer=None, mcp_client=None, memory_store=store)
        state = new_initial_state(
            task=SESSION_1_TASK,
            task_type="content_calendar_lookup",
            available_tools=[],
            user_id=USER_ID,
        )
        result = await g.ainvoke(state)
    finally:
        graph_module.get_next_react_decision = original_decision_fn
        writer_module.extract_memory_updates = original_extraction_fn

    _check("session1: run completed", result["status"] == "done", str(result["status"]))

    stored = store.all_records(USER_ID)
    pref_records = [r for r in stored if r["memory_type"] == "preference"]
    episodic_records = [r for r in stored if r["memory_type"] == "episodic"]

    _check("session1: exactly one preference record written", len(pref_records) == 1, str(pref_records))
    _check(
        "session1: preference record is active",
        pref_records[0]["status"] == "active" if pref_records else False,
    )
    _check(
        "session1: preference text matches extraction",
        "casual, upbeat" in pref_records[0]["text"] if pref_records else False,
    )
    _check("session1: episodic log entry written", len(episodic_records) == 1, str(episodic_records))
    return store


# --------------------------------------------------------------------- #
# Session 2 — a fresh run recalls the stored preference
# --------------------------------------------------------------------- #


async def test_session_2_recalls_preference(store: FakePineconeMemoryStore):
    captured_memory_context = {}

    def _capturing_decision_fn(decisions):
        call_count = {"n": 0}

        def _fn(task, scratchpad, available_tools, memory_context="", **_kwargs):
            captured_memory_context["value"] = memory_context
            decision = decisions[call_count["n"]]
            call_count["n"] += 1
            return decision

        return _fn

    decisions = [
        FakeDecision(
            "I recall the user's tone preference and can apply it directly.",
            "final_answer",
            {"answer": "Drafted next week's newsletter intro in the usual casual, upbeat tone."},
        ),
    ]
    original_decision_fn = graph_module.get_next_react_decision
    original_extraction_fn = writer_module.extract_memory_updates
    graph_module.get_next_react_decision = _capturing_decision_fn(decisions)
    # Session 2 produces no new preference/entity facts — just confirms recall.
    writer_module.extract_memory_updates = _scripted_extraction_fn(
        MemoryExtractionResult(
            episodic=[ExtractedEpisodicEntry(text="Drafted next week's newsletter intro.")]
        )
    )
    try:
        g = build_graph(checkpointer=None, mcp_client=None, memory_store=store)
        state = new_initial_state(
            task="Draft the intro paragraph for next week's newsletter.",
            task_type="content_calendar_lookup",
            available_tools=[],
            user_id=USER_ID,  # SAME user — no scratchpad carryover, fresh run/state
        )
        result = await g.ainvoke(state)
    finally:
        graph_module.get_next_react_decision = original_decision_fn
        writer_module.extract_memory_updates = original_extraction_fn

    memory_context = captured_memory_context.get("value", "")
    _check(
        "session2: memory_context was non-empty (something was recalled)",
        bool(memory_context),
        memory_context,
    )
    _check(
        "session2: recalled preference text present in memory_context",
        "casual, upbeat" in memory_context,
        memory_context,
    )
    _check("session2: run completed", result["status"] == "done", str(result["status"]))


# --------------------------------------------------------------------- #
# Session 3 — a conflicting preference update fires the conflict policy
# --------------------------------------------------------------------- #

SESSION_3_EXTRACTION = MemoryExtractionResult(
    preferences=[
        ExtractedSlotFact(
            key="tone_voice",  # SAME slot key as session 1 -> genuine conflict
            category="tone",
            text="Write newsletter copy in a formal, polished tone — no slang.",
        )
    ],
    episodic=[
        ExtractedEpisodicEntry(text="Updated the house style for newsletters to a formal tone.")
    ],
)


async def test_session_3_conflict_resolution(store: FakePineconeMemoryStore):
    decisions = [
        FakeDecision(
            "The user wants to change the house tone going forward.",
            "final_answer",
            {"answer": "Understood — switching to a formal, polished tone from now on."},
        ),
    ]
    original_decision_fn = graph_module.get_next_react_decision
    original_extraction_fn = writer_module.extract_memory_updates
    graph_module.get_next_react_decision = _scripted_decision_fn(decisions)
    writer_module.extract_memory_updates = _scripted_extraction_fn(SESSION_3_EXTRACTION)
    try:
        g = build_graph(checkpointer=None, mcp_client=None, memory_store=store)
        state = new_initial_state(
            task="From now on, use a formal, polished tone for newsletters instead.",
            task_type="content_calendar_lookup",
            available_tools=[],
            user_id=USER_ID,
        )
        result = await g.ainvoke(state)
    finally:
        graph_module.get_next_react_decision = original_decision_fn
        writer_module.extract_memory_updates = original_extraction_fn

    _check("session3: run completed", result["status"] == "done", str(result["status"]))

    stored = store.all_records(USER_ID)
    pref_records = [r for r in stored if r["memory_type"] == "preference"]
    active_prefs = [r for r in pref_records if r["status"] == "active"]
    superseded_prefs = [r for r in pref_records if r["status"] == "superseded"]
    conflict_logs = [
        r
        for r in stored
        if r["memory_type"] == "episodic" and r["category"] == "conflict_log"
    ]

    _check(
        "session3: exactly one ACTIVE preference for this slot (old one superseded, not duplicated)",
        len(active_prefs) == 1,
        str(active_prefs),
    )
    _check(
        "session3: active preference is the NEW (formal) value",
        "formal, polished" in active_prefs[0]["text"] if active_prefs else False,
    )
    _check(
        "session3: exactly one superseded preference record (audit trail preserved, not deleted)",
        len(superseded_prefs) == 1,
        str(superseded_prefs),
    )
    _check(
        "session3: superseded record still holds the OLD (casual) value",
        "casual, upbeat" in superseded_prefs[0]["text"] if superseded_prefs else False,
    )
    _check(
        "session3: superseded record points at the new record via superseded_by",
        bool(superseded_prefs[0]["superseded_by"]) if superseded_prefs else False,
    )
    _check(
        "session3: exactly one conflict_log episodic entry written",
        len(conflict_logs) == 1,
        str(conflict_logs),
    )
    _check(
        "session3: conflict_log entry names both old and new values",
        (
            "casual, upbeat" in conflict_logs[0]["text"]
            and "formal, polished" in conflict_logs[0]["text"]
            if conflict_logs
            else False
        ),
        conflict_logs[0]["text"] if conflict_logs else "",
    )

    # A later retrieval must surface ONLY the new value, never the superseded one.
    from memory.retrieval import build_memory_context

    context, records_used = await build_memory_context(
        store, USER_ID, "What tone should newsletters use?"
    )
    _check("session3: retrieval after conflict surfaces the NEW value", "formal, polished" in context, context)
    preference_lines = [line for line in context.splitlines() if line.startswith("- [preference/")]
    _check(
        "session3: the recalled PREFERENCE slot itself shows only the new value "
        "(the old value may still appear elsewhere, in the conflict_log audit "
        "entry — that's intentional, see memory/writer.py's module docstring)",
        len(preference_lines) == 1 and "casual, upbeat" not in preference_lines[0],
        str(preference_lines),
    )


# --------------------------------------------------------------------- #
# Retrieval-runs-once-per-run proof (not once per ReAct step)
# --------------------------------------------------------------------- #


async def test_retrieval_runs_once_per_run_not_per_step():
    store = FakePineconeMemoryStore()
    query_call_count = {"n": 0}
    original_query = store.query

    async def _counting_query(*args, **kwargs):
        query_call_count["n"] += 1
        return await original_query(*args, **kwargs)

    store.query = _counting_query  # type: ignore[method-assign]

    # A multi-step task: three tool-free "thinking" steps before final_answer,
    # so the agent node (and therefore the "agent -> ... -> agent" loop) runs
    # multiple times per run. Since every tool call in this run is
    # out-of-scope for the allow-list, the scope guardrail blocks each one
    # (no MCP client needed) and the loop simply continues to the next step.
    decisions = [
        FakeDecision(f"Thinking step {i}.", "get-comments", {"page_id": "lesson-201"})
        for i in range(1, 4)
    ] + [
        FakeDecision("Enough steps taken, wrapping up.", "final_answer", {"answer": "Done."}),
    ]
    original_decision_fn = graph_module.get_next_react_decision
    original_extraction_fn = writer_module.extract_memory_updates
    graph_module.get_next_react_decision = _scripted_decision_fn(decisions)
    writer_module.extract_memory_updates = _scripted_extraction_fn(MemoryExtractionResult())
    try:
        g = build_graph(checkpointer=None, mcp_client=None, memory_store=store)
        state = new_initial_state(
            task="Multi-step task to prove retrieval only runs once.",
            task_type="content_calendar_lookup",  # get-comments is NOT in this allow-list
            available_tools=[],
            user_id="a-different-user",
            max_iterations=8,
        )
        result = await g.ainvoke(state)
    finally:
        graph_module.get_next_react_decision = original_decision_fn
        writer_module.extract_memory_updates = original_extraction_fn

    _check(
        "retrieval_once: multiple ReAct iterations actually occurred this run",
        result["iteration"] >= 3,
        str(result["iteration"]),
    )
    _check(
        "retrieval_once: store.query() was called exactly 3 times total "
        "(once per memory_type, ALL from the single memory_retrieval pass — "
        "not 3 x iteration count)",
        query_call_count["n"] == 3,
        str(query_call_count["n"]),
    )


async def run_all():
    store_after_session_1 = await test_session_1_stores_preference()
    await test_session_2_recalls_preference(store_after_session_1)
    await test_session_3_conflict_resolution(store_after_session_1)
    await test_retrieval_runs_once_per_run_not_per_step()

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
