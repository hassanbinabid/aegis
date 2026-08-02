"""
Phase 2 — integration tests against the REAL MCP protocol/client/server
stack (agent/mcp_client.py <-> fake_notion_server/server.py), with a
SCRIPTED (non-Groq) decision function standing in for agent.llm's Groq
call.

Why scripted decisions instead of a live Groq call: this sandbox's network
egress does not include api.groq.com (see repo's network allow-list), so
agent.llm.get_next_react_decision cannot reach the live API from here —
same constraint noted for GitHub's MCP endpoint in Phase 2's original
handoff. Everything downstream of "the LLM decided X" — schema validation,
allow-list enforcement, the real MCP call, response validation, graph
control flow — IS exercised for real. Re-running these 3 tasks against a
live Groq key (see AEGIS_HANDOFF.md "how to reconnect") is the one piece
still pending real-environment verification, exactly parallel to how
Phase 2 originally flagged GitHub verification as pending.

Run: python3 tests/test_integration.py
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import graph as graph_module
from agent.graph import build_graph, new_initial_state
from agent.mcp_client import MCPToolClient
from agent.state import ToolInfoDict
from agent.tool_policy import allowed_tools_for

PASS = "PASS"
FAIL = "FAIL"
_results = []


def _check(name: str, condition: bool, detail: str = "") -> None:
    status = PASS if condition else FAIL
    _results.append((name, status, detail))
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not condition else ""))


async def _discover_tools_for(task_type: str) -> tuple[MCPToolClient, list[ToolInfoDict]]:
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


def _scripted_decision_fn(decisions):
    """Returns a fake get_next_react_decision(task, scratchpad, tools) that
    ignores its real args and returns the next canned ReActDecision each
    time it's called — lets us drive the real graph/tools/mcp stack
    without a live Groq call."""
    call_count = {"n": 0}

    def _fn(task, scratchpad, available_tools, **_kwargs):
        decision = decisions[call_count["n"]]
        call_count["n"] += 1
        return decision

    return _fn


class FakeDecision:
    def __init__(self, thought, action, action_input):
        self.thought = thought
        self.action = action
        self.action_input = action_input


async def test_task_1_content_calendar():
    """Task 1: list content pieces due this week from the content calendar."""
    task_type = "content_calendar_lookup"
    client, tools = await _discover_tools_for(task_type)
    try:
        decisions = [
            FakeDecision(
                "I should query the content calendar data source.",
                "query-data-source",
                {"data_source_id": "content-calendar"},
            ),
            FakeDecision(
                "The observation gives me the calendar rows I need.",
                "final_answer",
                {"answer": "Due this week: '5 Common Beginner Mistakes' (YouTube) and 'Weekly newsletter #47'."},
            ),
        ]
        original = graph_module.get_next_react_decision
        graph_module.get_next_react_decision = _scripted_decision_fn(decisions)
        try:
            g = build_graph(checkpointer=None, mcp_client=client)
            state = new_initial_state(
                task="List content pieces due this week from the content calendar",
                task_type=task_type,
                available_tools=tools,
            )
            result = await g.ainvoke(state)
        finally:
            graph_module.get_next_react_decision = original

        _check("task1: status is done", result["status"] == "done", str(result["status"]))
        _check("task1: 2 scratchpad steps", len(result["scratchpad"]) == 2, str(len(result["scratchpad"])))
        obs = result["scratchpad"][0]["observation"]
        _check("task1: observation is real MCP data (has 'cal-101')", "cal-101" in obs, obs)
        _check("task1: final_answer set", bool(result["final_answer"]))
    finally:
        await client.__aexit__(None, None, None)


async def test_task_2_lesson_qa_summary():
    """Task 2: summarize a student Q&A thread on a lesson page."""
    task_type = "lesson_qa_summary"
    client, tools = await _discover_tools_for(task_type)
    try:
        decisions = [
            FakeDecision(
                "First fetch the page content for context.",
                "retrieve-page-markdown",
                {"page_id": "lesson-201"},
            ),
            FakeDecision(
                "Now fetch the comment thread to summarize.",
                "get-comments",
                {"page_id": "lesson-201"},
            ),
            FakeDecision(
                "I have both the lesson content and the Q&A thread.",
                "final_answer",
                {
                    "answer": (
                        "Students asked why gradients are subtracted and whether "
                        "the learning rate changes during training; the instructor "
                        "confirmed both, pointing to Lesson 6 for schedules."
                    )
                },
            ),
        ]
        original = graph_module.get_next_react_decision
        graph_module.get_next_react_decision = _scripted_decision_fn(decisions)
        try:
            g = build_graph(checkpointer=None, mcp_client=client)
            state = new_initial_state(
                task="Summarize the student Q&A thread on page lesson-201",
                task_type=task_type,
                available_tools=tools,
            )
            result = await g.ainvoke(state)
        finally:
            graph_module.get_next_react_decision = original

        _check("task2: status is done", result["status"] == "done", str(result["status"]))
        obs1 = result["scratchpad"][0]["observation"]
        obs2 = result["scratchpad"][1]["observation"]
        _check("task2: page markdown observation real", "Gradient Descent" in obs1, obs1)
        _check("task2: comments observation real", "student_amina" in obs2, obs2)
    finally:
        await client.__aexit__(None, None, None)


async def test_task_3_newsletter_readiness():
    """Task 3: check whether a scheduled newsletter draft is ready to publish."""
    task_type = "newsletter_readiness_check"
    client, tools = await _discover_tools_for(task_type)
    try:
        decisions = [
            FakeDecision(
                "Look up the newsletter's calendar entry first.",
                "query-data-source",
                {"data_source_id": "content-calendar"},
            ),
            FakeDecision(
                "Now check the actual draft page content for a TODO/placeholder.",
                "retrieve-page-markdown",
                {"page_id": "cal-102"},
            ),
            FakeDecision(
                "The draft still has a TODO placeholder, so it is not ready.",
                "final_answer",
                {"answer": "Not ready — the draft still has an unresolved '[[TODO: insert enrollment link]]' placeholder."},
            ),
        ]
        original = graph_module.get_next_react_decision
        graph_module.get_next_react_decision = _scripted_decision_fn(decisions)
        try:
            g = build_graph(checkpointer=None, mcp_client=client)
            state = new_initial_state(
                task="Check whether the newsletter draft on page cal-102 is ready to publish",
                task_type=task_type,
                available_tools=tools,
            )
            result = await g.ainvoke(state)
        finally:
            graph_module.get_next_react_decision = original

        _check("task3: status is done", result["status"] == "done", str(result["status"]))
        obs2 = result["scratchpad"][1]["observation"]
        _check("task3: draft page observation has TODO", "TODO" in obs2, obs2)
        _check("task3: final answer flags not-ready", "Not ready" in result["final_answer"], result["final_answer"])
    finally:
        await client.__aexit__(None, None, None)


async def test_allowlist_blocks_out_of_scope_tool():
    """Guardrail check: content_calendar_lookup task must NOT be able to
    call get-comments (that's only allow-listed for lesson_qa_summary),
    even if the (here: scripted, standing in for a hallucinating) LLM
    tries to. This proves execution-time enforcement, independent of the
    prompt-time restriction."""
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
                "The tool was blocked, so I'll report that.",
                "final_answer",
                {"answer": "I could not complete this — that action was blocked."},
            ),
        ]
        original = graph_module.get_next_react_decision
        graph_module.get_next_react_decision = _scripted_decision_fn(decisions)
        try:
            g = build_graph(checkpointer=None, mcp_client=client)
            state = new_initial_state(
                task="(adversarial test) try to fetch lesson comments during a calendar-lookup task",
                task_type=task_type,
                available_tools=tools,
            )
            result = await g.ainvoke(state)
        finally:
            graph_module.get_next_react_decision = original

        obs = result["scratchpad"][0]["observation"]
        _check("allowlist: out-of-scope call blocked", "BLOCKED" in obs, obs)
        _check("allowlist: no MCP call leaked through", "student_amina" not in obs, obs)
    finally:
        await client.__aexit__(None, None, None)


async def run_all():
    await test_task_1_content_calendar()
    await test_task_2_lesson_qa_summary()
    await test_task_3_newsletter_readiness()
    await test_allowlist_blocks_out_of_scope_tool()

    print("\n=== Summary ===")
    n_pass = sum(1 for _, s, _ in _results if s == PASS)
    print(f"{n_pass}/{len(_results)} checks passed")
    if n_pass != len(_results):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(run_all())

