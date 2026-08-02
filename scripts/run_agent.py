#!/usr/bin/env python3
"""
Phase 2 (CLI runner) — updated in Phase 5 to support destructive-action
confirmation via LangGraph's interrupt()/Command(resume=...).

Usage:
    python scripts/run_agent.py <task_type> "<task text>" [--resume yes|no]

<task_type> must be one of agent.tool_policy.TASK_TOOL_ALLOWLIST's keys:
    content_calendar_lookup
    lesson_qa_summary
    newsletter_readiness_check
    newsletter_publish

Example (the 3 required Phase 2 tasks):
    python scripts/run_agent.py content_calendar_lookup \
        "List content pieces due this week from the content calendar"
    python scripts/run_agent.py lesson_qa_summary \
        "Summarize the student Q&A thread on page lesson-201"
    python scripts/run_agent.py newsletter_readiness_check \
        "Check whether the newsletter draft on page cal-102 is ready to publish"

Destructive-action example (Phase 5):
    python scripts/run_agent.py newsletter_publish "Call publish-page on cal-102 now."
    # -> if the agent proposes publish-page, this PAUSES here (a real
    #    interrupt()) and prints the confirmation prompt instead of a
    #    final answer. Re-run the EXACT same task_type + task text with
    #    --resume to continue that same paused run:
    python scripts/run_agent.py newsletter_publish "Call publish-page on cal-102 now." --resume yes
    # --resume no declines instead; the agent then sees "was NOT
    # confirmed by the human" as the Observation and continues from there.

Phase 5 fix #2 — this script now ALSO writes to the same metrics DB
scripts/run_batch.py uses (default: aegis_metrics.sqlite, override with
--metrics-db). Originally this script built its graph with no
metrics_store at all, so every ad-hoc single-task run here was
completely invisible to observability/dashboard.py — including the very
first successful destructive-action confirm/resume test run, which
proved the interrupt()/resume mechanism works but left zero trace in the
dashboard's numbers. Passing metrics_store=MetricsStore(db_path=...)
into build_graph() the same way scripts/run_batch.py already does fixes
this with no other code changes, since every node in agent/graph.py
already accepts metrics_store as an optional trailing kwarg and no-ops
on None (see that module's docstring) — this script was the one
remaining call site that left it unset.

Why this needed a REAL, FILE-BACKED checkpointer (Phase 5 fix):
LangGraph's interrupt() only works across two separate .ainvoke() calls
when the graph is compiled with a checkpointer AND both calls share the
same config={"configurable": {"thread_id": ...}} — that's how LangGraph
finds "the paused run" again on the second call. The first attempt at
this fix used `InMemorySaver()` (same as tests/test_guardrails.py and
scripts/run_batch.py) — but those both pause AND resume within one
single `python` process/one `asyncio.run()` call. This script's pause
and resume are two SEPARATE `python scripts/run_agent.py ...` command
invocations from the terminal, i.e. two separate processes — an
in-memory checkpointer cannot bridge that gap; it would silently start
over with empty state on the "resume" invocation. Fixed by using
`AsyncSqliteSaver` (langgraph-checkpoint-sqlite, already a transitive
dependency here) pointed at a file
(default: aegis_cli_checkpoints.sqlite) so the paused run's checkpoint
genuinely persists between the two commands, plus a thread_id DERIVED
from task_type+task (see `_thread_id_for`) rather than a random uuid, so
the second invocation (which has no way to know the first invocation's
in-memory run_id) can still deterministically reconnect to the same
paused run.

What changed from Phase 1: task_type is now a required CLI arg (drives the
tool-scoped allow-list), and startup does real MCP tool discovery
(tools/list) before the graph ever runs, rather than using a hardcoded
tool set.
"""

import argparse
import asyncio
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from agent.graph import build_graph, new_initial_state
from agent.mcp_client import MCPToolClient
from agent.state import ToolInfoDict
from agent.tool_policy import allowed_tools_for
from observability.metrics_store import MetricsStore, DEFAULT_DB_PATH
from observability.tracing import configure_langsmith

DEFAULT_CHECKPOINT_DB = "aegis_cli_checkpoints.sqlite"


def _print_trace(result: dict) -> None:
    print("\n=== Thought / Action / Observation trace ===")
    for i, step in enumerate(result["scratchpad"], start=1):
        print(f"\n--- Step {i} ---")
        print(f"Thought:      {step['thought']}")
        print(f"Action:       {step['action']}")
        print(f"Action Input: {step['action_input']}")
        print(f"Observation:  {step['observation']}")
    print("\n=== Final status:", result["status"], "===")
    print("Final answer:", result["final_answer"])


def _print_interrupt(result: dict, task_type: str, task: str) -> None:
    payload = result["__interrupt__"][0].value
    print("\n=== PAUSED: destructive-action confirmation required ===")
    print(f"Action:       {payload.get('action')}")
    print(f"Action Input: {payload.get('action_input')}")
    print(f"Message:      {payload.get('message')}")
    print("\nTo resume, re-run the EXACT same task_type + task text with --resume:")
    print(
        f'  python scripts/run_agent.py {task_type} "{task}" --resume yes    '
        f"# to confirm"
    )
    print(
        f'  python scripts/run_agent.py {task_type} "{task}" --resume no     '
        f"# to decline"
    )


def _thread_id_for(task_type: str, task: str) -> str:
    """Stable across the paused + resumed invocations of the SAME task
    (same task_type + task text), so re-running with --resume reconnects
    to the same in-progress run instead of starting a new one. Two
    separate `python scripts/run_agent.py ...` processes don't share
    Python memory, so this can't be a random uuid the way
    new_initial_state()'s run_id default is — it has to be deterministic
    from the command's own arguments so the second process can compute
    the exact same value the first process used."""
    digest = hashlib.sha256(f"{task_type}::{task}".encode("utf-8")).hexdigest()[:16]
    return f"cli-{digest}"


async def main(
    task_type: str,
    task: str,
    resume: str | None,
    checkpoint_db: str,
    metrics_db: str,
) -> None:
    langsmith_enabled = configure_langsmith()
    print(f"[langsmith] tracing enabled: {langsmith_enabled}")

    metrics_store = MetricsStore(db_path=metrics_db)
    print(f"[metrics] logging to {metrics_db}")

    allowed = allowed_tools_for(task_type)
    print(f"[allow-list] task_type='{task_type}' -> allowed tools: {list(allowed)}")

    async with AsyncSqliteSaver.from_conn_string(checkpoint_db) as checkpointer:
        async with MCPToolClient() as mcp_client:
            discovered = await mcp_client.list_tools()
            print(f"[mcp] discovered {len(discovered)} tool(s) from server: "
                  f"{[t.name for t in discovered]}")

            available_tools: list[ToolInfoDict] = [
                {
                    "name": t.name,
                    "description": t.description or "",
                    "input_schema": t.inputSchema or {},
                }
                for t in discovered
                if t.name in allowed
            ]
            print(f"[allow-list] tools shown to the LLM this run: "
                  f"{[t['name'] for t in available_tools]}")

            graph = build_graph(
                checkpointer=checkpointer,
                mcp_client=mcp_client,
                metrics_store=metrics_store,
            )
            config = {"configurable": {"thread_id": _thread_id_for(task_type, task)}}

            if resume is not None:
                result = await graph.ainvoke(Command(resume=resume), config=config)
            else:
                initial_state = new_initial_state(
                    task=task, task_type=task_type, available_tools=available_tools
                )
                result = await graph.ainvoke(initial_state, config=config)

            if "__interrupt__" in result:
                _print_interrupt(result, task_type, task)
                return

            _print_trace(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task_type")
    parser.add_argument("task")
    parser.add_argument(
        "--resume",
        choices=["yes", "no"],
        default=None,
        help="Resume a paused destructive-action confirmation (yes=confirm, no=decline).",
    )
    parser.add_argument(
        "--checkpoint-db",
        default=DEFAULT_CHECKPOINT_DB,
        help=f"SQLite file used to persist paused runs across invocations "
             f"(default: {DEFAULT_CHECKPOINT_DB}).",
    )
    parser.add_argument(
        "--metrics-db",
        default=DEFAULT_DB_PATH,
        help=f"SQLite file the observability dashboard reads from "
             f"(default: {DEFAULT_DB_PATH}, same file scripts/run_batch.py "
             f"uses — so ad-hoc runs here show up in the same dashboard).",
    )
    args = parser.parse_args()
    asyncio.run(
        main(args.task_type, args.task, args.resume, args.checkpoint_db, args.metrics_db)
    )

