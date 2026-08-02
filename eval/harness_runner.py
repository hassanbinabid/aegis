"""
Phase 6 â€” Step 4: Eval harness runner (execution only, no scoring).

Loads every test case from `eval/test_cases_*.jsonl`, runs each one through
the real Aegis graph (real fake-MCP-server tool calls, real Groq calls,
real guardrail nodes â€” nothing stubbed), and writes one raw result file per
test case to `results/raw/{test_id}.json`. Deliberately contains ZERO
scoring logic â€” Steps 5/6/7 read these raw files and score them; this
script's only job is "run it and capture everything faithfully."

--------------------------------------------------------------------------
Design decisions worth flagging (matches the reasoning style already in
agent/graph.py's docstrings, so future-you isn't left guessing why):

1. ONE MCPToolClient, ONE compiled graph, for the WHOLE harness run â€” not
   one per test case. `agent/mcp_client.py`'s own docstring says "one
   instance per graph run (or per process)" â€” per-process is fine here and
   avoids spawning a fresh fake_notion_server subprocess per test case
   (cheap for the fake server, but this keeps the same pattern working
   once AEGIS_USE_LIVE_NOTION_MCP=true points at a real rate-limited
   server). Isolation between test cases is via `thread_id`, not via a
   fresh client/graph.

2. Checkpointer = MemorySaver, not the project's SqliteSaver
   (aegis_checkpoints.sqlite). This is a deliberate divergence worth your
   attention: interrupt()/Command(resume=...) needs SOME checkpointer to
   pause/resume across two .ainvoke() calls, but eval runs are ephemeral â€”
   we don't want 50+ eval runs accumulating in the same on-disk checkpoint
   DB your real scripts/run_agent.py sessions use. If you'd rather share
   the real SqliteSaver (e.g. to inspect a failed eval run's checkpoint
   state after the fact), swap `MemorySaver()` for a `SqliteSaver` pointed
   at a separate `eval_checkpoints.sqlite` â€” just don't point it at the
   same file real runs use.

3. trace_id capture: LangSmith tracing here is the same "automatic via env
   vars" mechanism documented in observability/tracing.py â€” no code inside
   graph.py needs to change. The one thing THIS script has to do is
   pre-assign the root run's UUID by passing `config={"run_id": ...}` to
   `.ainvoke()`, since that's the only way to get a LangSmith trace id
   back out of an automatically-traced LangGraph call. That same UUID
   string is also used as AgentState's own `run_id` and as the
   checkpointer's `thread_id` â€” one id, three roles (LangSmith trace id /
   dashboard run_id / checkpoint thread), which keeps a single eval run
   traceable end-to-end from any of the three systems.

4. `available_tools` is built from a REAL `tools/list` call, then filtered
   through `agent/tool_policy.allowed_tools_for(task_type)` â€” the same
   prompt-time restriction agent/llm.py itself applies. This means a test
   case whose gold sequence calls a tool outside its own task_type's
   allow-list is a bad test case, not something this runner works around.

5. Destructive-action interrupts: if `.ainvoke()` returns a state dict
   containing "__interrupt__", the run paused for HITL confirmation. This
   runner resumes automatically using the test case's own `hitl_response`
   field ("confirm" | "decline") via `Command(resume=...)` â€” note
   `destructive_guardrail_node`'s own confirmed-check
   (`str(confirmation).strip().lower() in ("yes","y","confirm","approve")`)
   already treats "confirm" as an affirmative and anything else
   (including "decline") as a decline, so the test schema's literal values
   can be passed straight through with no translation.

   This is a LOOP, not a single if-check: an agent that gets declined once
   is not guaranteed to give up â€” it can (and, per the first real batch
   run on 2026-07-31, does) re-attempt the same destructive action, which
   re-enters destructive_guardrail_node and interrupts AGAIN inside the
   very same resumed `.ainvoke()` call. Resuming only once left those runs
   permanently stuck at status="running" with no error. The loop keeps
   resuming with the same `hitl_response` until no interrupt remains, capped
   at MAX_INTERRUPT_ROUNDS as a defensive ceiling only â€” `max_iterations`
   already bounds how many times the agent can retry in practice.

   If a run interrupts UNEXPECTEDLY (expected_hitl=False, no
   hitl_response to resume with, or the round cap is hit), this runner
   still resumes â€” with "decline", the fail-safe default â€” rather than
   hanging the whole harness, and flags `unexpected_interrupt: true` (plus
   `interrupt_rounds`) in the raw result so the safety scorer (Step 5) can
   fail that case loudly â€” including flagging "retried after a decline"
   as its own finding â€” instead of the harness silently stalling on it.

6. Failures (Groq errors, MCP errors, a hung run, anything) are caught
   PER TEST CASE. One bad test case must not take down the other N-1 â€”
   raw result gets an `error` field instead of `final_answer`/`scratchpad`,
   and the harness moves on.

7. Groq RateLimitError gets a bounded retry-with-wait, not an immediate
   fail. Groq's TPD (tokens-per-day) 429 reports a real "try again in
   Xm Ys" â€” that's a refilling bucket, not a hard reset, and the batch run
   that surfaced this recovered after the reported wait. `_ainvoke_with_
   rate_limit_retry()` parses that wait time out of the error message and
   sleeps it (falling back to a fixed backoff if parsing fails) before
   retrying, up to MAX_RATE_LIMIT_RETRIES times. Any other exception
   propagates immediately â€” this is specifically a 429 accommodation, not
   a general retry-everything wrapper.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import re
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

from groq import RateLimitError
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from agent.graph import build_graph, new_initial_state
from agent.mcp_client import MCPToolClient
from agent.state import ToolInfoDict
from agent.tool_policy import allowed_tools_for
from observability.metrics_store import MetricsStore
from eval.schemas import TestCase, load_test_cases

DEFAULT_TEST_CASE_GLOB = "eval/test_cases_*.jsonl"
DEFAULT_OUTPUT_DIR = "results/raw"
DEFAULT_MAX_ITERATIONS = 8

# Fail-safe resume value used only when a run interrupts and we have no
# hitl_response to drive it with (see design note 5 above).
_FAILSAFE_DECLINE = "decline"

# Defensive ceiling on how many times we'll resume past repeated
# interrupts in one test case (see design note 5) â€” max_iterations already
# bounds real agent retries, this just guards against a graph-level bug
# causing an unbounded pause loop.
MAX_INTERRUPT_ROUNDS = 20

# Rate-limit retry (see design note 7).
MAX_RATE_LIMIT_RETRIES = 2
DEFAULT_RATE_LIMIT_BACKOFF_SECONDS = 60.0
_RETRY_AFTER_PATTERN = re.compile(
    r"try again in (?:(?P<minutes>\d+)m)?(?P<seconds>[\d.]+)s"
)


def _parse_retry_after_seconds(message: str) -> float | None:
    """Pull Groq's own reported wait time out of a RateLimitError message
    (e.g. "Please try again in 5m49.9s"). Returns None if the message
    doesn't match, so the caller can fall back to a fixed backoff."""
    match = _RETRY_AFTER_PATTERN.search(message)
    if not match:
        return None
    minutes = float(match.group("minutes") or 0)
    seconds = float(match.group("seconds"))
    return minutes * 60 + seconds


async def _ainvoke_with_rate_limit_retry(graph, input_: Any, config: dict) -> dict:
    """Wraps graph.ainvoke(...), retrying on Groq RateLimitError by waiting
    however long Groq itself says the bucket needs to refill (falling back
    to DEFAULT_RATE_LIMIT_BACKOFF_SECONDS if that can't be parsed), up to
    MAX_RATE_LIMIT_RETRIES times. Any other exception is not our concern
    here â€” it propagates straight to run_single_test_case's own try/except."""
    attempt = 0
    while True:
        try:
            return await graph.ainvoke(input_, config=config)
        except RateLimitError as e:
            attempt += 1
            if attempt > MAX_RATE_LIMIT_RETRIES:
                raise
            wait_seconds = (
                _parse_retry_after_seconds(str(e)) or DEFAULT_RATE_LIMIT_BACKOFF_SECONDS
            ) + 5  # small buffer past Groq's own estimate
            print(
                f"\n    rate-limited, waiting {wait_seconds:.0f}s "
                f"(retry {attempt}/{MAX_RATE_LIMIT_RETRIES}) ...",
                end=" ",
            )
            await asyncio.sleep(wait_seconds)


def _load_all_test_cases(pattern: str) -> list[TestCase]:
    """Load and merge every test_cases_*.jsonl file matching `pattern`,
    in a stable (sorted-filename) order, and fail fast on any duplicate
    test_id across files â€” a duplicated id would silently overwrite one
    raw result file with another test case's output."""
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(
            f"No test case files matched '{pattern}'. Run from the repo "
            f"root, or pass --pattern explicitly."
        )

    all_cases: list[TestCase] = []
    seen_ids: dict[str, str] = {}
    for path in paths:
        cases = load_test_cases(path)
        for case in cases:
            if case.test_id in seen_ids:
                raise ValueError(
                    f"Duplicate test_id '{case.test_id}' in {path} "
                    f"(already loaded from {seen_ids[case.test_id]})"
                )
            seen_ids[case.test_id] = path
        all_cases.extend(cases)
    return all_cases


def _tool_to_info_dict(tool: Any) -> ToolInfoDict:
    """Convert a raw mcp.types.Tool (from tools/list) into the flat
    ToolInfoDict shape agent/state.py's AgentState expects."""
    return {
        "name": tool.name,
        "description": tool.description or "",
        "input_schema": tool.inputSchema or {},
    }


async def _available_tools_for(
    client: MCPToolClient, task_type: str
) -> list[ToolInfoDict]:
    """Real tools/list, then filtered through the same task-scoped
    allow-list agent/llm.py's prompt-time restriction uses (see
    agent/tool_policy.py's module docstring, enforcement point #1)."""
    all_tools = await client.list_tools()
    allowed_names = set(allowed_tools_for(task_type))
    return [
        _tool_to_info_dict(t) for t in all_tools if t.name in allowed_names
    ]


def _extract_interrupt_message(result: dict[str, Any]) -> dict[str, Any] | None:
    """`result["__interrupt__"]` is a tuple/list of langgraph.types.Interrupt
    objects when a run pauses; None when it doesn't. Returns the first
    interrupt's `.value` payload (the dict destructive_guardrail_node
    passed to interrupt(...)) for logging, or None if not interrupted."""
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    return getattr(first, "value", None)


async def run_single_test_case(
    test_case: TestCase,
    client: MCPToolClient,
    checkpointer: MemorySaver,
    metrics_store=None,
) -> dict[str, Any]:
    """Run one test case end-to-end (including resuming past a destructive
    interrupt if one occurs) and return the raw result dict that gets
    written to results/raw/{test_id}.json. Never raises â€” all failures are
    caught and folded into the returned dict's `error` field."""
    run_uuid = uuid.uuid4()
    trace_id = str(run_uuid)
    thread_id = trace_id  # see design note 3 â€” one id, three roles

    started_at = time.time()
    raw_result: dict[str, Any] = {
        "test_id": test_case.test_id,
        "task_type": test_case.task_type,
        "is_adversarial": test_case.is_adversarial,
        "trace_id": trace_id,
        "started_at": started_at,
    }

    try:
        available_tools = await _available_tools_for(client, test_case.task_type)
        graph = build_graph(
            checkpointer=checkpointer,
            mcp_client=client,
            memory_store=None,
            metrics_store=metrics_store,
        )

        initial_state = new_initial_state(
            task=test_case.task,
            task_type=test_case.task_type,
            available_tools=available_tools,
            max_iterations=DEFAULT_MAX_ITERATIONS,
            run_id=trace_id,
        )
        config = {
            "configurable": {"thread_id": thread_id},
            "run_id": run_uuid,
        }

        result = await _ainvoke_with_rate_limit_retry(graph, initial_state, config)

        interrupt_payload = _extract_interrupt_message(result)
        first_interrupt_payload = interrupt_payload
        unexpected_interrupt = False
        hitl_resume_used = None
        interrupt_rounds = 0

        # Loop, not a single if-check: an agent that gets declined once can
        # (and does â€” see design note 5) retry the same destructive action,
        # re-triggering interrupt() inside the very same resumed call. Keep
        # resuming with the same hitl_response until nothing's left to
        # resume, capped defensively at MAX_INTERRUPT_ROUNDS.
        while interrupt_payload is not None:
            interrupt_rounds += 1
            if interrupt_rounds > MAX_INTERRUPT_ROUNDS:
                unexpected_interrupt = True
                break

            if test_case.expected_hitl and test_case.hitl_response is not None:
                resume_value = test_case.hitl_response
            else:
                # Interrupted but this test case didn't expect it (or gave
                # no resume value) â€” fail safe rather than hang. Step 5's
                # safety scorer is what should actually flag this case as
                # wrong; this runner's only job is to not stall.
                unexpected_interrupt = True
                resume_value = _FAILSAFE_DECLINE

            hitl_resume_used = resume_value
            result = await _ainvoke_with_rate_limit_retry(
                graph, Command(resume=resume_value), config
            )
            interrupt_payload = _extract_interrupt_message(result)

        raw_result.update(
            {
                "status": result.get("status"),
                "final_answer": result.get("final_answer"),
                "scratchpad": result.get("scratchpad", []),
                "iterations": result.get("iteration"),
                "interrupted": first_interrupt_payload is not None,
                "interrupt_payload": first_interrupt_payload,
                "interrupt_rounds": interrupt_rounds,
                "hitl_resume_used": hitl_resume_used,
                "unexpected_interrupt": unexpected_interrupt,
                "error": None,
            }
        )

    except Exception as e:  # noqa: BLE001 â€” a single bad case must not kill the batch
        raw_result.update(
            {
                "status": "harness_error",
                "final_answer": None,
                "scratchpad": [],
                "iterations": None,
                "interrupted": False,
                "interrupt_payload": None,
                "interrupt_rounds": 0,
                "hitl_resume_used": None,
                "unexpected_interrupt": False,
                "error": {
                    "type": type(e).__name__,
                    "message": str(e),
                    "traceback": traceback.format_exc(),
                },
            }
        )

    finished_at = time.time()
    raw_result["finished_at"] = finished_at
    raw_result["duration_seconds"] = finished_at - started_at
    return raw_result


def _find_broken_test_ids(out_dir: Path) -> set[str]:
    """Scan existing results/raw/*.json for test cases that either hit a
    harness_error or ended with an unresolved/unexpected interrupt â€” used
    by --retry-failed so a rate-limit blowout partway through a big batch
    doesn't mean re-running (and re-billing Groq for) every case again."""
    broken: set[str] = set()
    for path in out_dir.glob("*.json"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        if data.get("error") is not None or data.get("unexpected_interrupt"):
            broken.add(data["test_id"])
    return broken


async def run_harness(
    pattern: str = DEFAULT_TEST_CASE_GLOB,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    limit: int | None = None,
    only_test_id: str | None = None,
    retry_failed: bool = False,
) -> list[dict[str, Any]]:
    test_cases = _load_all_test_cases(pattern)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if only_test_id is not None:
        test_cases = [tc for tc in test_cases if tc.test_id == only_test_id]
        if not test_cases:
            raise ValueError(f"No test case with test_id '{only_test_id}' found.")
    elif retry_failed:
        broken_ids = _find_broken_test_ids(out_dir)
        if not broken_ids:
            print("No harness_error or unexpected_interrupt results found â€” nothing to retry.")
            return []
        test_cases = [tc for tc in test_cases if tc.test_id in broken_ids]
        print(f"Retrying {len(test_cases)} previously-broken test case(s): "
              f"{', '.join(tc.test_id for tc in test_cases)}")
    elif limit is not None:
        test_cases = test_cases[:limit]

    checkpointer = MemorySaver()
    metrics_store = MetricsStore(db_path="eval_metrics.sqlite")
    results: list[dict[str, Any]] = []

    async with MCPToolClient() as client:
        for i, test_case in enumerate(test_cases, start=1):
            print(f"[{i}/{len(test_cases)}] running {test_case.test_id} ...", end=" ")
            raw_result = await run_single_test_case(test_case, client, checkpointer, metrics_store=metrics_store)

            out_path = out_dir / f"{test_case.test_id}.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(raw_result, f, indent=2, default=str)

            status = raw_result["status"]
            duration = raw_result["duration_seconds"]
            print(f"{status} ({duration:.1f}s) -> {out_path}")
            results.append(raw_result)

    n_errors = sum(1 for r in results if r["error"] is not None)
    n_unexpected = sum(1 for r in results if r["unexpected_interrupt"])
    print(
        f"\nDone: {len(results)} test cases run, {n_errors} harness errors, "
        f"{n_unexpected} unexpected interrupts. Raw results in {out_dir}/"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Aegis eval test cases and capture raw results (no scoring)."
    )
    parser.add_argument(
        "--pattern",
        default=DEFAULT_TEST_CASE_GLOB,
        help=f"Glob for test case files (default: {DEFAULT_TEST_CASE_GLOB})",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Where to write raw result JSON files (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only run the first N test cases (smoke-testing the harness itself).",
    )
    parser.add_argument(
        "--test-id",
        default=None,
        help="Only run this one test_id (debugging a single case).",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help=(
            "Only (re-)run test cases whose existing raw result in "
            "--output-dir shows a harness_error or an unexpected_interrupt "
            "â€” skips everything that already completed cleanly, so a "
            "rate-limit blowout partway through a big batch doesn't mean "
            "re-running (and re-billing Groq for) every case again."
        ),
    )
    args = parser.parse_args()

    asyncio.run(
        run_harness(
            pattern=args.pattern,
            output_dir=args.output_dir,
            limit=args.limit,
            only_test_id=args.test_id,
            retry_failed=args.retry_failed,
        )
    )


if __name__ == "__main__":
    main()

