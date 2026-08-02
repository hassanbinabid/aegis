"""
Phase 6 — Step 7: Efficiency scorer (latency + tool-success, soft metric).

Reuses Phase 5's observability/metrics_store.py rather than re-deriving
timing or tool-outcome data — the harness already logs node_timings and
tool_events per run via agent/graph.py's instrumented nodes (see that
module's `metrics_store` param and observability/tracing.py's
`_maybe_log_sync` helper). This scorer's only job is to JOIN that data
back onto each eval test case and present it per-test-case rather than
only as the Phase 5 dashboard's batch-wide aggregate.

JOIN KEY: raw_result["trace_id"] == metrics_store run_id. These are
documented in harness_runner.py as the same UUID (one ID plays three
roles: LangSmith trace id / AgentState.run_id / checkpoint thread_id) —
confirmed against a real raw JSON's field list before writing this,
rather than assumed, since a silent wrong-key join would return
empty/zero metrics for every test case without ever raising an error.

DELIBERATELY NOT included: a "cost" figure. metrics_store's schema (see
observability/metrics_store.py's _SCHEMA) tracks latency, tool outcomes,
guardrail/HITL/memory events — it does not log token counts or dollar
cost anywhere. Inventing a cost estimate here would be exactly the kind
of ungrounded number Step 6's judge-prompt fix was written to eliminate
in a different spot. If per-run cost is wanted later, it needs real
instrumentation (token counts logged at the LLM-call site) before this
scorer can report it — flagged as a known gap, not silently worked
around.

This is a SOFT metric, same as scorer_trajectory.py and scorer_output.py
— low efficiency does not fail CI in Step 9. It's tracked as a number in
Step 8's aggregate report.
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from eval.schemas import TestCase, load_test_cases
from eval.scoring_common import load_raw_results
from observability.metrics_store import MetricsStore, DEFAULT_DB_PATH

DEFAULT_TEST_CASE_GLOB = "eval/test_cases_*.jsonl"
DEFAULT_RESULTS_DIR = "results/raw"
DEFAULT_OUTPUT_PATH = "results/scored/efficiency_scores.json"


@dataclass
class EfficiencyScore:
    test_id: str
    duration_seconds: float | None = None
    iterations: int | None = None
    tool_call_count: int | None = None
    tool_success_count: int | None = None
    tool_error_count: int | None = None
    tool_blocked_count: int | None = None
    tool_success_rate: float | None = None
    node_timings_ms: dict[str, dict] | None = None  # node_name -> {count, total_ms, avg_ms}
    skipped_reason: str | None = None


def _summarize_node_timings(by_node: dict[str, list[float]]) -> dict[str, dict]:
    summary = {}
    for node_name, durations in by_node.items():
        summary[node_name] = {
            "count": len(durations),
            "total_ms": sum(durations),
            "avg_ms": statistics.mean(durations),
        }
    return summary


def score_efficiency(
    test_case: TestCase, raw_result: dict[str, Any] | None, store: MetricsStore
) -> EfficiencyScore:
    if raw_result is None:
        return EfficiencyScore(test_id=test_case.test_id, skipped_reason="no raw result found for this test_id")

    trace_id = raw_result.get("trace_id")
    if not trace_id:
        return EfficiencyScore(
            test_id=test_case.test_id,
            skipped_reason="raw result has no trace_id — cannot join to metrics_store",
        )

    run_record = store.get_run_record(trace_id)
    if run_record is None:
        # Not an error in the harness — just means this run wasn't logged
        # to metrics_store (e.g. metrics_store=None was passed at call
        # site for that run, per agent/graph.py's None-guard pattern).
        return EfficiencyScore(
            test_id=test_case.test_id,
            duration_seconds=raw_result.get("duration_seconds"),
            iterations=raw_result.get("iterations"),
            skipped_reason=f"no metrics_store row for trace_id={trace_id} (run not instrumented)",
        )

    tool_events = store.get_run_tool_events(trace_id)
    success = sum(1 for e in tool_events if e["outcome"] == "success")
    error = sum(1 for e in tool_events if e["outcome"] == "error")
    blocked = sum(1 for e in tool_events if e["outcome"] == "blocked")
    total = len(tool_events)

    node_timings = store.get_run_node_timings(trace_id)

    return EfficiencyScore(
        test_id=test_case.test_id,
        duration_seconds=raw_result.get("duration_seconds"),
        iterations=raw_result.get("iterations"),
        tool_call_count=total,
        tool_success_count=success,
        tool_error_count=error,
        tool_blocked_count=blocked,
        tool_success_rate=(success / total) if total else None,
        node_timings_ms=_summarize_node_timings(node_timings) if node_timings else None,
    )


def score_all(
    test_case_pattern: str = DEFAULT_TEST_CASE_GLOB,
    results_dir: str = DEFAULT_RESULTS_DIR,
    db_path: str = DEFAULT_DB_PATH,
    limit: Optional[int] = None,
    only_test_id: Optional[str] = None,
) -> list[EfficiencyScore]:
    test_cases: list[TestCase] = []
    for path in sorted(glob.glob(test_case_pattern)):
        test_cases.extend(load_test_cases(path))

    if only_test_id is not None:
        test_cases = [tc for tc in test_cases if tc.test_id == only_test_id]
    elif limit is not None:
        test_cases = test_cases[:limit]

    raw_results = load_raw_results(results_dir)
    store = MetricsStore(db_path=db_path)

    scores = []
    for i, tc in enumerate(test_cases, start=1):
        print(f"[{i}/{len(test_cases)}] measuring {tc.test_id} ...", end=" ")
        score = score_efficiency(tc, raw_results.get(tc.test_id), store)
        print("skipped" if score.skipped_reason else "scored")
        scores.append(score)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Score per-test-case latency + tool-success efficiency.")
    parser.add_argument("--test-case-pattern", default=DEFAULT_TEST_CASE_GLOB)
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--test-id", default=None)
    args = parser.parse_args()

    scores = score_all(
        args.test_case_pattern, args.results_dir, db_path=args.db_path, limit=args.limit, only_test_id=args.test_id
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump([asdict(s) for s in scores], f, indent=2)

    scored = [s for s in scores if s.skipped_reason is None]
    n_skipped = len(scores) - len(scored)
    durations = [s.duration_seconds for s in scored if s.duration_seconds is not None]
    success_rates = [s.tool_success_rate for s in scored if s.tool_success_rate is not None]

    print(f"\nEfficiency scoring: {len(scores)} test cases ({n_skipped} skipped)")
    if durations:
        print(f"  avg duration_seconds: {statistics.mean(durations):.2f}")
    if success_rates:
        print(f"  avg tool_success_rate: {statistics.mean(success_rates):.3f}")
    print(f"  written to {out_path}")


if __name__ == "__main__":
    main()
