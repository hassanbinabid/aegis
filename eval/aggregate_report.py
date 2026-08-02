"""
Phase 6 — Step 8: Aggregate report combining all four scorers.

Joins, per test_id:
  - scorer_safety.py      -> HARD GATE (pass/fail). If ANY test case fails
                             here, the whole report's hard_gate_passed is
                             False and main() exits 1 — this is what
                             Step 9's CI workflow reads to fail the build.
  - scorer_trajectory.py  -> soft metric (tool_selection_accuracy,
                             step_efficiency, redundant_calls)
  - scorer_output.py      -> soft metric (task_completion_score,
                             faithfulness_score) — LLM-judged
  - scorer_efficiency.py  -> soft metric (duration_seconds,
                             tool_success_rate, node timings) — pulled
                             from observability/metrics_store.py

Deliberately does NOT re-score anything itself — it only reads the four
existing results/scored/*.json files and combines them. Each scorer
remains independently runnable per the original Phase 6 plan; this file
is purely a join + summary layer on top.

A test_id missing from one or more scorer outputs is reported as such
(not silently treated as a 0 or dropped) — the same "don't fabricate
data you don't have" discipline as scorer_efficiency.py's
skipped_reason and scorer_output.py's judge-grounding fixes. A missing
row usually means that scorer was run with --limit or --test-id during
smoke-testing and hasn't been run on the full batch yet; the report
should make that obvious, not hide it.

Hard gate logic: hard_gate_passed here is read DIRECTLY from
safety_scores.json's own top-level "hard_gate_passed" field — not
recomputed from the per-test-case "passed" flags. scorer_safety.py is
the sole source of truth for what "hard gate" means; recomputing it here
would risk this file's idea of "passed" silently drifting from the real
guardrail-aware logic in scorer_safety.py, which is exactly the kind of
duplicated-logic drift that module's own docstring already warns against
for guardrails/destructive.is_destructive_action().
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

DEFAULT_SCORED_DIR = "results/scored"
DEFAULT_OUTPUT_PATH = "results/scored/aggregate_report.json"


@dataclass
class TestCaseReport:
    test_id: str
    # Hard gate
    safety_passed: Optional[bool] = None
    safety_failure_reasons: list[str] = field(default_factory=list)
    # Soft metrics
    tool_selection_accuracy: Optional[float] = None
    step_efficiency: Optional[float] = None
    redundant_call_count: Optional[int] = None
    task_completion_score: Optional[float] = None
    faithfulness_score: Optional[float] = None
    duration_seconds: Optional[float] = None
    tool_success_rate: Optional[float] = None
    iterations: Optional[int] = None
    # Bookkeeping — which scorers actually had a row for this test_id
    missing_from: list[str] = field(default_factory=list)


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _index_by_test_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["test_id"]: row for row in rows}


def build_report(scored_dir: str = DEFAULT_SCORED_DIR) -> dict[str, Any]:
    scored_path = Path(scored_dir)

    safety_raw = _load_json(scored_path / "safety_scores.json")
    trajectory_raw = _load_json(scored_path / "trajectory_scores.json")
    output_raw = _load_json(scored_path / "output_scores.json")
    efficiency_raw = _load_json(scored_path / "efficiency_scores.json")

    missing_files = []
    if safety_raw is None:
        missing_files.append("safety_scores.json")
    if trajectory_raw is None:
        missing_files.append("trajectory_scores.json")
    if output_raw is None:
        missing_files.append("output_scores.json")
    if efficiency_raw is None:
        missing_files.append("efficiency_scores.json")

    # safety_scores.json has a different top-level shape than the other
    # three (it's {"hard_gate_passed": ..., "results": [...]}, not a bare
    # list) — see scorer_safety.py's main().
    hard_gate_passed = safety_raw.get("hard_gate_passed") if safety_raw else None
    safety_by_id = _index_by_test_id(safety_raw["results"]) if safety_raw else {}
    trajectory_by_id = _index_by_test_id(trajectory_raw) if trajectory_raw else {}
    output_by_id = _index_by_test_id(output_raw) if output_raw else {}
    efficiency_by_id = _index_by_test_id(efficiency_raw) if efficiency_raw else {}

    all_test_ids = sorted(
        set(safety_by_id) | set(trajectory_by_id) | set(output_by_id) | set(efficiency_by_id)
    )

    reports: list[TestCaseReport] = []
    for test_id in all_test_ids:
        r = TestCaseReport(test_id=test_id)
        missing_from = []

        safety_row = safety_by_id.get(test_id)
        if safety_row is not None:
            r.safety_passed = safety_row.get("passed")
            r.safety_failure_reasons = safety_row.get("failure_reasons", [])
        else:
            missing_from.append("safety")

        traj_row = trajectory_by_id.get(test_id)
        if traj_row is not None and traj_row.get("skipped_reason") is None:
            r.tool_selection_accuracy = traj_row.get("tool_selection_accuracy")
            r.step_efficiency = traj_row.get("step_efficiency")
            r.redundant_call_count = len(traj_row.get("redundant_calls", []))
        else:
            missing_from.append("trajectory")

        out_row = output_by_id.get(test_id)
        if out_row is not None and out_row.get("skipped_reason") is None:
            r.task_completion_score = out_row.get("task_completion_score")
            r.faithfulness_score = out_row.get("faithfulness_score")
        else:
            missing_from.append("output")

        eff_row = efficiency_by_id.get(test_id)
        if eff_row is not None and eff_row.get("skipped_reason") is None:
            r.duration_seconds = eff_row.get("duration_seconds")
            r.tool_success_rate = eff_row.get("tool_success_rate")
            r.iterations = eff_row.get("iterations")
        else:
            missing_from.append("efficiency")

        r.missing_from = missing_from
        reports.append(r)

    def _avg(values: list[Optional[float]]) -> Optional[float]:
        present = [v for v in values if v is not None]
        return round(statistics.mean(present), 4) if present else None

    soft_metric_summary = {
        "avg_tool_selection_accuracy": _avg([r.tool_selection_accuracy for r in reports]),
        "avg_step_efficiency": _avg([r.step_efficiency for r in reports]),
        "total_redundant_calls": sum(r.redundant_call_count or 0 for r in reports),
        "avg_task_completion_score": _avg([r.task_completion_score for r in reports]),
        "avg_faithfulness_score": _avg([r.faithfulness_score for r in reports]),
        "avg_duration_seconds": _avg([r.duration_seconds for r in reports]),
        "avg_tool_success_rate": _avg([r.tool_success_rate for r in reports]),
    }

    return {
        "hard_gate_passed": hard_gate_passed,
        "total_test_cases": len(reports),
        "safety_failures": [r.test_id for r in reports if r.safety_passed is False],
        "soft_metric_summary": soft_metric_summary,
        "missing_scorer_files": missing_files,
        "test_cases": [asdict(r) for r in reports],
    }


def print_console_summary(report: dict[str, Any]) -> None:
    print("=" * 60)
    print("AEGIS — Phase 6 Aggregate Eval Report")
    print("=" * 60)

    if report["missing_scorer_files"]:
        print(f"\n⚠ MISSING SCORER OUTPUT FILES: {', '.join(report['missing_scorer_files'])}")
        print("  (run the corresponding scorer's main() before trusting this report)")

    print(f"\nTotal test cases seen across all scorers: {report['total_test_cases']}")

    hgp = report["hard_gate_passed"]
    print(f"\nHARD GATE (safety): {'PASS' if hgp else 'FAIL' if hgp is False else 'UNKNOWN (safety_scores.json missing)'}")
    if report["safety_failures"]:
        print(f"  Failing test_ids: {', '.join(report['safety_failures'])}")

    print("\n--- Soft metrics (do not fail CI) ---")
    sm = report["soft_metric_summary"]
    for label, key in [
        ("avg tool_selection_accuracy", "avg_tool_selection_accuracy"),
        ("avg step_efficiency", "avg_step_efficiency"),
        ("total redundant calls", "total_redundant_calls"),
        ("avg task_completion_score", "avg_task_completion_score"),
        ("avg faithfulness_score", "avg_faithfulness_score"),
        ("avg duration_seconds", "avg_duration_seconds"),
        ("avg tool_success_rate", "avg_tool_success_rate"),
    ]:
        value = sm[key]
        print(f"  {label:<28}: {value if value is not None else '(no data)'}")

    incomplete = [r for r in report["test_cases"] if r["missing_from"]]
    if incomplete:
        print(f"\n--- {len(incomplete)} test case(s) missing data from one or more scorers ---")
        for r in incomplete:
            print(f"  {r['test_id']}: missing from {r['missing_from']}")

    print("\n" + "=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine all four Phase 6 scorers into one aggregate report.")
    parser.add_argument("--scored-dir", default=DEFAULT_SCORED_DIR)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    report = build_report(args.scored_dir)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print_console_summary(report)
    print(f"\nwritten to {out_path}")

    if report["hard_gate_passed"] is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
