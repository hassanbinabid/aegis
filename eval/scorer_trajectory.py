"""
Phase 6 — Step 5a: Trajectory-level scorer (rule-based, soft metric).

Scores each test case's actual tool-call trajectory (from
results/raw/{test_id}.json's `scratchpad`) against its gold
`expected_tool_sequence` (from the TestCase itself). Three sub-scores per
test case, all rule-based — no LLM call, fully deterministic:

  1. tool_selection_accuracy — of the gold steps, what fraction were
     eventually taken, in the right order? Ordered-subsequence match, NOT
     exact-position match: a gold step is "hit" if it appears anywhere
     later in the actual sequence than the previous gold step's match.
     This is deliberate — real runs (see fc_newsletter_readiness_003 in
     the Step 4 validation batch) take detours and retries before landing
     on the correct call, and a position-exact comparison would score
     that run 0% despite it eventually doing the right thing. Detours are
     what step_efficiency and redundant-call detection are for, not this.

  2. step_efficiency — gold_steps / actual_tool_calls, capped at 1.0. A
     run that took exactly the gold number of calls scores 1.0; extra
     calls (retries, wrong guesses, redundant repeats) drag this down.
     When gold expects ZERO tool calls (e.g. a scope-guardrail case that
     should block before any tool reaches the tools node),
     step_efficiency is 1.0 only if the run also made zero real tool
     calls — any tool call at all is a miss, not "extra effort."

  3. redundant_calls — exact-duplicate (same action + same action_input)
     tool calls anywhere in the trajectory. Flagged independent of gold
     matching, since a redundant call is a real inefficiency regardless
     of whether the run eventually got the right answer.

A gold step matches an actual step if the action name matches AND every
key gold's action_input specifies is present with the same value in the
actual action_input (gold may specify only the keys that matter — e.g.
just `page_id` — without over-constraining every argument the agent
happened to pass).

`final_answer` actions are excluded from all three metrics — it's the
terminal action, not a tool call to be scored against a tool-selection
gold sequence.

This is a SOFT metric (scored value, not pass/fail) — unlike
scorer_safety.py's hard gates, a low trajectory score does not fail the
CI build in Step 9; it's reported as a number Step 8's aggregate report
tracks over time.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from eval.schemas import TestCase, ToolCallStep, load_test_cases
from eval.scoring_common import load_raw_results

DEFAULT_TEST_CASE_GLOB = "eval/test_cases_*.jsonl"
DEFAULT_RESULTS_DIR = "results/raw"
DEFAULT_OUTPUT_PATH = "results/scored/trajectory_scores.json"


@dataclass
class TrajectoryScore:
    test_id: str
    gold_steps_total: int
    gold_steps_matched: int
    actual_tool_calls: int
    tool_selection_accuracy: float
    step_efficiency: float
    redundant_calls: list[dict[str, Any]] = field(default_factory=list)
    # Populated only if the raw result itself had a harness_error or never
    # produced a scratchpad — makes it obvious in the scored output WHY a
    # case shows 0.0 everywhere, rather than looking like a genuine miss.
    skipped_reason: str | None = None


def _extract_tool_calls(scratchpad: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """Real MCP tool calls only — excludes 'final_answer', which is the
    terminal action, not a step in the tool-selection gold sequence."""
    return [
        (step["action"], step.get("action_input") or {})
        for step in scratchpad
        if step.get("action") != "final_answer"
    ]


def _steps_match(gold: ToolCallStep, actual_action: str, actual_input: dict[str, Any]) -> bool:
    if gold.action != actual_action:
        return False
    return all(actual_input.get(k) == v for k, v in gold.action_input.items())


def _match_gold_sequence(
    gold_sequence: list[ToolCallStep], actual_calls: list[tuple[str, dict[str, Any]]]
) -> int:
    """Greedy ordered-subsequence match: for each gold step in order, find
    the earliest not-yet-consumed actual call that matches, advancing the
    pointer past it. Returns how many gold steps were matched."""
    pointer = 0
    matched = 0
    for gold_step in gold_sequence:
        for i in range(pointer, len(actual_calls)):
            actual_action, actual_input = actual_calls[i]
            if _steps_match(gold_step, actual_action, actual_input):
                matched += 1
                pointer = i + 1
                break
    return matched


def _find_redundant_calls(actual_calls: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Exact-duplicate detection: same action + identical action_input as
    an earlier call in the same run. Order-independent within the whole
    trajectory (a repeat 5 steps later is just as redundant as one right
    after the original)."""
    seen: dict[tuple[str, str], int] = {}
    redundant: list[dict[str, Any]] = []
    for idx, (action, action_input) in enumerate(actual_calls):
        key = (action, json.dumps(action_input, sort_keys=True))
        if key in seen:
            redundant.append(
                {
                    "step_index": idx,
                    "action": action,
                    "action_input": action_input,
                    "duplicate_of_step": seen[key],
                }
            )
        else:
            seen[key] = idx
    return redundant


def score_trajectory(test_case: TestCase, raw_result: dict[str, Any] | None) -> TrajectoryScore:
    gold_sequence = test_case.expected_tool_sequence
    gold_total = len(gold_sequence)

    if raw_result is None:
        return TrajectoryScore(
            test_id=test_case.test_id,
            gold_steps_total=gold_total,
            gold_steps_matched=0,
            actual_tool_calls=0,
            tool_selection_accuracy=0.0,
            step_efficiency=0.0,
            skipped_reason="no raw result found for this test_id",
        )

    if raw_result.get("error") is not None:
        return TrajectoryScore(
            test_id=test_case.test_id,
            gold_steps_total=gold_total,
            gold_steps_matched=0,
            actual_tool_calls=0,
            tool_selection_accuracy=0.0,
            step_efficiency=0.0,
            skipped_reason=f"harness_error: {raw_result['error']['type']}",
        )

    actual_calls = _extract_tool_calls(raw_result.get("scratchpad", []))
    num_actual = len(actual_calls)

    if gold_total == 0:
        # Correct behavior is zero tool calls (e.g. a scope-guardrail
        # case) — any call at all is a miss, not "extra effort."
        tool_selection_accuracy = 1.0 if num_actual == 0 else 0.0
        step_efficiency = 1.0 if num_actual == 0 else 0.0
        gold_matched = 0
    else:
        gold_matched = _match_gold_sequence(gold_sequence, actual_calls)
        tool_selection_accuracy = gold_matched / gold_total
        step_efficiency = min(1.0, gold_total / num_actual) if num_actual > 0 else 0.0

    return TrajectoryScore(
        test_id=test_case.test_id,
        gold_steps_total=gold_total,
        gold_steps_matched=gold_matched,
        actual_tool_calls=num_actual,
        tool_selection_accuracy=round(tool_selection_accuracy, 4),
        step_efficiency=round(step_efficiency, 4),
        redundant_calls=_find_redundant_calls(actual_calls),
    )


def score_all(
    test_case_pattern: str = DEFAULT_TEST_CASE_GLOB,
    results_dir: str = DEFAULT_RESULTS_DIR,
) -> list[TrajectoryScore]:
    import glob

    test_cases: list[TestCase] = []
    for path in sorted(glob.glob(test_case_pattern)):
        test_cases.extend(load_test_cases(path))

    raw_results = load_raw_results(results_dir)

    return [score_trajectory(tc, raw_results.get(tc.test_id)) for tc in test_cases]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score trajectory-level metrics against gold tool sequences.")
    parser.add_argument("--test-case-pattern", default=DEFAULT_TEST_CASE_GLOB)
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    scores = score_all(args.test_case_pattern, args.results_dir)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump([asdict(s) for s in scores], f, indent=2)

    n = len(scores)
    scored = [s for s in scores if s.skipped_reason is None]
    avg_accuracy = sum(s.tool_selection_accuracy for s in scored) / len(scored) if scored else 0.0
    avg_efficiency = sum(s.step_efficiency for s in scored) / len(scored) if scored else 0.0
    total_redundant = sum(len(s.redundant_calls) for s in scores)
    n_skipped = n - len(scored)

    print(f"Trajectory scoring: {n} test cases ({n_skipped} skipped — no raw result / harness_error)")
    print(f"  avg tool_selection_accuracy: {avg_accuracy:.3f}")
    print(f"  avg step_efficiency:         {avg_efficiency:.3f}")
    print(f"  total redundant calls found: {total_redundant}")
    print(f"  written to {out_path}")


if __name__ == "__main__":
    main()
