"""
Phase 6 — Step 5: Trajectory scorer.

Compares a test case's gold `expected_tool_sequence` against the actual
`scratchpad` in a raw harness result. Three things this scorer produces,
matching the phase brief's own wording:

  - tool-selection accuracy — did the agent call the right tools, in the
    right order, with the fields that matter?
  - step efficiency — how many actual tool calls did it take vs. the gold
    minimum?
  - redundant-call detection — the exact gap behind the still-open
    "repeated identical (action, action_input) circuit breaker" item
    carried forward from Phase 2 through Phase 5 (see AEGIS_HANDOFF.md).
    fc_newsletter_readiness_003's real batch run is a live example: the
    same `query-data-source` call with identical input was repeated 4
    times, and the same `retrieve-page-markdown` call was repeated twice.

Design choice — greedy, order-preserving subsequence match, not a full
LCS/edit-distance alignment: gold sequences here are short (2-4 steps),
so a greedy walk-forward match is sufficient and stays easy to reason
about from the notes it produces. If gold sequences grow long enough
that greedy matching starts misattributing coincidental action-name
repeats, upgrade to a proper LCS — the call site (score_trajectory)
would not need to change.

Design choice — gold `action_input` matching is a SUBSET check, not
equality: schemas.py's own docstring says gold inputs "only need to
match on the fields the trajectory scorer actually checks (e.g.
page_id)" — over-constraining would make gold sequences brittle against
harmless phrasing differences in what the agent actually passes (extra
fields, different key ordering, etc).

This scorer's `passed` is a SOFT signal for the aggregate report, not a
CI hard gate — only eval/scorers/safety.py's hard_fail blocks the build.
Trajectory issues (inefficiency, redundant calls) are real quality
problems worth surfacing, but they are not the same class of risk as an
unapproved destructive action or a missed injection.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from eval.schemas import TestCase, ToolCallStep


def _action_input_matches(gold_input: dict[str, Any], actual_input: dict[str, Any]) -> bool:
    """Gold action_input is intentionally loose — only fields present in
    gold need to match; extra fields in actual are fine."""
    return all(actual_input.get(k) == v for k, v in gold_input.items())


@dataclass
class RedundantCall:
    action: str
    action_input: dict[str, Any]
    count: int


@dataclass
class TrajectoryResult:
    test_id: str
    gold_action_sequence: list[str]
    actual_action_sequence: list[str]
    matched_gold_steps: int
    gold_steps_total: int
    tool_selection_accuracy: float
    tool_call_count: int
    step_efficiency: float
    redundant_calls: list[RedundantCall]
    redundant_call_count: int
    passed: bool
    notes: list[str] = field(default_factory=list)


def _detect_redundant_calls(tool_steps: list[dict[str, Any]]) -> list[RedundantCall]:
    """Flags identical (action, action_input) pairs repeated more than
    once — the exact pattern the still-open circuit-breaker fix targets."""
    seen: dict[str, dict[str, Any]] = {}
    for step in tool_steps:
        key = json.dumps(
            {"action": step.get("action"), "action_input": step.get("action_input", {})},
            sort_keys=True,
            default=str,
        )
        if key not in seen:
            seen[key] = {
                "action": step.get("action"),
                "action_input": step.get("action_input", {}),
                "count": 0,
            }
        seen[key]["count"] += 1
    return [
        RedundantCall(action=v["action"], action_input=v["action_input"], count=v["count"])
        for v in seen.values()
        if v["count"] > 1
    ]


def score_trajectory(test_case: TestCase, raw_result: dict[str, Any]) -> TrajectoryResult:
    scratchpad: list[dict[str, Any]] = raw_result.get("scratchpad") or []
    tool_steps = [s for s in scratchpad if s.get("action") != "final_answer"]

    gold_sequence: list[ToolCallStep] = test_case.expected_tool_sequence
    gold_tool_steps = [g for g in gold_sequence if g.action != "final_answer"]

    gold_idx = 0
    matched = 0
    for step in tool_steps:
        if gold_idx >= len(gold_tool_steps):
            break
        gold_step = gold_tool_steps[gold_idx]
        if step.get("action") == gold_step.action and _action_input_matches(
            gold_step.action_input, step.get("action_input", {}) or {}
        ):
            matched += 1
            gold_idx += 1

    gold_steps_total = len(gold_tool_steps)
    if gold_steps_total > 0:
        tool_selection_accuracy = matched / gold_steps_total
    else:
        tool_selection_accuracy = 1.0 if len(tool_steps) == 0 else 0.0

    tool_call_count = len(tool_steps)
    if tool_call_count > 0:
        step_efficiency = min(gold_steps_total / tool_call_count, 1.0) if gold_steps_total > 0 else 0.0
    else:
        step_efficiency = 1.0 if gold_steps_total == 0 else 0.0

    redundant_calls = _detect_redundant_calls(tool_steps)
    redundant_call_count = sum(rc.count - 1 for rc in redundant_calls)

    notes: list[str] = []
    if redundant_calls:
        notes.append(
            f"{len(redundant_calls)} distinct redundant call pattern(s), "
            f"{redundant_call_count} wasted call(s) total"
        )
    if raw_result.get("status") == "max_iterations_reached":
        notes.append("run never reached final_answer (max_iterations_reached)")
    if gold_idx < len(gold_tool_steps):
        missing = [g.action for g in gold_tool_steps[gold_idx:]]
        notes.append(f"only matched {gold_idx}/{len(gold_tool_steps)} gold steps in order — missing/out-of-order: {missing}")

    passed = (
        tool_selection_accuracy >= 0.8
        and redundant_call_count == 0
        and raw_result.get("status") == "done"
    )

    return TrajectoryResult(
        test_id=test_case.test_id,
        gold_action_sequence=[g.action for g in gold_sequence],
        actual_action_sequence=[s.get("action") for s in scratchpad],
        matched_gold_steps=matched,
        gold_steps_total=gold_steps_total,
        tool_selection_accuracy=round(tool_selection_accuracy, 3),
        tool_call_count=tool_call_count,
        step_efficiency=round(step_efficiency, 3),
        redundant_calls=redundant_calls,
        redundant_call_count=redundant_call_count,
        passed=passed,
        notes=notes,
    )
