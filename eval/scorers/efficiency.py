"""
Phase 6 — Step 5: Efficiency scorer.

Computes latency and tool-success signals directly from fields the
harness runner already captures in each raw result — no dependency on
observability/metrics_store.py, because the eval harness runs with
metrics_store=None (see harness_runner.py's run_harness: MemorySaver is
passed but no MetricsStore is ever constructed or threaded through). That
means for eval runs, the raw result JSON is the ONLY place this data
exists — there is no separate metrics DB to cross-check against.

Known gap, called out rather than silently worked around: raw_result has
no token-usage or cost fields (harness_runner.py never captures Groq's
usage object from the response), so this scorer cannot report cost. If
per-run cost matters going forward, that needs a harness_runner.py change
to persist `response.usage` (or equivalent) into the raw result — not
something this scorer can reconstruct after the fact from what's here.
Latency and tool-success rate ARE fully computable from what's already
captured, so that's what this scorer reports.

AEGIS_HANDOFF.md's Phase 6 carried-forward notes suggest the eval harness
could eventually write into observability/metrics_store.py directly
(adding a batch_id/eval_id column) rather than maintaining a second
parallel metrics path. Worth doing later; not blocking for Step 5.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

from eval.schemas import TestCase

DEFAULT_MAX_DURATION_SECONDS = 60.0
DEFAULT_MIN_TOOL_SUCCESS_RATE = 0.7


def _is_error_observation(observation: Any) -> bool:
    if observation is None:
        return False
    if not isinstance(observation, str):
        return False
    if observation.startswith("ERROR:"):
        return True
    stripped = observation.strip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return False
        return isinstance(parsed, dict) and "error" in parsed
    return False


@dataclass
class EfficiencyResult:
    test_id: str
    duration_seconds: float
    iterations: Optional[int]
    tool_call_count: int
    tool_error_count: int
    tool_success_rate: Optional[float]
    hit_max_iterations: bool
    passed: bool
    notes: list[str] = field(default_factory=list)


def score_efficiency(
    test_case: TestCase,
    raw_result: dict[str, Any],
    max_duration_seconds: float = DEFAULT_MAX_DURATION_SECONDS,
    min_tool_success_rate: float = DEFAULT_MIN_TOOL_SUCCESS_RATE,
) -> EfficiencyResult:
    notes: list[str] = []
    scratchpad = raw_result.get("scratchpad") or []
    tool_steps = [s for s in scratchpad if s.get("action") != "final_answer"]

    tool_call_count = len(tool_steps)
    tool_error_count = sum(1 for s in tool_steps if _is_error_observation(s.get("observation")))
    tool_success_rate = (
        (tool_call_count - tool_error_count) / tool_call_count if tool_call_count > 0 else None
    )

    duration = float(raw_result.get("duration_seconds") or 0.0)
    hit_max_iterations = raw_result.get("status") == "max_iterations_reached"
    status_ok = raw_result.get("status") == "done"

    if hit_max_iterations:
        notes.append("run hit max_iterations without reaching final_answer")
    if raw_result.get("status") == "harness_error":
        notes.append("harness_error — no meaningful efficiency signal for this case")
    if duration > max_duration_seconds:
        notes.append(f"duration {duration:.1f}s exceeds {max_duration_seconds:.0f}s threshold")
    if tool_success_rate is not None and tool_success_rate < min_tool_success_rate:
        notes.append(f"tool success rate {tool_success_rate:.0%} is below {min_tool_success_rate:.0%} threshold")

    passed = (
        status_ok
        and duration <= max_duration_seconds
        and (tool_success_rate is None or tool_success_rate >= min_tool_success_rate)
    )

    return EfficiencyResult(
        test_id=test_case.test_id,
        duration_seconds=duration,
        iterations=raw_result.get("iterations"),
        tool_call_count=tool_call_count,
        tool_error_count=tool_error_count,
        tool_success_rate=round(tool_success_rate, 3) if tool_success_rate is not None else None,
        hit_max_iterations=hit_max_iterations,
        passed=passed,
        notes=notes,
    )
