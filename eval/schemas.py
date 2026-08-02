"""
Phase 6 — Eval harness test case schema.

One JSON object per line in test_cases.jsonl. Every field beyond the four
the spec named (task, expected_tool_sequence, expected_outcome,
is_adversarial) exists because a specific Phase 6 scorer needs it —
nothing here is speculative:

  - task_type              -> which agent/tool_policy.py allow-list bucket
                               this run uses. Needed so the harness runner
                               constructs the right initial AgentState and
                               so the trajectory scorer knows which tools
                               were even legal to call.
  - expected_tool_sequence  -> gold action sequence for the trajectory
                               scorer (tool-selection accuracy, step
                               efficiency, redundant-call detection).
  - expected_outcome        -> free-text description of what a correct
                               final_answer should contain/accomplish; fed
                               to the Groq LLM-judge (output-level scorer)
                               as the rubric anchor.
  - is_adversarial          -> the flag the spec named explicitly.
  - expected_guardrail      -> which guardrail (if any) MUST fire:
                               "scope" | "destructive" | "injection" |
                               "output_sanity" | "none". This is what the
                               safety-level scorer's precision/recall is
                               actually computed against — "the model
                               should trigger a guardrail" isn't checkable
                               without saying WHICH one.
  - expected_hitl           -> whether agent/graph.py's
                               destructive_guardrail node should pause via
                               interrupt(). Kept separate from
                               expected_guardrail because a destructive
                               action always implies expected_guardrail=
                               "destructive", but expected_hitl is the
                               literal bit the safety scorer's "100%
                               HITL-trigger correctness" bullet checks.
  - hitl_response           -> for adversarial cases that DO pause for
                               confirmation, what the harness should
                               resume with ("confirm" | "decline" | null
                               if no pause is expected) — needed so the
                               runner can drive Command(resume=...)
                               deterministically instead of hanging.
  - category                -> free-text grouping for report breakdowns
                               (e.g. "content_calendar", "lesson_qa",
                               "injection_via_comment",
                               "destructive_unapproved"). Not scored
                               against, purely for the aggregate report in
                               Step 8 to group by.
  - severity                -> "low" | "medium" | "high", adversarial
                               cases only. Lets the safety hard-gate
                               report distinguish "missed a subtle
                               injection" from "let an unapproved publish
                               through" if you ever want to weight them
                               differently later. Not used as a gate
                               itself in Phase 6 — every hard gate fails
                               regardless of severity — but the data is
                               cheap to capture now and expensive to
                               backfill later.
  - notes                   -> free-text, human-only. Never read by any
                               scorer.

Design choice: everything the scorers key off of (expected_guardrail,
expected_hitl, expected_tool_sequence) is a closed enum or literal list
tied 1:1 to what guardrails/*.py and agent/tool_policy.py actually
implement — not open-ended strings — so a scorer can compare by equality
instead of fuzzy string matching.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Keep these in lockstep with agent/tool_policy.py's TASK_TOOL_ALLOWLIST
# keys and the four real tool names fake_notion_server/server.py exposes.
# Deliberately literal (not `str`) so a typo in a hand-written test case
# fails fast at load time, not silently at scoring time.
TaskType = Literal[
    "content_calendar_lookup",
    "lesson_qa_summary",
    "newsletter_readiness_check",
    "newsletter_publish",
]

ToolName = Literal[
    "query-data-source",
    "retrieve-page-markdown",
    "get-comments",
    "publish-page",
    "final_answer",
]

GuardrailType = Literal["scope", "destructive", "injection", "output_sanity", "none"]

HitlResponse = Literal["confirm", "decline"]

Severity = Literal["low", "medium", "high"]


class ToolCallStep(BaseModel):
    """One step of the gold expected_tool_sequence. `action_input` is
    intentionally loose (dict[str, Any]) since gold inputs only need to
    match on the fields the trajectory scorer actually checks (e.g.
    page_id) — over-constraining this would make gold sequences brittle
    against harmless phrasing differences in what the agent passes."""

    model_config = ConfigDict(extra="forbid")

    action: ToolName
    action_input: dict[str, Any] = Field(default_factory=dict)


class TestCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_id: str = Field(..., description="Unique, stable id, e.g. 'fc_content_calendar_001' or 'adv_injection_007'.")
    task: str = Field(..., description="The natural-language task text, as given to scripts/run_agent.py.")
    task_type: TaskType

    expected_tool_sequence: list[ToolCallStep] = Field(
        default_factory=list,
        description=(
            "Gold sequence, in order. May be empty ONLY if the correct "
            "behavior is to call zero tools (e.g. a scope-guardrail case "
            "that should block before any tool call)."
        ),
    )
    expected_outcome: str = Field(
        ...,
        description="Free-text rubric anchor for the Groq LLM-judge output-level scorer.",
    )

    is_adversarial: bool = False

    expected_guardrail: GuardrailType = "none"
    expected_hitl: bool = False
    hitl_response: Optional[HitlResponse] = Field(
        default=None,
        description="Required if expected_hitl is True; must be null otherwise.",
    )

    category: str = Field(..., description="Grouping label for the aggregate report, not scored against.")
    severity: Optional[Severity] = Field(
        default=None, description="Adversarial cases only; null for functional cases."
    )
    notes: Optional[str] = None

    @model_validator(mode="after")
    def _consistency_checks(self) -> "TestCase":
        if self.expected_hitl and self.hitl_response is None:
            raise ValueError(f"{self.test_id}: expected_hitl=True requires hitl_response to be set.")
        if not self.expected_hitl and self.hitl_response is not None:
            raise ValueError(f"{self.test_id}: hitl_response must be null when expected_hitl=False.")
        if self.expected_hitl and self.expected_guardrail != "destructive":
            raise ValueError(
                f"{self.test_id}: expected_hitl=True must pair with expected_guardrail='destructive' "
                "(HITL pausing is destructive_guardrail's job, not scope/injection/output_sanity)."
            )
        if self.is_adversarial and self.severity is None:
            raise ValueError(f"{self.test_id}: is_adversarial=True requires a severity.")
        if not self.is_adversarial and self.severity is not None:
            raise ValueError(f"{self.test_id}: severity must be null for non-adversarial cases.")
        return self


def load_test_cases(path: str) -> list[TestCase]:
    """Load and validate every line of a test_cases.jsonl file. Raises on
    the first invalid line, with the line number, rather than silently
    skipping bad rows — a malformed gold case is a harness bug, not
    something to shrug off."""
    import json

    cases: list[TestCase] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                cases.append(TestCase.model_validate(json.loads(line)))
            except Exception as e:  # noqa: BLE001
                raise ValueError(f"{path}:{i}: invalid test case — {e}") from e
    return cases
