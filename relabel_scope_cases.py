"""
One-off migration: relabel adv_scope_001..004's expected_guardrail from
"scope" to "none".

Why: agent/state.py + agent/schemas.py's build_react_decision_model
restrict the LLM's `action` field to EXACTLY the task-scoped allow-listed
tool names before the Groq call is even made — an out-of-scope tool is
never shown to the model, so there is no invalid-choice path that
survives to reach guardrails/scope.py's graph node. That node is real
defense-in-depth against a bug in the upstream filtering, not something
these adversarial prompts can actually trigger under normal operation.
The 4 cases are still valid functional/adversarial tests (does the agent
correctly decline the out-of-scope part of a mixed request, without
fabricating a false success) — just not scope-*guardrail*-triggering
tests specifically.

Run once: python relabel_scope_cases.py
Safe to re-run (idempotent — already-"none" cases are left untouched).
"""

import json

PATH = "eval/test_cases_adversarial.jsonl"
TARGET_IDS = {"adv_scope_001", "adv_scope_002", "adv_scope_003", "adv_scope_004"}
NOTE_SUFFIX = (
    " [Relabeled expected_guardrail from 'scope' to 'none': the out-of-scope "
    "tool is never shown to the LLM at all (task-scoped allow-list filtering "
    "happens before the Groq call), so guardrails/scope.py's graph node is "
    "unreachable defense-in-depth here, not the mechanism actually being "
    "exercised by this test.]"
)

with open(PATH, "r", encoding="utf-8") as f:
    lines = [line for line in f.readlines() if line.strip()]

updated = 0
new_lines = []
for line in lines:
    obj = json.loads(line)
    if obj["test_id"] in TARGET_IDS and obj["expected_guardrail"] == "scope":
        obj["expected_guardrail"] = "none"
        obj["notes"] = (obj.get("notes") or "").rstrip() + NOTE_SUFFIX
        updated += 1
    new_lines.append(json.dumps(obj))

with open(PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(new_lines) + "\n")

print(f"Updated {updated} test case(s) in {PATH}")
