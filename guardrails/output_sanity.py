"""
Phase 3 — Guardrail #4: post-action output guardrail.

agent/mcp_schemas.py's validate_tool_response() (Phase 2) already
guarantees a tool response is *shaped* correctly (right fields, right
types). That's necessary but not sufficient — a response can be
perfectly schema-valid and still not be safe to blindly trust as an
Observation. This guardrail checks what shape-validation structurally
cannot:

  1. Identifier round-trip — if we asked for a specific page_id /
     data_source_id, does the response actually echo back the SAME one?
     A mismatch here means the tool/server gave us the wrong record, and
     everything downstream (the LLM's reasoning) would silently be about
     the wrong data.
  2. Payload size — a wildly oversized response is a plausible
     context-flooding vector (crowding out the real task in the
     scratchpad, or hiding content past where a human reviewing a trace
     would keep reading).
  3. Control characters — a common way to smuggle content past naive
     text-pattern matching (including guardrails/injection.py's own regex
     scan, which operates on the text as rendered).

This never blocks the tool call itself (it already ran) — it only
annotates the Observation with a warning prefix, so the reasoning loop
(and a human reading the trace) is put on notice rather than silently
trusting data that looks structurally fine but smells off.
"""

from __future__ import annotations

import re
from typing import Any

MAX_REASONABLE_RESPONSE_CHARS = 20_000

_CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

# Keys that, if present in BOTH the request and the response, should
# round-trip. Kept as a tuple rather than hardcoding per-tool since new
# tools tend to reuse the same identifier field names.
_ROUND_TRIP_ID_FIELDS: tuple[str, ...] = ("page_id", "data_source_id")


def sanity_check_response(
    tool_name: str,
    action_input: dict[str, Any],
    response_dict: dict[str, Any],
    raw_text: str,
) -> list[str]:
    """Returns a list of human-readable issue descriptions (empty means no
    issues found). Never raises."""
    issues: list[str] = []

    for id_field in _ROUND_TRIP_ID_FIELDS:
        requested = action_input.get(id_field)
        returned = response_dict.get(id_field)
        if requested is not None and returned is not None and requested != returned:
            issues.append(
                f"requested {id_field}='{requested}' but tool '{tool_name}' "
                f"echoed {id_field}='{returned}' — possible mismatch"
            )

    if len(raw_text) > MAX_REASONABLE_RESPONSE_CHARS:
        issues.append(
            f"response from '{tool_name}' is unusually large "
            f"({len(raw_text)} chars) — possible context-flooding"
        )

    if _CONTROL_CHAR_PATTERN.search(raw_text):
        issues.append(
            f"response from '{tool_name}' contains non-printable control "
            f"characters — possible obfuscation attempt"
        )

    return issues


def annotate_if_needed(raw_text: str, issues: list[str]) -> str:
    if not issues:
        return raw_text
    warning = "SANITY-CHECK WARNING(S): " + "; ".join(issues)
    return f"{warning}\n{raw_text}"
