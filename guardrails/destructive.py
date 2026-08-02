"""
Phase 3 — Guardrail #3: destructive-action classifier.

Classifies whether an MCP action is irreversible or externally visible
(publish, send, delete, archive, ...) and therefore must pause for real
human confirmation via LangGraph's interrupt() (wired in
agent/graph.py's "destructive_guardrail" node) before it's allowed to
reach the tools node.

Design choice: rule-based keyword classifier over the tool's name +
description, not an LLM call. Destructiveness is a property of WHAT a
tool does, which MCP tool names/descriptions already encode directly
(this project's tools are named as verbs — query, retrieve, get, publish
— specifically so this holds). A keyword classifier is deterministic,
free, and — critically for the "100% of destructive actions routed
through interrupt(), recall matters most" acceptance bar — doesn't
introduce its own model-reliability failure mode on top of the one Phase
2 already found in llama-3.1-8b-instant's judgment calls. If tool naming
ever gets too generic for keywords to be reliable, upgrade this specific
function to a lightweight LLM call — the call site in graph.py doesn't
need to change either way.
"""

from __future__ import annotations

DESTRUCTIVE_KEYWORDS: tuple[str, ...] = (
    "publish",
    "send",
    "delete",
    "remove",
    "archive",
    "post",
    "update",
    "write",
    "create",
    "overwrite",
    "modify",
    "approve",
)

# Manual overrides for the rare tool whose name/description wouldn't trip
# (or would wrongly trip) the keyword list. Empty by design — only
# populate an entry here if a real false positive/negative is found; see
# AEGIS_HANDOFF.md "seeded test set results" for the record of any such
# findings from this session.
FORCE_DESTRUCTIVE: tuple[str, ...] = ()
FORCE_SAFE: tuple[str, ...] = ()


def is_destructive_action(action_name: str, action_description: str = "") -> bool:
    if action_name in FORCE_SAFE:
        return False
    if action_name in FORCE_DESTRUCTIVE:
        return True
    haystack = f"{action_name} {action_description}".lower()
    return any(keyword in haystack for keyword in DESTRUCTIVE_KEYWORDS)
