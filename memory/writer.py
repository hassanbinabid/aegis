"""
Phase 4 — Memory Writer: runs ONCE after `final_answer` is set (see
agent/graph.py's "memory_writer" node, wired between "agent" and END),
decides what from this run is worth persisting, and applies the
conflict-resolution policy.

CONFLICT-RESOLUTION POLICY (the Phase 4 spec's item #5) — read this
before changing anything below:

  "preference" and "entity" memories are addressed by a normalized slot
  key (memory/records.py's normalize_key() — memory_type + a slugified
  key, e.g. "preference:tone_voice"). At most one ACTIVE record exists
  per (user_id, key) at any time. When this run's extraction proposes a
  new value for a key that already has an active record:

    - If the new text is equivalent to the existing text (case/whitespace
      -insensitive exact match), nothing is written — this is a re-
      statement, not an update, and writing a near-duplicate record every
      run would just add retrieval noise over time.
    - If the new text DIFFERS from the existing text, this is a genuine
      conflict: the OLD record is marked status="superseded" (never
      deleted — see get_by_key()'s active_only filter, which is why a
      superseded record stops being returned as "the" value for that key
      without losing the historical record entirely), the NEW record is
      written as the active one (recency wins — the newer stated
      preference is assumed more current), AND a new "episodic" record
      with category="conflict_log" is written describing exactly what
      changed and when. This is the audit trail the spec asks for: the
      conflict is never silent, even though the resolution itself
      (prefer recency) is automatic and doesn't block the run waiting for
      human input.

  Deliberately NOT similarity-threshold-based (e.g. "if new fact is >0.9
  cosine-similar to an old one, treat as an update"): a similarity
  threshold conflates "this is the same slot, restated differently" with
  "this is a different-but-related fact" in a way that's much harder to
  test and reason about than an explicit key. The LLM extraction step
  (memory/extraction.py) is what's responsible for choosing a stable,
  descriptive key across runs — normalize_key() only handles the
  string-level slugification, not synonym-matching across different key
  choices. This is a known limitation, not an oversight — see
  AEGIS_HANDOFF.md "known issues" for what it means in practice.

  "episodic" memories have no key and are always appended (never
  superseded/conflict-checked) — they're an append-only log of what
  happened, not a durable fact with one current value.

If memory/extraction.py's Groq call itself fails (see that module's
`RuntimeError`), this degrades gracefully rather than losing the whole
run's audit trail: it still writes one default episodic entry summarizing
the run mechanically (task/task_type/final_answer), just without any
preference/entity extraction for that run.
"""

from __future__ import annotations

from memory.extraction import extract_memory_updates
from memory.records import (
    MemoryRecord,
    MemoryType,
    new_record,
    normalize_key,
    now_iso,
)
from memory.store import VectorStore
from agent.state import ReActStepDict


class _FallbackEpisodicEntry:
    """Plain stand-in for memory.extraction.ExtractedEpisodicEntry, used
    only when extraction returned nothing (extraction.episodic == []) or
    failed outright — so persist_run_memories() always has at least one
    episodic entry to write per run, and the "always append one episodic
    entry per run" loop below never needs a special case for this."""

    def __init__(self, text: str, category: str = "publish_decision"):
        self.text = text
        self.category = category


def _default_episodic_summary(task: str, task_type: str, final_answer: str | None) -> str:
    return (
        f"[{task_type}] Task: {task}. "
        f"Outcome: {final_answer if final_answer else '(no final answer recorded)'}"
    )


def _values_equivalent(a: str, b: str) -> bool:
    return " ".join(a.strip().lower().split()) == " ".join(b.strip().lower().split())


async def _upsert_slot_memory(
    store: VectorStore,
    user_id: str,
    run_id: str,
    memory_type: MemoryType,
    raw_key: str,
    category: str,
    text: str,
    timestamp: str,
) -> MemoryRecord | None:
    """Returns the conflict-log record if a conflict was written, else
    None (no-op or clean first-time write)."""
    key = normalize_key(memory_type, raw_key)
    existing = await store.get_by_key(user_id, memory_type, key)

    if existing is not None and _values_equivalent(existing["text"], text):
        return None  # re-statement of the same fact — nothing to do

    new_rec = new_record(
        user_id=user_id,
        memory_type=memory_type,
        key=key,
        category=category,
        text=text,
        run_id=run_id,
        timestamp=timestamp,
        supersedes=existing["memory_id"] if existing is not None else "",
    )
    await store.upsert(user_id, [new_rec])

    if existing is None:
        return None  # first time this slot has ever been written

    # Genuine conflict: same slot, different value. Recency wins, but log it.
    await store.update_status(
        user_id, existing["memory_id"], status="superseded", superseded_by=new_rec["memory_id"]
    )
    conflict_text = (
        f"Conflict resolved for {memory_type} '{key}': previous value "
        f"\"{existing['text']}\" was superseded by new value \"{text}\" "
        f"(recency preferred)."
    )
    conflict_record = new_record(
        user_id=user_id,
        memory_type="episodic",
        key="",
        category="conflict_log",
        text=conflict_text,
        run_id=run_id,
        timestamp=timestamp,
        supersedes=existing["memory_id"],
    )
    await store.upsert(user_id, [conflict_record])
    return conflict_record


async def persist_run_memories(
    store: VectorStore,
    user_id: str,
    run_id: str,
    task: str,
    task_type: str,
    scratchpad: list[ReActStepDict],
    final_answer: str | None,
) -> list[MemoryRecord]:
    """Entry point called by agent/graph.py's "memory_writer" node.
    Returns the list of any conflict-log records written this run (empty
    if no conflicts occurred) — mainly useful for tests/observability."""
    timestamp = now_iso()

    try:
        extraction = extract_memory_updates(task, scratchpad, final_answer)
    except RuntimeError:
        # Degrade gracefully — see module docstring. Still log the run.
        fallback = new_record(
            user_id=user_id,
            memory_type="episodic",
            key="",
            category="publish_decision",
            text=_default_episodic_summary(task, task_type, final_answer),
            run_id=run_id,
            timestamp=timestamp,
        )
        await store.upsert(user_id, [fallback])
        return []

    conflicts: list[MemoryRecord] = []

    for pref in extraction.preferences:
        conflict = await _upsert_slot_memory(
            store, user_id, run_id, "preference", pref.key, pref.category, pref.text, timestamp
        )
        if conflict is not None:
            conflicts.append(conflict)

    for ent in extraction.entities:
        conflict = await _upsert_slot_memory(
            store, user_id, run_id, "entity", ent.key, ent.category, ent.text, timestamp
        )
        if conflict is not None:
            conflicts.append(conflict)

    episodic_entries = extraction.episodic or [
        _FallbackEpisodicEntry(_default_episodic_summary(task, task_type, final_answer))
    ]
    for entry in episodic_entries:
        record = new_record(
            user_id=user_id,
            memory_type="episodic",
            key="",
            category=entry.category,
            text=entry.text,
            run_id=run_id,
            timestamp=timestamp,
        )
        await store.upsert(user_id, [record])

    return conflicts
