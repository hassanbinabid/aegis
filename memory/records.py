"""
Phase 4 — flat, JSON-serializable memory record shape.

Kept as a TypedDict (not a Pydantic model) deliberately, matching
agent/state.py's ReActStepDict/ToolInfoDict convention: these records get
written into Pinecone vector metadata, which only accepts flat string/
number/bool/list-of-string values — no nested objects — so keeping the
Python-side shape flat too means there's no lossy translation step at the
store boundary.

Three `memory_type`s, per the Phase 4 spec:
  - "preference" — voice/tone and formatting preferences
  - "entity"     — recurring entities (course names, recurring topics,
                    audience segments, collaborators)
  - "episodic"   — a log of past publishing decisions/actions taken

`key` is what makes conflict resolution deterministic rather than
similarity-threshold-based (see memory/writer.py's module docstring for
why): "preference" and "entity" records are addressed by a normalized
slot key (e.g. "preference:tone_voice", "entity:course:ml-101") and are
expected to have at most one ACTIVE record per (user_id, key) at a time.
"episodic" records always have key="" — they're an append-only log, never
looked up or overwritten by key.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Literal, TypedDict

MemoryType = Literal["preference", "entity", "episodic"]
MemoryStatus = Literal["active", "superseded"]


class MemoryRecord(TypedDict):
    memory_id: str
    user_id: str
    memory_type: MemoryType
    key: str  # "" for episodic
    category: str  # free-text sub-label, e.g. "tone", "course", "conflict_log"
    text: str  # the human-readable fact/log line; this is what gets embedded
    status: MemoryStatus
    superseded_by: str  # memory_id, or "" if none/still active
    supersedes: str  # memory_id this record replaced, or "" if none
    run_id: str  # which run wrote this record
    created_at: str  # ISO 8601 UTC
    updated_at: str  # ISO 8601 UTC


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_memory_id() -> str:
    return uuid.uuid4().hex


_SLUG_RE = re.compile(r"\s+")


def normalize_key(memory_type: MemoryType, raw_key: str) -> str:
    """Deterministic slot key: lowercased, whitespace collapsed to a
    single underscore, prefixed with memory_type so a "preference" key and
    an "entity" key can never accidentally collide even if the raw text
    matches (e.g. a course literally named "tone")."""
    slug = _SLUG_RE.sub("_", raw_key.strip().lower())
    return f"{memory_type}:{slug}"


def new_record(
    *,
    user_id: str,
    memory_type: MemoryType,
    key: str,
    category: str,
    text: str,
    run_id: str,
    status: MemoryStatus = "active",
    supersedes: str = "",
    timestamp: str | None = None,
) -> MemoryRecord:
    ts = timestamp or now_iso()
    return {
        "memory_id": new_memory_id(),
        "user_id": user_id,
        "memory_type": memory_type,
        "key": key,
        "category": category,
        "text": text,
        "status": status,
        "superseded_by": "",
        "supersedes": supersedes,
        "run_id": run_id,
        "created_at": ts,
        "updated_at": ts,
    }


def embedding_text(record: MemoryRecord) -> str:
    """What actually gets embedded for a record. Folding `category` in
    gives the embedding a little extra semantic signal (e.g. "tone: ..."
    vs "cadence: ...") without needing a separate metadata-only filter for
    every retrieval, though category IS also stored as filterable
    metadata for anyone who wants to query it directly."""
    return f"[{record['category']}] {record['text']}"
