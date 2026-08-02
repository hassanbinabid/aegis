"""
Phase 4 — Memory Retrieval: similarity search + recency weighting, run
ONCE per graph run by agent/graph.py's "memory_retrieval" node (the
entry point of the graph, before "agent" — see that module's docstring
for why this makes "runs once, not per ReAct step" a structural
guarantee rather than a discipline problem).

Recency weighting rationale: a stored preference/entity from last week
should usually outrank a superficially-more-similar one from six months
ago, and old episodic log entries matter much less than recent ones —
"what did we decide about publish approvals two days ago" is more
actionable than "...two months ago". Combined score is a weighted sum of
raw cosine similarity and an exponential recency decay, NOT a hard cutoff
— an old-but-highly-relevant memory can still surface, just ranked lower
than an equally-relevant recent one.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

from memory.records import MemoryRecord
from memory.store import VectorStore

SIMILARITY_WEIGHT = 0.7
RECENCY_WEIGHT = 0.3

# Half-life in days per memory_type: how long until a memory's recency
# component decays to half its original weight. Episodic entries (recent
# publishing decisions) age out faster than durable preferences/entities.
RECENCY_HALF_LIFE_DAYS = {
    "preference": 60.0,
    "entity": 60.0,
    "episodic": 21.0,
}

# How many candidates to pull per memory_type before re-ranking together,
# and how many to keep in the final formatted context block. Pulling a
# few extra per type before the combined re-rank means a slightly-lower-
# similarity-but-much-more-recent memory still has a chance to win.
CANDIDATES_PER_TYPE = 4
MAX_MEMORIES_IN_CONTEXT = 6


def _recency_weight(updated_at_iso: str, half_life_days: float) -> float:
    try:
        updated_at = datetime.fromisoformat(updated_at_iso)
    except ValueError:
        return 0.0
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(tzinfo=timezone.utc)
    age_days = (datetime.now(timezone.utc) - updated_at).total_seconds() / 86400.0
    age_days = max(age_days, 0.0)
    return 0.5 ** (age_days / half_life_days)


def _combined_score(similarity: float, record: MemoryRecord) -> float:
    half_life = RECENCY_HALF_LIFE_DAYS.get(record["memory_type"], 30.0)
    recency = _recency_weight(record["updated_at"], half_life)
    return SIMILARITY_WEIGHT * similarity + RECENCY_WEIGHT * recency


def _format_memory_line(record: MemoryRecord) -> str:
    date_part = record["updated_at"][:10]
    return f"- [{record['memory_type']}/{record['category']}] {record['text']} (as of {date_part})"


async def build_memory_context(
    store: VectorStore, user_id: str, query_text: str
) -> tuple[str, list[MemoryRecord]]:
    """Runs the similarity search (once per memory_type) + recency
    re-rank, and returns (formatted_context_block, records_used).
    formatted_context_block is "" if nothing was found (or the store has
    no data for this user yet) — agent/llm.py treats "" as "add nothing to
    the prompt", so a new user with no memory sees an unchanged prompt."""
    scored: list[tuple[float, float, MemoryRecord]] = []

    for memory_type in ("preference", "entity", "episodic"):
        results = await store.query(
            user_id,
            query_text,
            memory_type=memory_type,
            top_k=CANDIDATES_PER_TYPE,
            active_only=True,
        )
        for record, similarity in results:
            combined = _combined_score(similarity, record)
            scored.append((combined, similarity, record))

    scored.sort(key=lambda triple: triple[0], reverse=True)
    top = scored[:MAX_MEMORIES_IN_CONTEXT]

    if not top:
        return "", []

    lines = [
        "Known context about this user, recalled from memory (may be "
        "incomplete or slightly stale — verify against anything you "
        "observe directly in this run):"
    ]
    records_used: list[MemoryRecord] = []
    for _combined, _similarity, record in top:
        lines.append(_format_memory_line(record))
        records_used.append(record)

    return "\n".join(lines), records_used
