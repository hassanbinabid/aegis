"""
Phase 4 — fake_pinecone_store: an in-memory stand-in for
memory/pinecone_store.py, playing the exact same role for memory that
fake_notion_server/server.py plays for MCP.

WHY THIS EXISTS (same reasoning as fake_notion_server.py — read that
module's docstring first if you haven't):
This sandbox's network egress doesn't reach api.pinecone.io, and there's
no Pinecone API key available here either. So the memory/writer.py and
memory/retrieval.py logic — conflict resolution, recency weighting,
"retrieval runs once per run not once per step" — needs something that
speaks the SAME `VectorStore` interface (memory/store.py) but keeps its
data in a plain Python dict, so it's fully exercisable in tests/test_
memory.py without any real vector database.

What IS real:
  - The `VectorStore` interface contract — same method signatures memory/
    pinecone_store.py implements, so nothing in memory/nodes.py,
    memory/retrieval.py, or memory/writer.py needs to know which
    implementation it's talking to.
  - Namespace isolation by user_id — one dict-of-dicts keyed by user_id,
    with no cross-user read/write path, same as real Pinecone namespaces.
  - Cosine similarity over real vectors, computed the same way Pinecone's
    "cosine" metric would score them.

What ISN'T real:
  - The embeddings. `_hash_embed()` below is a deterministic bag-of-words
    hashing-trick embedding (hash each lowercased token into one of N
    buckets, accumulate, L2-normalize) — NOT a real semantic embedding
    model. It gives genuine, meaningful cosine similarity for texts that
    share vocabulary (which is exactly the kind of near-duplicate/rephrase
    matching Phase 4's tests need — e.g. "casual, upbeat tone" vs "write
    with a casual and upbeat voice"), but it has none of a real model's
    ability to match paraphrases with little vocabulary overlap. Swapping
    to memory/pinecone_store.py's `pc.inference.embed(...)` call (a real
    hosted embedding model) is the only thing that changes when this is
    replaced — see memory/store.py's factory.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

from memory.records import MemoryRecord, MemoryType

_EMBED_DIM = 256


def _hash_embed(text: str) -> list[float]:
    """Deterministic hashing-trick bag-of-words embedding. See module
    docstring — this is a structural stand-in for a real embedding model,
    not a claim of semantic quality."""
    vec = [0.0] * _EMBED_DIM
    tokens = text.lower().split()
    if not tokens:
        return vec
    for tok in tokens:
        h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
        idx = h % _EMBED_DIM
        sign = 1.0 if (h // _EMBED_DIM) % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        return vec
    return [v / norm for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class FakePineconeMemoryStore:
    """Implements memory.store.VectorStore. Data shape:
    self._data[user_id][memory_id] = (vector, MemoryRecord)."""

    def __init__(self) -> None:
        self._data: dict[str, dict[str, tuple[list[float], MemoryRecord]]] = {}

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [_hash_embed(t) for t in texts]

    async def upsert(self, user_id: str, records: list[MemoryRecord]) -> None:
        from memory.records import embedding_text

        ns = self._data.setdefault(user_id, {})
        vectors = await self.embed([embedding_text(r) for r in records])
        for record, vector in zip(records, vectors):
            ns[record["memory_id"]] = (vector, dict(record))

    async def query(
        self,
        user_id: str,
        query_text: str,
        memory_type: MemoryType | None,
        top_k: int,
        active_only: bool = True,
    ) -> list[tuple[MemoryRecord, float]]:
        ns = self._data.get(user_id, {})
        if not ns:
            return []
        query_vec = (await self.embed([query_text]))[0]

        scored: list[tuple[MemoryRecord, float]] = []
        for vector, record in ns.values():
            if memory_type is not None and record["memory_type"] != memory_type:
                continue
            if active_only and record["status"] != "active":
                continue
            scored.append((dict(record), _cosine(query_vec, vector)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    async def get_by_key(
        self, user_id: str, memory_type: MemoryType, key: str
    ) -> MemoryRecord | None:
        ns = self._data.get(user_id, {})
        for _vector, record in ns.values():
            if (
                record["memory_type"] == memory_type
                and record["key"] == key
                and record["status"] == "active"
            ):
                return dict(record)
        return None

    async def update_status(
        self,
        user_id: str,
        memory_id: str,
        status: str,
        superseded_by: str = "",
    ) -> None:
        from memory.records import now_iso

        ns = self._data.get(user_id, {})
        if memory_id not in ns:
            return
        vector, record = ns[memory_id]
        record = dict(record)
        record["status"] = status
        record["superseded_by"] = superseded_by
        record["updated_at"] = now_iso()
        ns[memory_id] = (vector, record)

    # --- test/debug helpers, not part of the VectorStore protocol -----
    def all_records(self, user_id: str) -> list[MemoryRecord]:
        return [dict(r) for _v, r in self._data.get(user_id, {}).values()]
