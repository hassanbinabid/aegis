"""
Phase 4 — real Pinecone-backed VectorStore (memory/store.py's
`VectorStore` protocol), for use once AEGIS_USE_LIVE_PINECONE=true and a
real PINECONE_API_KEY / PINECONE_INDEX_NAME are configured (see .env,
same python-dotenv pattern agent/llm.py already uses).

Written against the `pinecone` SDK v6+ (package renamed from
`pinecone-client` — `pip install pinecone`), using Pinecone's integrated
inference API (`pc.inference.embed`) for embeddings rather than pulling
in a separate embedding provider/dependency — Groq does not serve
embedding models, so this avoids needing a second API key/vendor just for
embeddings. Model: "multilingual-e5-large" (1024-dim, `input_type`
distinguishes "passage" writes from "query" reads, matching how the model
was trained). See scripts/setup_pinecone_index.py for the matching
index-creation call (dimension MUST be 1024 to match this model).

NOT exercised against a live index in this session (no network path to
api.pinecone.io here — see memory/store.py's module docstring) — sync
`pinecone` client calls wrapped in `asyncio.to_thread` so this integrates
cleanly with the rest of Aegis's async graph nodes without needing the
`pinecone[asyncio]` extra. All I/O is synchronous under the hood; only
the wrapping is async.

`get_by_key`'s exact-match lookup is metadata-filter-only (no similarity
signal needed — it's an exact (memory_type, key) slot lookup, not a
semantic search), so it queries with a zero vector and top_k=1. This is a
well-known Pinecone pattern for "filter-only" lookups; if it ever becomes
a bottleneck, the fix is a separate small key->memory_id side index
(e.g. Redis or a local sqlite file) rather than changing this interface.

Hardening pass: every real network call (embed/upsert/query/update) is
wrapped in memory/resilience.py's `call_with_retries` — transient errors
(connection drops, timeouts, rate limits, 5xx) get retried with
exponential backoff; config-level errors (bad API key, wrong index name,
dimension mismatch) fail immediately, since retrying those just delays an
outcome a retry can't change. See that module's docstring for the full
retryable/non-retryable split. Callers of THIS class (memory/nodes.py)
still need their own handling for "retries exhausted, still failed" —
that's a deliberate separation: this class's job is "make a best effort
against transient blips", not "decide what a run should do if memory is
unavailable" (that's memory/nodes.py's job, so a run can still complete
with final_answer even if Pinecone is having an outage).
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from memory.records import MemoryRecord, MemoryType, embedding_text
from memory.resilience import call_with_retries

EMBED_MODEL = "multilingual-e5-large"
EMBED_DIM = 1024


class PineconeMemoryStore:
    def __init__(self) -> None:
        from pinecone import Pinecone

        api_key = os.environ["PINECONE_API_KEY"]
        index_name = os.environ.get("PINECONE_INDEX_NAME", "aegis-memory")

        self._pc = Pinecone(api_key=api_key)
        self._index = self._pc.Index(index_name)

    def _embed_sync(self, texts: list[str], input_type: str) -> list[list[float]]:
        result = self._pc.inference.embed(
            model=EMBED_MODEL,
            inputs=texts,
            parameters={"input_type": input_type, "truncate": "END"},
        )
        return [item.values for item in result.data]

    async def embed(self, texts: list[str], input_type: str = "passage") -> list[list[float]]:
        return await call_with_retries(
            asyncio.to_thread, self._embed_sync, texts, input_type
        )

    def _upsert_sync(self, user_id: str, vectors: list[tuple[str, list[float], dict]]) -> None:
        self._index.upsert(vectors=vectors, namespace=user_id)

    async def upsert(self, user_id: str, records: list[MemoryRecord]) -> None:
        if not records:
            return
        texts = [embedding_text(r) for r in records]
        vectors = await self.embed(texts, input_type="passage")
        payload = [
            (record["memory_id"], vector, dict(record))
            for record, vector in zip(records, vectors)
        ]
        await call_with_retries(asyncio.to_thread, self._upsert_sync, user_id, payload)

    def _query_sync(
        self, user_id: str, vector: list[float], top_k: int, flt: dict[str, Any]
    ):
        return self._index.query(
            vector=vector,
            top_k=top_k,
            namespace=user_id,
            filter=flt or None,
            include_metadata=True,
        )

    async def query(
        self,
        user_id: str,
        query_text: str,
        memory_type: MemoryType | None,
        top_k: int,
        active_only: bool = True,
    ) -> list[tuple[MemoryRecord, float]]:
        vector = (await self.embed([query_text], input_type="query"))[0]

        flt: dict[str, Any] = {}
        if memory_type is not None:
            flt["memory_type"] = {"$eq": memory_type}
        if active_only:
            flt["status"] = {"$eq": "active"}

        result = await call_with_retries(
            asyncio.to_thread, self._query_sync, user_id, vector, top_k, flt
        )
        return [(dict(match.metadata), match.score) for match in result.matches]

    async def get_by_key(
        self, user_id: str, memory_type: MemoryType, key: str
    ) -> MemoryRecord | None:
        zero_vector = [0.0] * EMBED_DIM
        flt = {
            "memory_type": {"$eq": memory_type},
            "key": {"$eq": key},
            "status": {"$eq": "active"},
        }
        result = await call_with_retries(
            asyncio.to_thread, self._query_sync, user_id, zero_vector, 1, flt
        )
        if not result.matches:
            return None
        return dict(result.matches[0].metadata)

    def _update_sync(self, user_id: str, memory_id: str, metadata: dict) -> None:
        self._index.update(id=memory_id, set_metadata=metadata, namespace=user_id)

    async def update_status(
        self,
        user_id: str,
        memory_id: str,
        status: str,
        superseded_by: str = "",
    ) -> None:
        from memory.records import now_iso

        metadata = {
            "status": status,
            "superseded_by": superseded_by,
            "updated_at": now_iso(),
        }
        await call_with_retries(
            asyncio.to_thread, self._update_sync, user_id, memory_id, metadata
        )
