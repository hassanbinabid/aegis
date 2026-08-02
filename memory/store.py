"""
Phase 4 — the VectorStore interface, plus a factory that picks the real
Pinecone-backed implementation or the local fake, mirroring exactly the
pattern agent/mcp_client.py already established for Notion
(USE_LIVE_NOTION / fake_notion_server.py): one small interface, a "real"
implementation that talks to the actual third-party API, and a "fake"
implementation that speaks the same interface against an in-memory
fixture — so guardrail/graph logic can be fully tested in an environment
with no network path to the real API.

--------------------------------------------------------------------------
IMPORTANT — read before assuming this hits live Pinecone:
This sandbox's network egress does not include api.pinecone.io (same
class of restriction AEGIS_HANDOFF.md already documents for
api.groq.com/api.notion.com). memory/pinecone_store.py is written against
the real `pinecone` Python SDK (v6+, package renamed from
`pinecone-client`) and is the intended production path, but it has NOT
been exercised against a live index in this session — only
memory/fake_pinecone_store.py has, via tests/test_memory.py. Swapping to
the real implementation is the one-line env-var change below, no changes
needed anywhere in memory/nodes.py, memory/retrieval.py, or
memory/writer.py.
--------------------------------------------------------------------------

Namespace design: one Pinecone namespace per `user_id`, matching the
per-user isolation the Phase 4 spec asks for directly — there is no
cross-user query path anywhere in this module. See
scripts/setup_pinecone_index.py for index creation.
"""

from __future__ import annotations

from typing import Protocol

from memory.records import MemoryRecord, MemoryType


class VectorStore(Protocol):
    """Every method is user-scoped (namespace = user_id) — there is no
    method anywhere on this interface that can read or write across
    users, by construction."""

    async def upsert(self, user_id: str, records: list[MemoryRecord]) -> None:
        """Embed record["text"] for each record and upsert (id=memory_id)
        into `user_id`'s namespace, storing the rest of the record as
        metadata."""
        ...

    async def query(
        self,
        user_id: str,
        query_text: str,
        memory_type: MemoryType | None,
        top_k: int,
        active_only: bool = True,
    ) -> list[tuple[MemoryRecord, float]]:
        """Embed `query_text`, similarity-search within `user_id`'s
        namespace (optionally filtered to one memory_type, and to
        status=="active"), return up to `top_k` (record, similarity)
        pairs sorted by similarity descending. NOTE: recency weighting is
        NOT applied here — this is raw similarity only; see
        memory/retrieval.py for where recency gets folded in."""
        ...

    async def get_by_key(
        self, user_id: str, memory_type: MemoryType, key: str
    ) -> MemoryRecord | None:
        """Exact-match lookup (metadata filter, not similarity) for the
        current ACTIVE record at this (user_id, memory_type, key) slot.
        This is the lookup memory/writer.py's conflict-resolution policy
        is built on — deliberately NOT similarity-based (see that
        module's docstring for why)."""
        ...

    async def update_status(
        self,
        user_id: str,
        memory_id: str,
        status: str,
        superseded_by: str = "",
    ) -> None:
        """Flip a record's status metadata in place (e.g. "active" ->
        "superseded") without touching its vector or other fields."""
        ...


def get_memory_store() -> VectorStore:
    """Factory mirroring agent/mcp_client.py's USE_LIVE_NOTION toggle.
    AEGIS_USE_LIVE_PINECONE=true switches to the real Pinecone-backed
    store; anything else (including unset, the default) uses the local
    in-memory fake so this works out of the box with no API key."""
    import os

    if os.environ.get("AEGIS_USE_LIVE_PINECONE", "false").lower() == "true":
        from memory.pinecone_store import PineconeMemoryStore

        return PineconeMemoryStore()

    from memory.fake_pinecone_store import FakePineconeMemoryStore

    return FakePineconeMemoryStore()
