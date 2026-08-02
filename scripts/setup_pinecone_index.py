"""
Phase 4 — one-time Pinecone index setup for the live memory store
(memory/pinecone_store.py). Run this once before setting
AEGIS_USE_LIVE_PINECONE=true.

Usage:
    PINECONE_API_KEY=... python3 scripts/setup_pinecone_index.py
    # or rely on .env (same python-dotenv pattern as GROQ_API_KEY)

Namespace design (the Phase 4 spec's item #1): this creates ONE index,
shared by all users. Per-user isolation is via Pinecone NAMESPACES within
that index (namespace = user_id), NOT separate indexes — namespaces are
created implicitly on first upsert (memory/pinecone_store.py passes
namespace=user_id on every call), so there is no separate
"create a namespace" step. This keeps the setup story simple (one index,
ever) while still giving hard per-user isolation: every query/upsert/
get_by_key/update_status call in memory/pinecone_store.py is scoped to
exactly one namespace, so there is no code path that can read or write
across users.

Dimension MUST match the embedding model memory/pinecone_store.py uses
(multilingual-e5-large -> 1024). If you change EMBED_MODEL there, update
DIMENSION here to match, or index writes will fail with a dimension
mismatch.
"""

import os

from dotenv import load_dotenv

load_dotenv()

INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "aegis-memory")
DIMENSION = 1024  # multilingual-e5-large — see memory/pinecone_store.py
CLOUD = os.environ.get("PINECONE_CLOUD", "aws")
REGION = os.environ.get("PINECONE_REGION", "us-east-1")


def main() -> None:
    from pinecone import Pinecone, ServerlessSpec

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    existing = {idx["name"] for idx in pc.list_indexes()}
    if INDEX_NAME in existing:
        print(f"Index '{INDEX_NAME}' already exists — nothing to do.")
        return

    pc.create_index(
        name=INDEX_NAME,
        dimension=DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud=CLOUD, region=REGION),
    )
    print(
        f"Created index '{INDEX_NAME}' (dimension={DIMENSION}, metric=cosine, "
        f"{CLOUD}/{REGION}). Per-user namespaces will be created implicitly "
        f"the first time each user_id is upserted to — see "
        f"memory/pinecone_store.py."
    )


if __name__ == "__main__":
    main()
