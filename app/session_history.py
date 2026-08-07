"""
Deployment (D2 Part 3 / api layer) — lightweight chat-history store for
the web demo.

Why this exists as its OWN small store, separate from both the LangGraph
checkpointer (agent/graph.py's `checkpointer=`) and the eval/observability
SQLite store (observability/metrics_store.py):

  - The LangGraph checkpointer persists ONE task run's internal state
    (scratchpad, iteration count, etc.) keyed by thread_id — it's built
    for pause/resume of a SINGLE run (see agent/graph.py's
    destructive_guardrail_node + scripts/run_agent.py's --resume flow),
    not for "replay every message a browser session has ever sent."
    AgentState itself only has one `task` field — it has no concept of
    "conversation so far," so there's no clean way to reconstruct a
    multi-message chat transcript by reading LangGraph checkpoints alone.

  - Aegis's actual cross-message continuity mechanism is the Phase 4
    memory system (memory/nodes.py's memory_retrieval/memory_writer,
    Pinecone-namespaced by user_id) — NOT the LangGraph thread_id. See
    api/main.py's module docstring for how user_id is derived from
    session_id for this reason. This store is purely for the FRONTEND's
    benefit (redrawing the chat window after a page refresh) and has no
    bearing on what the agent itself remembers.

Mirrors observability/metrics_store.py's pattern: plain synchronous
sqlite3 (fast enough not to need an async wrapper), safe to call from a
sync context, one row per chat turn.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

DEFAULT_DB_PATH = "aegis_session_history.sqlite"


class SessionHistoryStore:
    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self._db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True) if Path(db_path).parent != Path("") else None
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_session_id ON messages(session_id)"
            )

    def append(self, session_id: str, role: str, content: str) -> None:
        """role is 'user' or 'assistant'. Called once per turn — the
        user's message on receipt, the assistant's final_answer (or the
        interrupt-fallback friendly message) once the run completes."""
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (session_id, role, content, time.time()),
            )

    def history(self, session_id: str) -> list[dict]:
        """Returns [] for an unknown/expired session_id rather than
        raising — a stale ID from localStorage should just look like a
        fresh session to the caller, not an error (see api/main.py's
        GET /session/{id}/history)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages "
                "WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [{"role": role, "content": content} for role, content in rows]
