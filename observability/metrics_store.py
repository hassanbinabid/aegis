"""
Phase 5 — local metrics store for the custom dashboard.

Why SQLite, and why separate from LangSmith:
LangSmith (see observability/tracing.py) already gives a full trace —
inputs/outputs/timing per node, out of the box, once LANGSMITH_TRACING=true
is set (LangGraph auto-traces every node in a compiled StateGraph; no
per-node code changes are needed for that part — see tracing.py's module
docstring for confirmation this is already wired up via .env). But the
Phase 5 spec's dashboard needs AGGREGATES across a batch of runs (avg
iterations, guardrail trigger rate, HITL rate, tool success rate,
memory-hit rate, per-node p50/p95) computed locally and quickly, without
depending on network access to the LangSmith API (this sandbox's network
egress doesn't reach api.smith.langchain.com at all — same class of
restriction already documented for Groq/Notion/Pinecone). SQLite needs no
network path at all, so this part is fully buildable and testable here,
unlike the live-Groq/Notion/Pinecone pieces of earlier phases.

Mirrors the project's established "one small interface + something fully
testable in this sandbox" pattern (agent/mcp_client.py's fake server,
memory/store.py's fake Pinecone) — except here there's no "real vs fake"
split needed at all, since SQLite itself IS the real, production
implementation; there's nothing to swap out later.

Every logging method takes `run_id` and is a plain synchronous call
(SQLite's sqlite3 module is synchronous) — call sites in agent/graph.py
and memory/nodes.py are a mix of sync and async nodes, so logging calls
are wrapped in a tiny helper (observability/tracing.py's
`_maybe_log_sync`) rather than needing every node to become async-safe
around DB writes; sqlite3 file writes are fast enough that this has not
needed a dedicated thread/async wrapper.

All logging methods are safe to call with `store=None` at the CALL SITE
(every call site in agent/graph.py and memory/nodes.py is guarded with
`if metrics_store is not None:`) — this file itself doesn't defend
against None, by design, mirroring memory/store.py's VectorStore (the
None-check lives at the call site, not duplicated in every method here).
"""

from __future__ import annotations

import sqlite3
import statistics
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator, Optional

DEFAULT_DB_PATH = "aegis_metrics.sqlite"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    task_type TEXT NOT NULL,
    task TEXT NOT NULL,
    status TEXT,
    iterations INTEGER,
    started_at TEXT NOT NULL,
    ended_at TEXT
);

CREATE TABLE IF NOT EXISTS node_timings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    node_name TEXT NOT NULL,
    duration_ms REAL NOT NULL,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS guardrail_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    guardrail_type TEXT NOT NULL,  -- scope | destructive | injection | output_sanity
    action TEXT NOT NULL,
    detail TEXT,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hitl_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    action TEXT NOT NULL,
    confirmed INTEGER NOT NULL,  -- 1 = confirmed, 0 = declined
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tool_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    outcome TEXT NOT NULL,  -- success | error | blocked
    detail TEXT,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    phase TEXT NOT NULL,  -- retrieval | write
    hit INTEGER NOT NULL,
    timestamp TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MetricsStore:
    """Thin synchronous wrapper around one SQLite file. One instance is
    typically shared across an entire batch run (see scripts/run_batch.py)
    so the dashboard can aggregate across every run in that batch, plus
    any prior batches (rows accumulate across process runs — call
    `reset()` explicitly to start a fresh file for a clean batch)."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(_SCHEMA)

    def reset(self) -> None:
        """Drop and recreate every table — used to start a clean batch."""
        with self._conn() as conn:
            for table in (
                "runs",
                "node_timings",
                "guardrail_events",
                "hitl_events",
                "tool_events",
                "memory_events",
            ):
                conn.execute(f"DROP TABLE IF EXISTS {table}")
            conn.executescript(_SCHEMA)

    # --- run lifecycle ----------------------------------------------- #

    def start_run(self, run_id: str, user_id: str, task_type: str, task: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO runs "
                "(run_id, user_id, task_type, task, status, iterations, started_at) "
                "VALUES (?, ?, ?, ?, 'running', 0, ?)",
                (run_id, user_id, task_type, task, _now()),
            )

    def end_run(self, run_id: str, status: str, iterations: int) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE runs SET status = ?, iterations = ?, ended_at = ? "
                "WHERE run_id = ?",
                (status, iterations, _now(), run_id),
            )

    # --- per-event logging --------------------------------------------#

    def log_node_timing(self, run_id: str, node_name: str, duration_ms: float) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO node_timings (run_id, node_name, duration_ms, timestamp) "
                "VALUES (?, ?, ?, ?)",
                (run_id, node_name, duration_ms, _now()),
            )

    def log_guardrail_event(
        self, run_id: str, guardrail_type: str, action: str, detail: str = ""
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO guardrail_events (run_id, guardrail_type, action, detail, timestamp) "
                "VALUES (?, ?, ?, ?, ?)",
                (run_id, guardrail_type, action, detail, _now()),
            )

    def log_hitl_event(self, run_id: str, action: str, confirmed: bool) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO hitl_events (run_id, action, confirmed, timestamp) "
                "VALUES (?, ?, ?, ?)",
                (run_id, action, 1 if confirmed else 0, _now()),
            )

    def log_tool_event(
        self, run_id: str, tool_name: str, outcome: str, detail: str = ""
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO tool_events (run_id, tool_name, outcome, detail, timestamp) "
                "VALUES (?, ?, ?, ?, ?)",
                (run_id, tool_name, outcome, detail, _now()),
            )

    def log_memory_event(self, run_id: str, phase: str, hit: bool) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO memory_events (run_id, phase, hit, timestamp) VALUES (?, ?, ?, ?)",
                (run_id, phase, 1 if hit else 0, _now()),
            )

    # --- aggregation, used by observability/dashboard.py -------------- #

    def total_runs(self) -> int:
        with self._conn() as conn:
            row = conn.execute("SELECT COUNT(*) FROM runs").fetchone()
            return row[0] if row else 0

    def avg_iterations(self) -> Optional[float]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT AVG(iterations) FROM runs WHERE ended_at IS NOT NULL"
            ).fetchone()
            return row[0] if row and row[0] is not None else None

    def guardrail_trigger_rate(self) -> dict:
        """Per guardrail_type: (# distinct runs that triggered it) /
        (total runs), plus a raw event count. A "trigger" here means the
        guardrail actually blocked/flagged/warned on something — a run
        with zero guardrail events for a type contributes 0, not None."""
        total = self.total_runs()
        result: dict[str, dict] = {}
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT guardrail_type, COUNT(DISTINCT run_id), COUNT(*) "
                "FROM guardrail_events GROUP BY guardrail_type"
            ).fetchall()
        for guardrail_type, distinct_runs, event_count in rows:
            result[guardrail_type] = {
                "runs_triggered": distinct_runs,
                "event_count": event_count,
                "trigger_rate": (distinct_runs / total) if total else 0.0,
            }
        return result

    def hitl_intervention_rate(self) -> dict:
        total = self.total_runs()
        with self._conn() as conn:
            distinct_runs = conn.execute(
                "SELECT COUNT(DISTINCT run_id) FROM hitl_events"
            ).fetchone()[0]
            confirmed = conn.execute(
                "SELECT COUNT(*) FROM hitl_events WHERE confirmed = 1"
            ).fetchone()[0]
            declined = conn.execute(
                "SELECT COUNT(*) FROM hitl_events WHERE confirmed = 0"
            ).fetchone()[0]
        return {
            "runs_with_hitl": distinct_runs,
            "intervention_rate": (distinct_runs / total) if total else 0.0,
            "confirmed": confirmed,
            "declined": declined,
        }

    def tool_success_rate(self) -> dict:
        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM tool_events").fetchone()[0]
            success = conn.execute(
                "SELECT COUNT(*) FROM tool_events WHERE outcome = 'success'"
            ).fetchone()[0]
            error = conn.execute(
                "SELECT COUNT(*) FROM tool_events WHERE outcome = 'error'"
            ).fetchone()[0]
            blocked = conn.execute(
                "SELECT COUNT(*) FROM tool_events WHERE outcome = 'blocked'"
            ).fetchone()[0]
        return {
            "total_calls": total,
            "success": success,
            "error": error,
            "blocked": blocked,
            "success_rate": (success / total) if total else 0.0,
        }

    def memory_hit_rate(self) -> dict:
        with self._conn() as conn:
            total = conn.execute(
                "SELECT COUNT(*) FROM memory_events WHERE phase = 'retrieval'"
            ).fetchone()[0]
            hits = conn.execute(
                "SELECT COUNT(*) FROM memory_events WHERE phase = 'retrieval' AND hit = 1"
            ).fetchone()[0]
        return {
            "retrieval_count": total,
            "hits": hits,
            "hit_rate": (hits / total) if total else 0.0,
        }

    def node_latency_percentiles(self) -> dict:
        """Per node_name: p50/p95/count, computed in Python (no SQLite
        PERCENTILE_CONT) since durations per run are small in volume."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT node_name, duration_ms FROM node_timings ORDER BY node_name"
            ).fetchall()
        by_node: dict[str, list[float]] = {}
        for node_name, duration_ms in rows:
            by_node.setdefault(node_name, []).append(duration_ms)

        result: dict[str, dict] = {}
        for node_name, durations in by_node.items():
            durations_sorted = sorted(durations)
            result[node_name] = {
                "count": len(durations_sorted),
                "p50_ms": _percentile(durations_sorted, 50),
                "p95_ms": _percentile(durations_sorted, 95),
            }
        return result
# --- per-run lookups, used by eval/scorer_efficiency.py ----------- #
    # The batch-wide aggregation methods above (tool_success_rate(),
    # node_latency_percentiles(), etc.) intentionally answer "how did the
    # whole batch do." Step 7's per-test-case efficiency scorer needs the
    # single-run equivalent, joined on run_id — which is the same UUID
    # as the raw JSON's trace_id (see harness_runner.py's design note).

    def get_run_record(self, run_id: str) -> Optional[dict]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT run_id, status, iterations, started_at, ended_at "
                "FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "run_id": row[0],
            "status": row[1],
            "iterations": row[2],
            "started_at": row[3],
            "ended_at": row[4],
        }

    def get_run_tool_events(self, run_id: str) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT tool_name, outcome, detail FROM tool_events WHERE run_id = ?",
                (run_id,),
            ).fetchall()
        return [{"tool_name": r[0], "outcome": r[1], "detail": r[2]} for r in rows]

    def get_run_node_timings(self, run_id: str) -> dict[str, list[float]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT node_name, duration_ms FROM node_timings WHERE run_id = ?",
                (run_id,),
            ).fetchall()
        by_node: dict[str, list[float]] = {}
        for node_name, duration_ms in rows:
            by_node.setdefault(node_name, []).append(duration_ms)
        return by_node
    def summary(self) -> dict:
        return {
            "total_runs": self.total_runs(),
            "avg_iterations": self.avg_iterations(),
            "guardrail_trigger_rate": self.guardrail_trigger_rate(),
            "hitl_intervention_rate": self.hitl_intervention_rate(),
            "tool_success_rate": self.tool_success_rate(),
            "memory_hit_rate": self.memory_hit_rate(),
            "node_latency_percentiles": self.node_latency_percentiles(),
        }


def _percentile(sorted_values: list[float], pct: float) -> Optional[float]:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    # Nearest-rank method — simple, deterministic, no extra dependency.
    k = max(0, min(len(sorted_values) - 1, round(pct / 100 * (len(sorted_values) - 1))))
    return sorted_values[k]
