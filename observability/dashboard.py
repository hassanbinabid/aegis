#!/usr/bin/env python3
"""
Phase 5 — lightweight custom dashboard.

Reads observability/metrics_store.py's SQLite file (default
aegis_metrics.sqlite, populated by scripts/run_batch.py or any
instrumented graph run — see agent/graph.py's `metrics_store` param) and
prints the metrics the Phase 5 spec calls for:

  - average iterations to resolution
  - guardrail trigger rate (per guardrail type + overall)
  - HITL intervention rate
  - tool call success rate
  - memory-hit rate
  - per-node latency at p50/p95

Usage:
    python observability/dashboard.py [path/to/metrics.sqlite]

Deliberately just a script printing to stdout rather than a web app —
the Phase 5 spec explicitly says "a script or simple web view is fine —
doesn't need to be fancy", and a console report is the fastest path to
something genuinely useful rather than a webserver nobody asked for.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from observability.metrics_store import MetricsStore, DEFAULT_DB_PATH


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def print_dashboard(store: MetricsStore) -> None:
    summary = store.summary()

    print("=" * 60)
    print("AEGIS — Phase 5 Observability Dashboard")
    print("=" * 60)

    print(f"\nTotal runs recorded: {summary['total_runs']}")

    avg_iter = summary["avg_iterations"]
    print(f"Average iterations to resolution: "
          f"{avg_iter:.2f}" if avg_iter is not None else "Average iterations to resolution: (no completed runs)")

    print("\n--- Guardrail trigger rate ---")
    grt = summary["guardrail_trigger_rate"]
    if not grt:
        print("  (no guardrail events recorded)")
    else:
        for guardrail_type, stats in sorted(grt.items()):
            print(
                f"  {guardrail_type:<16} "
                f"triggered in {stats['runs_triggered']} run(s) "
                f"({_pct(stats['trigger_rate'])}), "
                f"{stats['event_count']} total event(s)"
            )

    print("\n--- HITL intervention rate ---")
    hitl = summary["hitl_intervention_rate"]
    print(f"  Runs with at least one HITL pause: {hitl['runs_with_hitl']} "
          f"({_pct(hitl['intervention_rate'])})")
    print(f"  Confirmed: {hitl['confirmed']}   Declined: {hitl['declined']}")

    print("\n--- Tool call success rate ---")
    tsr = summary["tool_success_rate"]
    print(f"  Total tool calls: {tsr['total_calls']}")
    print(f"  Success: {tsr['success']}   Error: {tsr['error']}   Blocked: {tsr['blocked']}")
    print(f"  Success rate: {_pct(tsr['success_rate'])}")

    print("\n--- Memory-hit rate ---")
    mhr = summary["memory_hit_rate"]
    print(f"  Retrieval attempts: {mhr['retrieval_count']}   Hits: {mhr['hits']}")
    print(f"  Hit rate: {_pct(mhr['hit_rate'])}")

    print("\n--- Per-node latency (ms) ---")
    latencies = summary["node_latency_percentiles"]
    if not latencies:
        print("  (no node timings recorded)")
    else:
        print(f"  {'node':<20}{'count':>8}{'p50':>10}{'p95':>10}")
        for node_name, stats in sorted(latencies.items()):
            print(
                f"  {node_name:<20}{stats['count']:>8}"
                f"{stats['p50_ms']:>10.2f}{stats['p95_ms']:>10.2f}"
            )

    print("\n" + "=" * 60)


if __name__ == "__main__":
    db_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DB_PATH
    store = MetricsStore(db_path=db_path)
    print_dashboard(store)
