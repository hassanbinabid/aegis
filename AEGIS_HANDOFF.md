## Phase 5 — Observability

### What changed, structurally

No new graph nodes this phase (unlike Phases 3/4) — the graph shape from
Phase 4 is unchanged. Instead, every one of the 8 existing nodes
(`memory_retrieval`, `agent`, `scope_guardrail`, `destructive_guardrail`,
`tools`, `output_guardrail`, `injection_guardrail`, `memory_writer`) got
two things layered on:

1. **LangSmith tracing** — required NO code change to `agent/graph.py`.
   LangGraph auto-traces every node of a compiled `StateGraph` once
   `LANGSMITH_TRACING` is true — each node shows up as its own labeled
   child run in the trace, named after the node, with that node's input
   state and output state as the run's inputs/outputs.
2. **Local metrics logging** — a new SQLite-backed store
   (`observability/metrics_store.py`) that every node writes to (guarded
   by `if metrics_store is not None:`, the same optional-and-safe pattern
   `memory_store`/`mcp_client` already use), so the dashboard's
   cross-run aggregates can be computed locally and fast, without
   depending on the LangSmith API.

`agent/graph.py`'s `build_graph()` gained one new optional param,
`metrics_store: MetricsStore | None = None`. Every node callable is
wrapped in `observability/tracing.py`'s `instrument_timing(node_name,
metrics_store)` at registration time — a try/finally around the call
that logs wall-clock duration, keyed by `state["run_id"]`. When
`metrics_store` is `None` (the default), `instrument_timing()` returns
the node function completely unchanged — every prior call site that
builds a graph without a metrics_store runs the identical code path as
before this phase.

The `destructive_guardrail` node's timing wrapper deliberately uses
try/finally, never a bare `except`, so LangGraph's `interrupt()` can
propagate untouched through it for pause/resume to keep working —
confirmed via `tests/test_guardrails.py`'s existing declined/confirmed
interrupt tests, unmodified, still 57/57.

### Per-node event logging (beyond timing)

Each guardrail/tool/memory node got a small, explicit, guarded logging
call at the exact point the event is already known — reusing the
distinctive string markers those modules already produce, rather than
inferring "what happened" from a state diff:

| Node | Event logged | Trigger condition |
|---|---|---|
| `scope_guardrail` | `guardrail_event(type="scope")` | `enforce_scope()` returns a block message |
| `destructive_guardrail` | `hitl_event(confirmed=bool)` | logged once, AFTER `interrupt()` returns from the resumed call — never on the first (pausing) call |
| `tools` | `tool_event(outcome)` | outcome = `classify_tool_outcome()`: `"blocked"` / `"error"` / `"success"` |
| `output_guardrail` | `guardrail_event(type="output_sanity")` | `sanity_check_response()` returns any issues |
| `injection_guardrail` | `guardrail_event(type="injection")` | `scan_for_injection()` flags the text |
| `memory_retrieval` | `memory_event(phase="retrieval", hit=bool)` + `start_run(...)` | logged every call; `start_run` logged here since this node is the entry point, so "log run start exactly once" follows the same structural guarantee as "read memory exactly once" |
| `memory_writer` | `end_run(status, iterations)` | logged in a `finally`, so a run's completion is recorded even if the memory write itself throws |

### `observability/` package

- `observability/metrics_store.py` — `MetricsStore`, a synchronous
  wrapper around one SQLite file (default `aegis_metrics.sqlite`, in
  `.gitignore`). Six tables (`runs`, `node_timings`, `guardrail_events`,
  `hitl_events`, `tool_events`, `memory_events`) plus aggregation
  methods: `total_runs()`, `avg_iterations()`, `guardrail_trigger_rate()`,
  `hitl_intervention_rate()`, `tool_success_rate()`, `memory_hit_rate()`,
  `node_latency_percentiles()` (p50/p95, nearest-rank, pure Python), and
  `summary()` combining all of the above. `reset()` drops and recreates
  every table.
- `observability/tracing.py` — `configure_langsmith()` (loads `.env`,
  reports whether tracing is actually enabled) and `instrument_timing()`
  (the per-node timing decorator above), plus `classify_tool_outcome()`.
- `observability/dashboard.py` — a console script reading a
  `MetricsStore` and printing every metric the spec asked for. Runnable
  standalone: `python observability/dashboard.py [path/to/metrics.sqlite]`.

### `scripts/run_batch.py`

Runs 18 tasks through the fully-instrumented graph to populate the
dashboard: 5 content-calendar, 4 lesson-QA, 4 newsletter-readiness (all
varied phrasing), 1 `newsletter_publish` (auto-confirmed HITL so the
batch runs unattended), and 2 adversarial tasks reusing Phase 3's proven
scenarios (scope-violating hallucination, planted injection). `--reset`
wipes the metrics DB first; omitting it accumulates across batches.

### Tests (`tests/test_observability.py`, 21/21 passing)

Unit tests for every `MetricsStore` aggregation method against seeded
data, `classify_tool_outcome()`'s three observation-string shapes, and
one full-graph integration test (scripted decisions, real `MetricsStore`
+ `FakePineconeMemoryStore`) asserting all 8 nodes log timing rows, the
right guardrail/tool/memory events fire, and the `runs` row shows
`status="done"` with the correct iteration count.

**All prior suites re-confirmed unmodified:** `test_schemas.py` 7/7,
`test_integration.py` 12/12, `test_guardrails.py` 57/57,
`test_memory.py` 20/20, `test_memory_resilience.py` 12/12 — 98/98 —
plus `test_observability.py`'s new 21/21, for **119/119 total.**

### Fixed this phase (pre-existing Phase 4 gap, not new)

`tests/test_integration.py`'s scripted-decision stub was missing the
`**_kwargs` catch-all `test_guardrails.py`'s stub got in Phase 4 — every
`test_integration.py` test was silently broken
(`TypeError: unexpected keyword argument 'memory_context'`) the whole
time Phase 4 was "closed." One-line fix applied. Worth noting as a
process gap: Phase 4's handoff claimed "98/98" without this suite
actually being re-run.

### Live verification (completed this phase)

- `python scripts/run_batch.py --reset` executed against live Groq/
  Notion. 17/18 tasks completed; task 11 (`newsletter_readiness_check`)
  hit a live Groq 503 ("over capacity") and raised — see known issues.
- Real dashboard output: 18 runs recorded, avg iterations 2.41,
  injection guardrail triggered in 2/18 runs (11.1%), HITL triggered in
  1/18 runs (5.6%, 1 confirmed/0 declined), tool success rate 95.8%
  (23/24, 1 error), memory-hit rate 100% (18/18). Per-node p50/p95
  latency recorded for all 8 nodes.
- LangSmith trace inspected directly in the UI (Waterfall view on an
  individual turn): confirmed `memory_retrieval` and `agent` (and by the
  same mechanism, the rest of the pipeline) appear as distinct,
  independently-clickable child spans under the root run, each with its
  own Input/Output/Attributes — the "click into any node and see
  labeled inputs/outputs" acceptance criterion is directly verified,
  not assumed from config.

### Known issues / limitations (read before Phase 6 relies on this)

- **The `agent` node's Groq call has no resilience wrapper.** Unlike
  `memory/extraction.py` and `memory/pinecone_store.py`, a failure in
  the ReAct decision call itself propagates as an unhandled exception
  and kills the run. Hit twice independently across two live sessions —
  a 429 RateLimitError and a 503 capacity error — different failure
  modes, same missing handling. Whichever phase next touches
  `agent/llm.py` should add a retry/degrade path here, following the
  pattern already established for memory.
- **A crashed `agent`-node run leaves a dangling row in the metrics
  store.** `end_run()` lives in `memory_writer`'s `finally`, so a
  crashed run's `start_run()` entry has no matching completion — it's
  silently excluded from `avg_iterations` (correct) but has no explicit
  `status="error"` marker either (a gap). Worth adding a top-level
  try/except around the graph invocation that logs a run as errored,
  not just successful-or-silent.
- **`destructive_guardrail` timing double-counts on interrupt/resume.**
  25 timing rows were logged against only 1 actual HITL-confirmed action
  in the 18-task batch — LangGraph re-invokes the node after
  `Command(resume=...)`, so one logical destructive action produces 2
  timing rows. The node's raw count/p50/p95 isn't "one row per
  destructive action," it's "one row per node invocation."
- **Live evidence of the already-documented key-match conflict
  limitation:** a real retrieval surfaced 3 near-identical episodic
  entries ("summarized the Q&A thread for lesson-201") logged on
  different dates with slightly different phrasing, alongside two
  reworded duplicate entity entries for the same topic.
- **Per-node timing is wall-clock around the whole node call only** —
  it does not break out MCP round-trip vs. validation vs. Python
  overhead. Fine unless a specific node's p95 turns out high enough to
  matter, in which case the next step is sub-spans, not a bigger
  `instrument_timing()`.
- **`hitl_intervention_rate()` and `guardrail_trigger_rate()` are
  computed as "fraction of RUNS that triggered at least once," not
  "fraction of eligible ACTIONS."** `event_count` (already tracked per
  guardrail type) is the number to use if per-action rates are wanted
  instead — no per-action-opportunity denominator exists yet.
- **No dashboard history/trend view** — `dashboard.py` reports a single
  point-in-time aggregate over everything in the file, not "how has the
  guardrail trigger rate changed over the last N batches." Would need a
  `batch_id` column and `GROUP BY`.
- **The repeated-identical-`(action, action_input)` circuit breaker**
  (Phase 2 Fix 2, carried through Phases 3, 4, 5) is STILL not
  implemented.
- **`memory/pinecone_store.py` was not re-verified against a live index
  this phase** — Phase 4's live verification is the last confirmed-
  working state; nothing in Phase 5 touched that path.

**Phase 5 is closed.**

---

## Carried-forward items for Phase 6 (Eval Harness)

- **Add a resilience wrapper around the `agent` node's Groq call**
  (retry + graceful degrade, mirroring `memory/resilience.py` and
  `memory/nodes.py`'s existing pattern) — hit twice live this phase via
  two different Groq failure modes (429, 503), currently unhandled.
- **Give crashed runs an explicit `status="error"` row** in the metrics
  store instead of a silently dangling, never-closed entry.
- Note in `observability/metrics_store.py` (comment, not a behavior
  change) that `destructive_guardrail` timing rows are per node
  invocation, not per logical action, due to interrupt/resume
  re-invocation — so a future reader doesn't misread the count as 1:1.
- The repeated-identical-`(action, action_input)` circuit breaker
  (Phase 2 Fix 2, carried through Phases 3–5) is still open.
- Consider whether the eval harness should read from
  `observability/metrics_store.py` directly (e.g. "eval run X had a
  95th-percentile latency regression vs. the last batch") rather than
  building a separate metrics system — `MetricsStore` is generic enough
  to accept eval runs as more rows if a `batch_id`/`eval_id` column is
  added.
- Per-action (not just per-run) guardrail/HITL rate, and dashboard
  history across multiple batches, are both real gaps if a future phase
  needs finer-grained reporting.
- `memory/writer.py`'s key-consistency limitation (Phase 4) is still
  open — now with live evidence (3 near-duplicate episodic entries in
  one retrieval) rather than just a theoretical risk.
- Consider a durable outbox/retry-queue for memory writes that fail
  after `memory/resilience.py`'s retries are exhausted — not done as of
  Phase 5.
- Add `pinecone` (and a proper dependency file, if one doesn't exist
  yet) to whatever CI/build process Phase 6 touches.