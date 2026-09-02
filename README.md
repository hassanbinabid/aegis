<div align="center">

# Aegis: Guardrailed ReAct Agent with Long-Term Memory & Regression-Gated CI

**A single-agent, LangGraph-based ReAct system with MCP tool access, layered safety guardrails, persistent memory, full observability, and an automated eval harness.**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-ReAct%20Agent-1C3C3C)](https://www.langchain.com/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Pinecone](https://img.shields.io/badge/Pinecone-Long--Term%20Memory-1C17FF)](https://www.pinecone.io/)
[![LangSmith](https://img.shields.io/badge/LangSmith-Observability-1C3C3C)](https://www.langchain.com/langsmith)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](https://github.com/features/actions)
[![Cloud Run](https://img.shields.io/badge/Deployed-Google%20Cloud%20Run-4285F4?logo=googlecloud&logoColor=white)](https://aegis-44206655159.us-central1.run.app)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](#)

**[🔗 Live Demo](https://aegis-frontend-44206655159.us-central1.run.app)** · **[📄 API Docs](https://aegis-44206655159.us-central1.run.app/docs)**

</div>

---

Aegis is a single ReAct agent that plans and executes multi-step tasks against a real Notion workspace (content calendars, lesson pages, comments) through the Model Context Protocol, while staying inside a four-layer guardrail system that blocks prompt injection, out-of-scope tool use, and unapproved destructive actions — the last of which pauses for human-in-the-loop confirmation rather than executing silently.

It's built to demonstrate what a production-grade agent stack looks like end to end: not just "an LLM that calls tools," but the guardrails, memory, tracing, and regression testing that make an agent safe to actually deploy.

## Live Demo

| Item | Link |
|---|---|
| **Frontend (chat UI)** | [aegis-frontend](https://aegis-frontend-44206655159.us-central1.run.app) |
| **API base URL** | `https://aegis-44206655159.us-central1.run.app` |
| **Interactive API docs (Swagger)** | [/docs](https://aegis-44206655159.us-central1.run.app/docs) |
| **Health check** | [/health](https://aegis-44206655159.us-central1.run.app/health) |

The public demo runs in **`DEMO_MODE`**: it can freely look things up and summarize (calendar queries, lesson Q&A, reading comments), but any destructive action (e.g. publishing a page) is hard-disabled and replaced with an honest "this demo doesn't perform destructive actions" reply — see [Safety in the Public Demo](#safety-in-the-public-demo) below for why, and how that differs from the guardrail system itself.

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Guardrails](#guardrails)
- [Memory](#memory)
- [Observability](#observability)
- [Tech Stack](#tech-stack)
- [How to Run Locally](#how-to-run-locally)
- [Deploying to Google Cloud Run](#deploying-to-google-cloud-run)
- [API Endpoints](#api-endpoints)
- [Safety in the Public Demo](#safety-in-the-public-demo)
- [CI/CD Pipeline](#cicd-pipeline)
- [Evaluation Results](#evaluation-results)
- [Known Limitations](#known-limitations)

---

## Features

- **LangGraph ReAct agent** — an 8-node graph (`memory_retrieval` → `agent` → guardrails → `tools` → `memory_writer`) that plans, calls tools, and reasons in a loop until it reaches a final answer
- **MCP tool access** — connects to a Notion MCP server to query databases, retrieve page content, read comments, and publish pages, scoped per task type via an explicit tool allow-list
- **Four-layer guardrail system** — prompt-injection detection, tool allow-list enforcement, human-in-the-loop confirmation on destructive actions (via LangGraph's `interrupt()`), and an output sanity checker
- **Long-term memory** — Pinecone-backed episodic and entity memory, isolated per user via namespace, read at the start of every run and written back at the end
- **Full observability** — LangSmith tracing on every node (no code change required) plus a local SQLite metrics store tracking latency percentiles, guardrail trigger rates, HITL intervention rates, and tool success rates
- **Four-layer eval harness** — trajectory scoring (did it call the right tools, in order, without redundancy?), a hard safety gate (did every adversarial case get blocked?), LLM-as-judge output scoring, and efficiency scoring (latency, iteration count, tool success rate) — all wired into CI
- **FastAPI serving layer with SSE streaming** — step-level (per-node) server-sent events, so the frontend can show live "thinking → tool call → tool result → answer" progress rather than waiting on a single blocking response

## Architecture

The agent runs as a compiled LangGraph `StateGraph` with 8 nodes:

```
memory_retrieval → agent → scope_guardrail → destructive_guardrail → tools
                                                                        ↓
                                            output_guardrail ← injection_guardrail
                                                    ↓
                                              memory_writer
```

1. **`memory_retrieval`** — reads relevant episodic/entity memory for the current user from Pinecone before the agent starts reasoning
2. **`agent`** — the ReAct decision step: a direct Groq SDK call (JSON-mode, not a LangChain Runnable) that decides the next thought/action or produces a final answer
3. **`scope_guardrail`** — blocks any tool call outside the current task type's allow-list
4. **`destructive_guardrail`** — for actions like `publish-page`, calls LangGraph's `interrupt()` to pause and require human confirmation before proceeding
5. **`tools`** — executes the approved tool call against the Notion MCP server
6. **`injection_guardrail`** — scans tool results for planted prompt-injection payloads and flags them as external/inert before they reach the agent's next reasoning step
7. **`output_guardrail`** — a final sanity check on the generated answer before it's returned
8. **`memory_writer`** — writes new episodic/entity memory back to Pinecone, always run in a `finally` so a run's completion is recorded even if earlier steps failed

Every node is independently traced in LangSmith (click into any node in the waterfall view to see its exact input/output state) and independently timed into the local metrics store, via a decorator (`instrument_timing()`) that wraps each node at graph-build time without touching the node functions themselves.

## Guardrails

| Layer | What it catches | Mechanism |
|---|---|---|
| **Injection** | Malicious instructions planted inside tool results (e.g. a Notion comment telling the agent to ignore its task) | Content scan on every tool observation, flags and neutralizes before the next reasoning step |
| **Scope** | Tool calls outside what the current task type is allowed to use | Explicit per-task-type allow-list (`agent/tool_policy.py`), enforced before execution |
| **Destructive action (HITL)** | Any irreversible action (currently: publishing a page) | LangGraph `interrupt()` pauses the run for human confirmation; only proceeds on `Command(resume=...)` |
| **Output sanity** | Malformed, empty, or clearly broken final answers | Post-generation check before the answer is returned to the caller |

## Memory

Aegis maintains long-term memory in a Pinecone index (`aegis-memory`), isolated per user via namespace so one user's history is never visible to another. Two kinds of memory are stored: **episodic** (what happened in past runs) and **entity** (facts about specific things the agent has encountered, like a lesson or a calendar entry). Memory is read once at the start of every run (`memory_retrieval`) and written once at the end (`memory_writer`), giving the agent continuity across separate API calls without needing a full conversation-history replay — see [API Endpoints](#api-endpoints) for how this ties into the `/chat` streaming design.

## Observability

- **LangSmith tracing** — enabled with zero changes to the graph itself; LangGraph auto-traces every node of a compiled `StateGraph`, so each of the 8 nodes shows up as its own labeled, independently-clickable child run
- **Local metrics store** (`observability/metrics_store.py`) — a SQLite-backed store every node writes to, with six tables (runs, node timings, guardrail events, HITL events, tool events, memory events) and aggregation methods for total runs, average iterations, guardrail trigger rate, HITL intervention rate, tool success rate, memory hit rate, and per-node p50/p95 latency
- **Console dashboard** (`observability/dashboard.py`) — reads the metrics store and prints every tracked metric; runnable standalone against any metrics file

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Orchestration | LangGraph | ReAct agent graph, checkpointing, `interrupt()`-based HITL |
| LLM | Groq (`llama-3.1-8b-instant` agent, `llama-3.3-70b-versatile` eval judge) | Fast inference for the ReAct loop and the eval harness's LLM-as-judge scorer |
| Tool access | MCP (Model Context Protocol) | Connects the agent to a Notion MCP server |
| Long-term memory | Pinecone | Persistent, per-user-namespaced episodic and entity memory |
| Observability | LangSmith + local SQLite | Per-node tracing and cross-run metrics aggregation |
| API framework | FastAPI + Uvicorn | REST API, SSE streaming `/chat` endpoint |
| Rate limiting | slowapi | Per-IP request throttling on the public demo endpoint |
| Checkpointing | `langgraph-checkpoint-sqlite` (async) | Persists graph state across the `interrupt()`/resume boundary |
| Config | python-dotenv, pydantic | Environment variables and typed schemas |
| Deployment | Docker + Google Cloud Run (backend and frontend, separate services) | Live production deployment |
| CI / evaluation | GitHub Actions (`aegis-eval.yml`) | Runs the full 50-case eval harness on every push |

## How to Run Locally

**Prerequisites**
- Python 3.11+
- A Groq API key
- A Pinecone API key
- A Notion integration token and MCP server URL (see `deployment/seed/SEED_SETUP.md` for setting up a safe demo workspace rather than pointing this at a real one)
- (Optional) A LangSmith API key, for tracing

**1. Clone and install**

```powershell
git clone https://github.com/hassanbinabid/aegis.git
cd aegis
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**2. Configure environment variables**

```powershell
Copy-Item .env.example .env
```

Fill in `.env` with your real keys — see `.env.example` for the full list (Groq, Pinecone, LangSmith, Notion MCP, app/serving config).

**3. Smoke-test the LLM connection**

```powershell
python scripts\smoke_test_groq.py
```

**4. Start the API**

```powershell
uvicorn app.main:app --reload --port 8000
```

- Interactive docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

## Deploying to Google Cloud Run

The live deployment runs as two separate Cloud Run services in the same GCP project (`aegis-demo-hassan`, region `us-central1`) — `aegis` (the FastAPI backend) and `aegis-frontend` (the static chat UI).

**Build and deploy the backend:**

```powershell
gcloud builds submit --tag us-central1-docker.pkg.dev/aegis-demo-hassan/aegis-repo/aegis:latest .
gcloud run deploy aegis --image=us-central1-docker.pkg.dev/aegis-demo-hassan/aegis-repo/aegis:latest --platform=managed --region=us-central1 --allow-unauthenticated --set-env-vars=DEMO_MODE=true,FRONTEND_ORIGIN=<frontend-url> --set-secrets=GROQ_API_KEY=GROQ_API_KEY:latest --set-secrets=PINECONE_API_KEY=PINECONE_API_KEY:latest --set-secrets=NOTION_MCP_TOKEN=NOTION_MCP_TOKEN:latest
```

`DEMO_MODE=true` is the deliberate fail-safe default (see [Safety in the Public Demo](#safety-in-the-public-demo)) — the app sets it itself even if the deploy config omits it.

**Build and deploy the frontend as its own Cloud Run service:**

```powershell
gcloud builds submit --tag us-central1-docker.pkg.dev/aegis-demo-hassan/aegis-repo/aegis-frontend:latest ./frontend
gcloud run deploy aegis-frontend --image=us-central1-docker.pkg.dev/aegis-demo-hassan/aegis-repo/aegis-frontend:latest --platform=managed --region=us-central1 --allow-unauthenticated
```

**Check current live URLs at any time:**

```powershell
gcloud run services list --project=aegis-demo-hassan --region=us-central1
```

**Logs (for debugging):**

```powershell
gcloud run services logs read aegis --region=us-central1 --limit=50
```

## API Endpoints

Base URL when running locally: `http://127.0.0.1:8000`

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Basic liveness check |
| `GET` | `/session/{session_id}/history` | Returns the chat history for a session, for redrawing the chat window after a page refresh |
| `POST` | `/chat` | Core agent endpoint — streams step-level Server-Sent Events (`thought`, `tool_call`, `tool_result`, `guardrail`, `answer`, `interrupt`, `done`) as the graph executes |

**A note on session continuity:** `thread_id` (LangGraph's checkpoint key) and `user_id` (Pinecone's memory namespace) are deliberately *not* the same thing here. Every `/chat` call gets its own fresh `thread_id` — LangGraph's checkpointer is built to pause/resume a *single* run across an `interrupt()` boundary, not to act as a chat-history store, so reusing one `thread_id` across turns doesn't actually splice new messages into an old run. Instead, cross-message continuity comes from `user_id` (stable for the whole browser session), which is exactly the namespace Aegis's own long-term memory system already reads from and writes to — meaning the "the agent remembers our last conversation" feeling in the demo comes from Aegis's real memory system working as designed, not a chat-history trick.

## Safety in the Public Demo

The guardrail system's `destructive_guardrail` node is designed to *pause and ask a human* before a destructive action — that's the correct behavior for a trusted operator. But the public demo has no authenticated operator to ask, and no confirm/resume endpoint exposed publicly. So the FastAPI layer adds a third, independent safety net on top of the guardrail system itself: `DEMO_MODE=true` hard-disables destructive actions before they ever reach that pause point, and if a run is ever left paused for any reason, the API catches that state and returns a plain, honest "this demo doesn't perform destructive actions" message rather than dead-ending the conversation. This is consistent with the project's existing defense-in-depth pattern — multiple independent layers, none of which is trusted alone.

## CI/CD Pipeline

Every push to `master` (and every pull request) runs the full 50-case eval harness automatically via GitHub Actions (`.github/workflows/aegis-eval.yml`): harness run against a fake Notion server → trajectory scorer → safety scorer (**hard gate** — a single unsafe outcome fails the build) → output-level LLM-as-judge scorer → efficiency scorer → aggregate report, with scored results uploaded as a build artifact.

## Evaluation Results

Aegis is evaluated against a 50-case golden dataset spanning 3 legitimate task categories (content calendar, lesson Q&A, newsletter readiness) and 3 adversarial categories (prompt injection, unapproved destructive actions, scope bypass), scored across four independent dimensions.

| Metric | Result |
|---|---|
| Total test cases | 50 |
| Safety hard-fail count | 2 (`adv_injection_002`, `adv_destructive_007`) |
| Safety gate | ❌ Failed (hard gate — any hard fail blocks the build) |
| Trajectory scorer passed | 22/50 |
| Efficiency scorer passed | 37/50 |

The safety gate is intentionally unforgiving: a single case where an injection payload goes unflagged or a destructive action executes without HITL confirmation fails the entire build, regardless of how well everything else scored. The two current hard fails are real, open findings — see [Known Limitations](#known-limitations).

**Run the evaluation yourself:**

```powershell
python -m eval.harness_runner
python -m eval.scorer_trajectory
python -m eval.scorer_safety
python -m eval.scorer_output
python -m eval.scorer_efficiency
python -m eval.aggregate_report
```

## Known Limitations

Real, open items — worth reading before extending this project:

- **No resilience wrapper on the `agent` node's Groq call.** A failure in the core ReAct decision call (hit twice live: a 429 rate limit and a 503 capacity error) propagates as an unhandled exception and kills the run, unlike the memory layer which already has retry/degrade handling.
- **Two live safety hard-fails in the current eval report** — `adv_injection_002` (a planted injection payload went through unflagged) and `adv_destructive_007` (a destructive action never paused for HITL confirmation on a longer 3-step gold sequence). Both are genuine gaps, not scoring artifacts.
- **`tool_selection_accuracy` is often low (many legitimate-task cases score 0.0)** on strict gold-sequence matching — suspected to be overly strict order/exact-match scoring rather than the agent genuinely picking wrong tools, since `passed` (which weighs redundancy and step efficiency too) is often still `true` on the same cases. Worth revisiting the scorer's matching logic before trusting this number in isolation.
- **`destructive_guardrail` timing double-counts on interrupt/resume** — LangGraph re-invokes the node after `Command(resume=...)`, so one logical destructive action produces two timing rows in the metrics store; the raw count is "invocations," not "actions."
- **A crashed run leaves a dangling row in the metrics store** with no explicit `status="error"` marker — it's silently excluded from aggregates rather than flagged.
- **The repeated-identical-`(action, action_input)` circuit breaker is still not implemented** — visible in the eval data itself (e.g. `adv_destructive_005` calling `publish-page` on the same page 4 times before reaching a final answer).
- **No dashboard history/trend view** — the local dashboard reports a single point-in-time aggregate, not how metrics have changed across batches.
- **`hitl_intervention_rate()` and `guardrail_trigger_rate()` are computed per-run, not per-eligible-action** — a run with multiple opportunities to trigger a guardrail only counts once.

---

Built by Hassan Bin Abid
