"""
Aegis FastAPI entrypoint — deployment D2 Part 3 / D3 groundwork.

Design notes worth reading before touching this file:

1. THREAD_ID vs USER_ID — these are deliberately NOT the same thing here,
   which is a correction from the original deployment-handoff plan (which
   assumed thread_id = session_id for the whole conversation). Reading
   agent/state.py + agent/graph.py's new_initial_state() shows AgentState
   models ONE task run — a single `task` string plus a scratchpad that
   accumulates ReAct steps toward THAT task's final_answer. There's no
   "conversation so far" field, so there's no clean way to keep appending
   new user messages onto an already-`status: done` LangGraph checkpoint —
   invoking the graph again on the same thread_id with a fresh
   new_initial_state() just starts a new run on that thread, it does not
   splice a new message into the old scratchpad.

   So: every /chat call gets its OWN fresh thread_id (a random suffix per
   call) — this is what lets LangGraph's checkpointer still do its actual
   job (pause/resume a SINGLE run across the interrupt() boundary, exactly
   like scripts/run_agent.py's --resume flow), without pretending the
   checkpointer is a chat-history store, which it isn't built to be.

   Cross-message CONTINUITY instead comes from user_id, which IS stable
   for the whole browser session (`web-{session_id}`) — that's the
   Pinecone namespace Aegis's own Phase 4 memory system
   (memory/nodes.py's memory_retrieval/memory_writer) already reads/writes
   per run. This is arguably a nicer demo story than thread-based chat
   history anyway: it's Aegis's own long-term memory, working exactly as
   designed, that makes the conversation feel continuous — not an API
   trick.

   app/session_history.py is a THIRD, separate, small SQLite store that
   exists purely so the frontend can redraw the chat window after a
   refresh. It has no bearing on what the agent itself remembers.

2. TASK_TYPE is fixed to "newsletter_publish" for every request (see
   agent/tool_policy.py's TASK_TOOL_ALLOWLIST) — it's the superset of
   every other task_type's tools (query-data-source, retrieve-page-
   markdown, AND publish-page), so a visitor can naturally trigger
   calendar lookups, page/lesson reads, and a publish attempt, all from
   one fixed allow-list. Not exposed to the client at all.

3. STREAMING is step-level (per-node), not token-level. agent/llm.py's
   get_next_react_decision() calls the raw `groq` SDK directly with
   response_format={"type": "json_object"} — it is not a LangChain chat
   model Runnable, so astream_events()'s on_chat_model_stream never fires
   for it; there is nothing to hook token-by-token without modifying the
   already-tested Phase 2 LLM wrapper, which is out of scope here.
   graph.astream(..., stream_mode="updates") instead yields a frame each
   time a node finishes, which this file maps to friendly SSE event
   types (thought/tool_call/tool_result/guardrail/answer/interrupt/done).

4. INTERRUPT SAFETY NET — after every run, the DEFINITIVE check for
   "did this pause?" is `(await graph.aget_state(config)).next` (a
   non-empty tuple means the graph is paused), not anything parsed out of
   the stream itself. If a run is ever left paused — whether because
   DEMO_MODE's hard-disable (per AEGIS_DEPLOYMENT_HANDOFF.md's D2 Part 2)
   isn't actually present on this branch, or any future code path reaches
   interrupt() some other way — this API has no public confirm/resume
   endpoint, so a bare interrupt would otherwise dead-end the
   conversation with no way forward. Instead it's caught here and turned
   into a plain, honest "this demo doesn't perform destructive actions"
   reply. This is a third, independent layer on top of D2 Part 2's two
   (destructive_guardrail_node + execute_tool), consistent with the
   project's existing defense-in-depth pattern (guardrails/scope.py,
   agent/tool_policy.py's own docstring).
"""

from __future__ import annotations

import json
import os
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from agent.graph import build_graph, new_initial_state
from agent.mcp_client import MCPToolClient
from agent.state import ToolInfoDict
from agent.tool_policy import allowed_tools_for
from app.session_history import SessionHistoryStore
from memory.store import get_memory_store
from observability.metrics_store import DEFAULT_DB_PATH, MetricsStore
from observability.tracing import configure_langsmith

load_dotenv()

# Fail-safe default: if the deployment config doesn't explicitly set
# DEMO_MODE (that wiring is D3's job per AEGIS_DEPLOYMENT_HANDOFF.md),
# this app defaults it to "true" itself rather than "unset" — since this
# file's entire purpose IS the public demo server, failing safe
# (destructive actions blocked) beats failing open on a misconfiguration.
os.environ.setdefault("DEMO_MODE", "true")

FIXED_TASK_TYPE = "newsletter_publish"
CHECKPOINT_DB = os.environ.get("AEGIS_CHECKPOINT_DB", "aegis_api_checkpoints.sqlite")
SESSION_HISTORY_DB = os.environ.get(
    "AEGIS_SESSION_HISTORY_DB", "aegis_session_history.sqlite"
)
INTERRUPT_FALLBACK_MESSAGE = (
    "This is a public demo instance, so destructive or publishing actions "
    "are disabled here — I can look things up and summarize, but I won't "
    "make changes to Notion from this environment."
)

# Rate limiting — this is a public demo endpoint with no auth, and every
# /chat call triggers real Groq/Pinecone/MCP calls, so an unthrottled
# endpoint is a direct cost/abuse exposure, not just a theoretical one.
# Keyed by client IP (not session_id) since slowapi's key_func runs
# before the request body is parsed. Overridable via env for local dev
# vs. deployment without touching code.
CHAT_RATE_LIMIT = os.environ.get("AEGIS_CHAT_RATE_LIMIT", "5/minute")
limiter = Limiter(key_func=get_remote_address)


class ChatRequest(BaseModel):
    session_id: str
    message: str


def _sse(event_type: str, content) -> str:
    return f"data: {json.dumps({'type': event_type, 'content': content})}\n\n"


@asynccontextmanager
async def lifespan(app: FastAPI):
    langsmith_enabled = configure_langsmith()
    print(f"[startup] langsmith tracing enabled: {langsmith_enabled}")
    print(f"[startup] DEMO_MODE={os.environ.get('DEMO_MODE')}")

    metrics_store = MetricsStore(db_path=os.environ.get("AEGIS_METRICS_DB", DEFAULT_DB_PATH))
    memory_store = get_memory_store()

    # Held open for the app's lifetime, mirroring scripts/run_agent.py's
    # `async with` usage — re-opening either per-request would mean
    # redoing MCP tool discovery (tools/list) on every single chat
    # message, which is wasteful and could let available_tools drift
    # mid-conversation.
    async with AsyncSqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer, \
            MCPToolClient() as mcp_client:
        discovered = await mcp_client.list_tools()
        allowed = allowed_tools_for(FIXED_TASK_TYPE)
        available_tools: list[ToolInfoDict] = [
            {
                "name": t.name,
                "description": t.description or "",
                "input_schema": t.inputSchema or {},
            }
            for t in discovered
            if t.name in allowed
        ]
        print(
            f"[startup] task_type='{FIXED_TASK_TYPE}' -> tools available to "
            f"the demo agent: {[t['name'] for t in available_tools]}"
        )

        graph = build_graph(
            checkpointer=checkpointer,
            mcp_client=mcp_client,
            memory_store=memory_store,
            metrics_store=metrics_store,
        )

        app.state.graph = graph
        app.state.available_tools = available_tools
        app.state.session_history = SessionHistoryStore(db_path=SESSION_HISTORY_DB)

        yield
        # AsyncSqliteSaver / MCPToolClient close themselves on exiting
        # this `async with` block.


app = FastAPI(title="Aegis", version="0.1.0", lifespan=lifespan)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# NOTE: set FRONTEND_ORIGIN explicitly in the deployment config once the
# static frontend's real URL is known (D4). Left permissive by default
# only so local frontend development isn't blocked before that URL
# exists — a public "*" origin on a live deployment means any site could
# drive Groq/Notion calls through this endpoint, which is fine for a
# short-lived demo but shouldn't be the final state.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.environ.get("FRONTEND_ORIGIN", "*")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "aegis"}


@app.get("/session/{session_id}/history")
def get_session_history(session_id: str) -> list[dict]:
    return app.state.session_history.history(session_id)


@app.post("/chat")
@limiter.limit(CHAT_RATE_LIMIT)
async def chat(request: Request, req: ChatRequest) -> StreamingResponse:
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")

    session_history: SessionHistoryStore = app.state.session_history
    session_history.append(req.session_id, "user", req.message)

    async def event_stream():
        graph = app.state.graph
        user_id = f"web-{req.session_id}"
        thread_id = f"web-{req.session_id}-{uuid.uuid4().hex[:10]}"
        config = {"configurable": {"thread_id": thread_id}}

        initial_state = new_initial_state(
            task=req.message,
            task_type=FIXED_TASK_TYPE,
            available_tools=app.state.available_tools,
            user_id=user_id,
        )

        try:
            async for step in graph.astream(
                initial_state, config=config, stream_mode="updates"
            ):
                for node_name, delta in step.items():
                    if not delta:
                        continue  # guardrail no-op pass-through, nothing to show

                    if node_name == "memory_retrieval":
                        continue  # internal; nothing user-facing to stream

                    if node_name == "agent":
                        last = delta["scratchpad"][-1]
                        if last["action"] == "final_answer":
                            continue  # surfaced via the authoritative
                            # final-state check below, not from here
                        yield _sse("thought", last["thought"])
                        yield _sse(
                            "tool_call",
                            {"action": last["action"], "action_input": last["action_input"]},
                        )
                        continue

                    if node_name in (
                        "scope_guardrail",
                        "destructive_guardrail",
                        "output_guardrail",
                        "injection_guardrail",
                    ):
                        last = delta["scratchpad"][-1]
                        if last["observation"]:
                            yield _sse("guardrail", last["observation"])
                        continue

                    if node_name == "tools":
                        last = delta["scratchpad"][-1]
                        observation = last["observation"] or ""
                        yield _sse("tool_result", observation[:500])
                        continue

                    # memory_writer and anything else: no dedicated frame

            # Authoritative outcome check — see module docstring point 4.
            state = await graph.aget_state(config)
            if state.next:
                assistant_text = INTERRUPT_FALLBACK_MESSAGE
                yield _sse("interrupt", assistant_text)
            else:
                assistant_text = state.values.get("final_answer") or (
                    "I wasn't able to reach a final answer for that."
                )
                yield _sse("answer", assistant_text)

            session_history.append(req.session_id, "assistant", assistant_text)
            yield _sse("done", None)

        except Exception as exc:  # noqa: BLE001 — deliberately broad: this
            # is the stream's last line of defense. Headers are already
            # committed once streaming starts, so a raised exception here
            # can't become a clean 500 — it must become an `error` frame
            # instead, and never leak internals to a public endpoint.
            print(f"[chat error] session={req.session_id}: {exc!r}")
            yield _sse("error", "Something went wrong processing that message.")
            yield _sse("done", None)

    return StreamingResponse(event_stream(), media_type="text/event-stream")
