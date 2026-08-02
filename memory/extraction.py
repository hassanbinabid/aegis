"""
Phase 4 — Memory Writer's extraction step: one Groq call, made after
`final_answer` is set, that decides what (if anything) from this run is
worth persisting to long-term memory.

Deliberately a SEPARATE Groq call/schema from agent/llm.py's
get_next_react_decision, not a repurposing of it — this is a "look back
at the whole transcript and summarize" task, not a "decide the next ReAct
step" task, and giving it its own small Pydantic schema keeps the two
concerns (act vs. remember) from getting tangled the way Phase 2's
handoff already warned about for prompt-vs-structural guardrails.

Same "fail loud, retry on invalid JSON" pattern as agent/llm.py, same
reason: a silently-malformed extraction would either write garbage to
memory or (worse) silently drop a real preference update.

Like agent/llm.py's get_next_react_decision, this makes a real Groq call
and is NOT exercised against live Groq in this sandbox (no network path
to api.groq.com here either). tests/test_memory.py monkeypatches
`memory.writer.extract_memory_updates` with a scripted stand-in, exactly
the way tests/test_guardrails.py monkeypatches
`agent.graph.get_next_react_decision`.
"""

from __future__ import annotations

import json
import os

from dotenv import load_dotenv
from groq import Groq
from groq import BadRequestError as GroqBadRequestError
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

from agent.state import ReActStepDict

DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
MAX_JSON_RETRIES = 1


class ExtractedSlotFact(BaseModel):
    """One preference or entity fact. `key` is the free-text slot name
    the LLM chooses (e.g. "tone_voice", "posting_cadence", "course:ml-
    101") — memory/records.py's normalize_key() is what actually makes it
    collision-safe/deterministic downstream, so the LLM doesn't need to
    get the exact normalization right, just a stable, descriptive name."""

    key: str
    category: str
    text: str


class ExtractedEpisodicEntry(BaseModel):
    text: str
    category: str = "publish_decision"


class MemoryExtractionResult(BaseModel):
    preferences: list[ExtractedSlotFact] = Field(default_factory=list)
    entities: list[ExtractedSlotFact] = Field(default_factory=list)
    episodic: list[ExtractedEpisodicEntry] = Field(default_factory=list)


_EXTRACTION_SYSTEM_PROMPT = """You just finished one run of Aegis, an AI \
agent that handles Notion content-operations tasks for a course creator/ \
educator. Read the task, the step-by-step transcript, and the final \
answer below, then decide what (if anything) is worth remembering for \
NEXT time you help this same user.

Extract three kinds of things, each optional (return empty lists if none \
apply — do not invent facts that aren't actually supported by the \
transcript):

1. "preferences" — durable voice/tone/formatting/cadence preferences the \
user stated or clearly implied (e.g. "always use a casual, upbeat tone", \
"newsletters go out on Fridays"). Give each a short, stable `key` \
(e.g. "tone_voice", "posting_cadence") and a one-sentence `text`.

2. "entities" — recurring named things worth remembering: course names, \
recurring topics, audience segments, collaborators. Give each a `key` \
that includes the entity type (e.g. "course:ml-101", \
"collaborator:sara-khan") and a one-sentence `text` describing it.

3. "episodic" — 0 or 1 short summaries of the actual action/decision \
taken this run (e.g. "Published newsletter #47 after human confirmation", \
"Looked up this week's content calendar; nothing was due"). Keep it \
factual and brief.

Respond with ONLY a JSON object matching this shape:
{"preferences": [{"key": "...", "category": "...", "text": "..."}], \
"entities": [{"key": "...", "category": "...", "text": "..."}], \
"episodic": [{"text": "...", "category": "..."}]}"""


def _build_transcript(
    task: str, scratchpad: list[ReActStepDict], final_answer: str | None
) -> str:
    lines = [f"Task: {task}", ""]
    for i, step in enumerate(scratchpad, start=1):
        lines.append(
            f"Step {i} — Action: {step['action']}, "
            f"Input: {json.dumps(step['action_input'])}, "
            f"Observation: {step['observation']}"
        )
    lines.append("")
    lines.append(f"Final answer: {final_answer}")
    return "\n".join(lines)


def _is_json_validate_failure(error: GroqBadRequestError) -> bool:
    """See agent/llm.py's identical helper for the full rationale — same
    Groq server-side 400 (error.code == 'json_validate_failed') observed
    against openai/gpt-oss-120b in Phase 5 batch testing, duplicated here
    rather than imported since agent/llm.py and this module are
    deliberately kept as separate, independent Groq call sites (see
    module docstring)."""
    body = error.body
    if not isinstance(body, dict):
        return False
    return body.get("error", {}).get("code") == "json_validate_failed"


def extract_memory_updates(
    task: str,
    scratchpad: list[ReActStepDict],
    final_answer: str | None,
    model: str = DEFAULT_MODEL,
) -> MemoryExtractionResult:
    """Real Groq call — see module docstring for why this is its own
    schema/call rather than reusing agent/llm.py's ReAct decision call."""
    client = Groq()
    transcript = _build_transcript(task, scratchpad, final_answer)
    messages = [
        {"role": "system", "content": _EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": transcript},
    ]

    last_error: Exception | None = None
    for _attempt in range(MAX_JSON_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.2,
            )
        except GroqBadRequestError as e:
            if not _is_json_validate_failure(e):
                raise
            last_error = e
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous response failed Groq's JSON "
                        "structured-output validation before it could "
                        "even be returned. Re-emit ONLY a single valid "
                        "JSON object matching the required schema, "
                        "nothing else — no markdown, no commentary."
                    ),
                }
            )
            continue

        raw_content = response.choices[0].message.content
        try:
            parsed = json.loads(raw_content)
            return MemoryExtractionResult.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError) as e:
            last_error = e
            messages.append({"role": "assistant", "content": raw_content})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "That response did not match the required JSON "
                        f"schema. Error: {e}\n\nRe-emit ONLY the corrected "
                        "JSON object, nothing else."
                    ),
                }
            )

    raise RuntimeError(
        f"Groq failed to produce a schema-valid memory extraction after "
        f"{MAX_JSON_RETRIES + 1} attempts. Last error: {last_error}. "
        f"Falling back to writing only the episodic log entry is the "
        f"caller's responsibility (see memory/writer.py)."
    )

