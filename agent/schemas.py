"""
Phase 2 — Pydantic schema that Groq's output must satisfy on every turn.

Phase 1 note this replaces: `ReActDecision.action` used to be a fixed
`Literal[...]` of hardcoded stub-tool names. That doesn't work anymore —
Phase 2's whole point is that tools come from MCP discovery, not from a
hardcoded list — so `action` is now a plain `str`, and which values are
actually valid is checked dynamically against the tool names the LLM was
shown for THIS call (see `build_react_decision_model` /
`schema_prompt_block`, both of which now take `available_tool_names`).

We still do NOT parse "Thought:/Action:" text with regex. Groq is called
with response_format={"type": "json_object"}; the raw JSON string it
returns is validated against a per-call decision model. If validation
fails (including "action" not being one of the tools we actually showed
it), the caller (llm.py) retries with the error fed back to the model.

Per-tool `action_input` validation against the tool's OWN input schema
(from MCP `tools/list`) happens separately in `agent/mcp_schemas.py`, right
before the MCP call — this module only validates the *shape* of the
decision (thought/action/action_input as a generic dict), not each tool's
specific argument keys.
"""

from typing import Any

from pydantic import BaseModel, Field, field_validator


class ReActDecision(BaseModel):
    """A single Thought -> Action -> Action Input decision from the LLM."""

    thought: str = Field(
        ...,
        min_length=1,
        description="The model's private reasoning about what to do next.",
    )
    action: str = Field(
        ...,
        description=(
            "Either 'final_answer', or the name of one of the MCP tools "
            "shown in this turn's available-tools list."
        ),
    )
    action_input: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Arguments for the action. For a real MCP tool, this must "
            "match that tool's own input schema (shown alongside it). "
            "For final_answer: {'answer': str}."
        ),
    )

    @field_validator("action_input")
    @classmethod
    def _final_answer_must_have_answer_key(
        cls, v: dict[str, Any], info
    ) -> dict[str, Any]:
        if info.data.get("action") == "final_answer" and "answer" not in v:
            raise ValueError(
                "action_input must contain an 'answer' key when action is "
                "'final_answer'"
            )
        return v


def build_react_decision_model(available_tool_names: tuple[str, ...]) -> type[BaseModel]:
    """Build a per-call subclass of ReActDecision whose `action` field is
    constrained to exactly {available_tool_names} + 'final_answer'.

    Done via subclassing + a validator (rather than a Literal, since
    Literal needs a fixed set of values at class-definition time and this
    set changes every call depending on which tools got discovered/
    allow-listed for the current task_type).
    """
    allowed = set(available_tool_names) | {"final_answer"}

    class _ScopedReActDecision(ReActDecision):
        @field_validator("action")
        @classmethod
        def _action_must_be_available(cls, v: str) -> str:
            if v not in allowed:
                raise ValueError(
                    f"action '{v}' is not one of the tools available this "
                    f"turn: {sorted(allowed)}"
                )
            return v

    _ScopedReActDecision.__name__ = "ScopedReActDecision"
    return _ScopedReActDecision


def schema_prompt_block(tool_descriptions: list[dict[str, Any]]) -> str:
    """Human-readable schema + tool-list description injected into the
    Groq system prompt. `tool_descriptions` is a list of
    {"name", "description", "input_schema"} dicts for the tools THIS task
    is allowed to use this turn (already filtered by the task-scoped
    allow-list in agent/tool_policy.py) — this is the "wire MCP discovery
    into Action-selection" requirement: the LLM only ever sees real,
    currently-available tools and their real argument schemas, never a
    hardcoded list.
    """
    tools_block_lines = []
    for tool in tool_descriptions:
        tools_block_lines.append(
            f"- \"{tool['name']}\": {tool['description']}\n"
            f"  action_input schema: {tool['input_schema']}"
        )
    tools_block = "\n".join(tools_block_lines) if tools_block_lines else "(none available)"

    action_names = ", ".join([t["name"] for t in tool_descriptions] + ["final_answer"])

    return f"""You must respond with ONLY a single JSON object (no markdown
fences, no prose before or after it) matching this exact shape:

{{
  "thought": "<your private reasoning as a string>",
  "action": "<one of: {action_names}>",
  "action_input": {{...}}
}}

Available tools for this task (call one by exact name in "action", and
give "action_input" matching its schema below):
{tools_block}

For "final_answer" -> action_input must be {{"answer": "<final answer text>"}}.

Only use "final_answer" once you actually have enough information from
prior Observations to answer the task. Do not invent Observations —
they will be provided to you after each Action you take. Once a tool's
Observation answers the task, respond with final_answer immediately —
do not invent an extra "verification" step."""
