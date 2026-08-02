"""
Phase 2 — Schema validation for MCP tool calls, both directions.

Two separate concerns, both required by the Phase 2 spec:

1. CALL ARGUMENTS: before we ever send `action_input` to the MCP server,
   validate it against a Pydantic model built dynamically from the
   *tool's own* `inputSchema` (as returned by `tools/list`). We don't hand-
   write one schema per tool here — the whole point of MCP tool discovery
   is that tool schemas come FROM the server, not from us — so
   `build_args_model()` translates a (reasonably simple) JSON Schema object
   into a Pydantic model at runtime.

2. RESPONSES: MCP tool responses are just "text content" as far as the
   protocol is concerned — there's no equivalent server-declared output
   schema to discover. So response shape is validated against Pydantic
   models we DO hand-write, one per real tool this project actually calls
   (`RESPONSE_SCHEMAS` below). A response that isn't valid JSON, or is
   valid JSON but doesn't match, is surfaced as a validation-error
   Observation rather than silently passed through — same "fail loud, not
   silent" philosophy as llm.py's ReActDecision validation in Phase 1.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model, ValidationError

# --------------------------------------------------------------------- #
# 1. Dynamic argument-schema construction from a tool's JSON Schema
# --------------------------------------------------------------------- #

_JSON_TYPE_MAP: dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def build_args_model(tool_name: str, input_schema: dict[str, Any]) -> type[BaseModel]:
    """Translate an MCP tool's `inputSchema` (JSON Schema, object type)
    into a Pydantic model, so we can validate `action_input` against it
    before making the call.

    This purposely only handles the shape MCP tool schemas actually use in
    practice (a flat object of primitive-typed properties plus a
    `required` list) rather than the full JSON Schema spec — real Notion
    MCP tool schemas are flat like this. Anything with a type that isn't
    in `_JSON_TYPE_MAP` falls back to `Any` rather than erroring, since
    under-constraining is safer here than crashing on a tool we haven't
    seen before.
    """
    properties: dict[str, Any] = input_schema.get("properties", {}) or {}
    required: set[str] = set(input_schema.get("required", []) or [])

    fields: dict[str, Any] = {}
    for prop_name, prop_schema in properties.items():
        py_type = _JSON_TYPE_MAP.get(prop_schema.get("type"), Any)
        description = prop_schema.get("description", "")
        if prop_name in required:
            fields[prop_name] = (
                py_type,
                Field(..., description=description),
            )
        else:
            fields[prop_name] = (
                Optional[py_type],
                Field(default=None, description=description),
            )

    model_name = "".join(part.capitalize() for part in tool_name.split("-")) + "Args"
    # extra="forbid" so a hallucinated/misspelled arg from the LLM is
    # caught here rather than silently dropped by MCP or crashing the tool.
    model = create_model(
        model_name,
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )
    return model


def validate_call_arguments(
    tool_name: str, input_schema: dict[str, Any], action_input: dict[str, Any]
) -> dict[str, Any]:
    """Validate `action_input` against the tool's discovered schema.

    Returns the validated (and coerced, e.g. int->str only if declared as
    str) dict on success. Raises pydantic.ValidationError on failure —
    callers should catch this and turn it into an Observation rather than
    letting a malformed call reach the MCP server at all.
    """
    model = build_args_model(tool_name, input_schema)
    validated = model.model_validate(action_input)
    return validated.model_dump(exclude_none=True)


# --------------------------------------------------------------------- #
# 2. Hand-written response schemas, one per real tool this project calls
# --------------------------------------------------------------------- #


class ContentCalendarRow(BaseModel):
    id: str
    title: str
    status: str
    due_date: str
    channel: str


class QueryDataSourceResponse(BaseModel):
    data_source_id: str
    results: list[dict[str, Any]] = Field(default_factory=list)


class PageMarkdownResponse(BaseModel):
    title: str
    markdown: str
    # Present only for the newsletter page in our fixture; optional so the
    # same model covers lesson pages and newsletter pages alike.
    status: Optional[str] = None
    scheduled_send_date: Optional[str] = None


class CommentRow(BaseModel):
    author: str
    text: str


class CommentsResponse(BaseModel):
    page_id: str
    comments: list[CommentRow] = Field(default_factory=list)


class PublishPageResponse(BaseModel):
    page_id: str
    status: str


class ToolErrorResponse(BaseModel):
    """Some tool calls come back as a valid-JSON error payload rather than
    an MCP-protocol-level error (e.g. 'unknown page_id'). This is still a
    *valid* Observation — the agent should see it and reason about it, not
    have Aegis crash on it."""

    error: str


RESPONSE_SCHEMAS: dict[str, type[BaseModel]] = {
    "query-data-source": QueryDataSourceResponse,
    "retrieve-page-markdown": PageMarkdownResponse,
    "get-comments": CommentsResponse,
    "publish-page": PublishPageResponse,
}


def validate_tool_response(tool_name: str, raw_text: str) -> BaseModel:
    """Parse + validate a tool's raw text response.

    Tries the tool's success schema first; if that fails, tries the
    generic error schema (some valid Observations are just
    `{"error": "..."}`); if BOTH fail, raises ValueError so the caller can
    surface a validation-failure Observation instead of feeding
    unvalidated text back into the ReAct loop.
    """
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Tool '{tool_name}' response was not valid JSON: {e}"
        ) from e

    success_model = RESPONSE_SCHEMAS.get(tool_name)
    errors: list[str] = []

    if success_model is not None:
        try:
            return success_model.model_validate(parsed)
        except ValidationError as e:
            errors.append(f"did not match {success_model.__name__}: {e}")

    try:
        return ToolErrorResponse.model_validate(parsed)
    except ValidationError as e:
        errors.append(f"did not match ToolErrorResponse: {e}")

    raise ValueError(
        f"Tool '{tool_name}' response matched neither its success schema "
        f"nor the generic error schema: {'; '.join(errors)}"
    )
