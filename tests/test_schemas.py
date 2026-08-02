"""
Phase 2 — unit tests for agent/mcp_schemas.py's two validation directions,
independent of any live MCP connection or LLM call.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pydantic import ValidationError

from agent.mcp_schemas import validate_call_arguments, validate_tool_response

PASS, FAIL = "PASS", "FAIL"
_results = []


def _check(name, condition, detail=""):
    status = PASS if condition else FAIL
    _results.append((name, status))
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not condition else ""))


QUERY_SCHEMA = {
    "type": "object",
    "properties": {
        "data_source_id": {"type": "string"},
        "due_before": {"type": "string"},
    },
    "required": ["data_source_id"],
}

# 1. Valid args pass through.
try:
    validate_call_arguments("query-data-source", QUERY_SCHEMA, {"data_source_id": "content-calendar"})
    _check("valid args accepted", True)
except Exception as e:
    _check("valid args accepted", False, str(e))

# 2. Missing required field is rejected.
try:
    validate_call_arguments("query-data-source", QUERY_SCHEMA, {"due_before": "2026-08-01"})
    _check("missing required field rejected", False, "did not raise")
except ValidationError:
    _check("missing required field rejected", True)

# 3. Hallucinated/extra field is rejected (extra='forbid').
try:
    validate_call_arguments(
        "query-data-source", QUERY_SCHEMA,
        {"data_source_id": "content-calendar", "delete_everything": True},
    )
    _check("hallucinated extra field rejected", False, "did not raise")
except ValidationError:
    _check("hallucinated extra field rejected", True)

# 4. Valid response parses.
try:
    resp = validate_tool_response(
        "query-data-source",
        '{"data_source_id": "content-calendar", "results": [{"id": "cal-101"}]}',
    )
    _check("valid response parses", resp.data_source_id == "content-calendar")
except Exception as e:
    _check("valid response parses", False, str(e))

# 5. Non-JSON response is rejected.
try:
    validate_tool_response("query-data-source", "not json at all")
    _check("non-JSON response rejected", False, "did not raise")
except ValueError:
    _check("non-JSON response rejected", True)

# 6. Error-shaped response still validates (as ToolErrorResponse).
try:
    resp = validate_tool_response("query-data-source", '{"error": "unknown data source"}')
    _check("error-shaped response validates as error schema", resp.error == "unknown data source")
except Exception as e:
    _check("error-shaped response validates as error schema", False, str(e))

# 7. Response matching neither schema is rejected.
try:
    validate_tool_response("query-data-source", '{"totally": "unexpected shape"}')
    _check("malformed response rejected", False, "did not raise")
except ValueError:
    _check("malformed response rejected", True)

print("\n=== Summary ===")
n_pass = sum(1 for _, s in _results if s == PASS)
print(f"{n_pass}/{len(_results)} checks passed")
if n_pass != len(_results):
    sys.exit(1)

