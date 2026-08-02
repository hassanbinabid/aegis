# Reconnecting Aegis to the real (live) Notion MCP server

Phase 2 was built and verified against `fake_notion_server/server.py` — a
local server that speaks the real MCP protocol but serves fixture data —
because this dev sandbox has no network path to Notion and no Notion
integration token. `agent/mcp_client.py` was written so switching to the
live server is a **config change only**; nothing in `agent/graph.py`,
`agent/tools.py`, `agent/mcp_schemas.py`, or `agent/llm.py` needs to
change.

## Steps

1. **Create a Notion internal integration**
   Go to https://www.notion.so/profile/integrations → "New integration".
   Give it a name (e.g. "Aegis"). Copy the integration secret
   (`ntn_...`).

2. **Share the 3 target databases with the integration**
   In Notion, open each of the content-calendar, lesson-notes, and
   student-FAQ databases → "..." menu → "Connect to" → select the Aegis
   integration. Tools can't see anything not explicitly shared with them.

3. **Scope the integration's capabilities**
   On the integration's "Configuration" tab, grant only what's needed. For
   the 3 Phase 2 tasks (all read-only), "Read content" is sufficient — do
   NOT grant "Insert/Update content" or "Read comments"-adjacent write
   scopes beyond what's needed. (Phase 3 guardrails will likely want to
   re-derive the tool allow-list partly from what the integration token
   itself can even do, as a second layer under `agent/tool_policy.py`.)

4. **Set the token as an environment variable**
   ```bash
   export NOTION_TOKEN="ntn_xxx..."
   ```

5. **Flip the live-server flag**
   ```bash
   export AEGIS_USE_LIVE_NOTION_MCP=true
   ```
   `agent/mcp_client.py` reads this at import time and switches
   `MCP_SERVER_PARAMS` from launching `fake_notion_server/server.py` to
   launching the real server via:
   ```
   npx -y @notionhq/notion-mcp-server
   ```
   (requires Node/npx on PATH — `npx` will fetch the package on first run).

6. **Re-run tool discovery and sanity-check the real tool names**
   The real makenotion/notion-mcp-server (v2.x, Notion API 2025-09-03 /
   2026-03-11) exposes tools including `query-data-source`,
   `retrieve-page-markdown`, `get-comments`, `post-page`,
   `update-page-markdown`, `move-page` — the fake server's 3 tools
   (`query-data-source`, `retrieve-page-markdown`, `get-comments`) were
   named and schema-shaped to match these exactly, but the real server's
   `input_schema` may carry additional optional fields (filters, sorts,
   pagination) that the fixture server didn't bother modeling. Run:
   ```bash
   python3 -c "
   import asyncio
   from agent.mcp_client import MCPToolClient
   async def m():
       async with MCPToolClient() as c:
           for t in await c.list_tools():
               print(t.name, t.inputSchema)
   asyncio.run(m())
   "
   ```
   and diff the printed schemas against what's hand-coded in
   `agent/mcp_schemas.py`'s `RESPONSE_SCHEMAS` (those are hand-written
   response models, NOT auto-discovered — a live-server response with
   extra fields will validate fine since `BaseModel` ignores unrecognized
   fields by default on parse, but a response *missing* an expected field,
   or a genuinely different shape, will surface as a validation-error
   Observation — that's the point, but expect to spend a little time here
   confirming the hand-written response models actually match the real
   payloads before trusting them unattended).

7. **Update `agent/tool_policy.py`'s data-source IDs**
   The fake server's `query-data-source` accepts friendly names
   (`"content-calendar"`, `"lesson-notes"`, `"student-faq"`) as
   `data_source_id`. Real Notion data source IDs are UUIDs you'll get from
   `notion-search` or from the database URL. Update the 3 real IDs
   wherever tasks reference them (currently hardcoded in
   `scripts/run_agent.py`'s docstring examples and the fixture data in
   `fake_notion_server/server.py`).

8. **Re-run the 3 tasks for real**
   ```bash
   python scripts/run_agent.py content_calendar_lookup "List content pieces due this week"
   python scripts/run_agent.py lesson_qa_summary "Summarize the Q&A thread on <real page id>"
   python scripts/run_agent.py newsletter_readiness_check "Check whether <real page id> is ready to publish"
   ```

## What to watch for on first live run

- `GROQ_API_KEY` also needs to be set (unrelated to Notion, but this
  sandbox couldn't reach Groq's API either — see AEGIS_HANDOFF.md). This
  was true in Phase 1 too and is unrelated to this MCP change.
- The live server's actual response payloads may nest data differently
  than the fixture (e.g. Notion's real `query-data-source` results
  usually come back as full page objects with `properties`, not the flat
  `{"id","title","status",...}` shape the fixture used) — expect to
  revise `agent/mcp_schemas.py`'s `RESPONSE_SCHEMAS` once you see one real
  payload, not before.
