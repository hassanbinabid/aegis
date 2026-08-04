# Aegis Demo Workspace — Seed Script Setup

## Prerequisites (do these in Notion first, if not already done)
1. Create a new, separate Notion workspace (e.g. "Aegis Demo") — NOT your personal "Hassan's Space"
2. Create an integration at notion.so/my-integrations, associated with that new workspace
3. Copy its Internal Integration Token
4. Create a page inside the demo workspace called "Aegis Demo Root"
5. On that page: `•••` → Connections → add your integration
6. Copy the page ID from its URL (the 32-char string, with or without dashes, right before any `?v=` query param)

## PowerShell setup

```powershell
cd path\to\aegis-deploy
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `.env` in this same folder (do NOT commit this file):

```
NOTION_TOKEN=ntn_your_token_here
NOTION_ROOT_PAGE_ID=your_root_page_id_here
```

Run it:

```powershell
python seed_demo_workspace.py
```

## What it does

- Archives any previously-seeded "Content Briefs" / "Draft Posts" / "Editorial Calendar" databases under the root page (safe to re-run, no duplicates pile up)
- Creates 3 fresh databases with relations between them
- Seeds 7 content briefs, 5 draft posts, 10 editorial calendar entries — spanning past (published), present, and future (scheduled) dates relative to whenever you run it, so the data always looks "current"

## After seeding

Go check the "Aegis Demo Root" page in Notion — you should see the 3 databases with linked rows. If Word Count, Status colors, or relations look off, that's a schema issue in the script, not a Notion problem — paste me the error or a screenshot and I'll fix it.

Once this looks right, that Notion integration token is what goes into the deployed Aegis backend's env vars (D3/D4) — scoped only to this workspace, so a public demo instance can never see or touch your real data.
