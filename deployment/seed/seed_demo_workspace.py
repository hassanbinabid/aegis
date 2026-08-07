"""
Aegis Demo — Notion Seed Script
================================
Populates a dedicated demo Notion workspace with synthetic content-ops
data: Content Briefs, Draft Posts, and an Editorial Calendar, linked
by relations so the agent has realistic multi-hop context to reason over.

IDEMPOTENT: safe to re-run. On each run it archives any existing
databases (by title) under the root page before recreating them fresh.
This is the "clear + reseed" pattern — running it twice gives you the
same clean state, not duplicates.

SCOPE: This script talks to the Notion API directly via `notion-client`.
It does NOT go through the Aegis agent, MCP server, or any agent
guardrail code. It's a standalone provisioning tool, deliberately
decoupled from the live agent so it can't be affected by (or affect)
agent behavior.

NOTE ON NOTION API VERSION (2025-09-03+): Databases are now containers
for one or more "data sources" — the actual schema/properties live on
the data source, not the database shell. This script creates each
database with an initial data source (via `initial_data_source`) and
then creates pages against that data source's ID, not the database ID.

Requirements:
    pip install notion-client python-dotenv

.env file (same directory, NOT committed — this is exactly the kind
of secret that caused the earlier .env incident):
    NOTION_TOKEN=secret_xxx_or_ntn_xxx      # integration token, scoped to the DEMO workspace only
    NOTION_ROOT_PAGE_ID=xxxxxxxx-xxxx-...   # the "Aegis Demo Root" page ID, shared with the integration

Usage:
    python seed_demo_workspace.py
"""

import os
import sys
from datetime import date, timedelta

from dotenv import load_dotenv
from notion_client import Client
from notion_client.errors import APIResponseError

load_dotenv()

NOTION_TOKEN = os.environ.get("NOTION_TOKEN")
ROOT_PAGE_ID = os.environ.get("NOTION_ROOT_PAGE_ID")

if not NOTION_TOKEN or not ROOT_PAGE_ID:
    print("ERROR: NOTION_TOKEN and NOTION_ROOT_PAGE_ID must be set in .env")
    sys.exit(1)

notion = Client(auth=NOTION_TOKEN)

TODAY = date.today()

DB_TITLES = {
    "briefs": "Content Briefs",
    "drafts": "Draft Posts",
    "calendar": "Editorial Calendar",
}


# ---------------------------------------------------------------------------
# Step 0: Clear existing seeded databases (idempotency)
# ---------------------------------------------------------------------------

def clear_existing_databases():
    print("Checking for existing seeded databases to clear...")
    children = notion.blocks.children.list(block_id=ROOT_PAGE_ID)["results"]
    archived_count = 0
    for block in children:
        if block["type"] != "child_database":
            continue
        title = block["child_database"]["title"]
        if title in DB_TITLES.values():
            try:
                # Archiving the database (container) archives it and its data sources.
                notion.databases.update(database_id=block["id"], archived=True)
                print(f"  Archived old '{title}' database")
                archived_count += 1
            except APIResponseError as e:
                print(f"  WARNING: couldn't archive '{title}': {e}")
    if archived_count == 0:
        print("  Nothing to clear — clean slate.")


# ---------------------------------------------------------------------------
# Step 1: Create databases (order matters — relations point backward)
# ---------------------------------------------------------------------------

def _first_data_source_id(db_response):
    """Extract the data source ID from a databases.create() response.

    As of Notion API 2025-09-03, a database is a container for one or more
    data sources. A freshly created database has exactly one data source,
    whose ID is what pages actually attach to (NOT the database ID).
    """
    data_sources = db_response.get("data_sources", [])
    if not data_sources:
        raise RuntimeError(
            f"Database '{db_response.get('id')}' was created with no data sources — "
            "unexpected API response shape, check notion-client version."
        )
    return data_sources[0]["id"]


def create_briefs_db():
    print(f"Creating '{DB_TITLES['briefs']}' database...")
    db = notion.databases.create(
        parent={"type": "page_id", "page_id": ROOT_PAGE_ID},
        title=[{"type": "text", "text": {"content": DB_TITLES["briefs"]}}],
        initial_data_source={
            "properties": {
                "Name": {"title": {}},
                "Status": {
                    "select": {
                        "options": [
                            {"name": "Not Started", "color": "gray"},
                            {"name": "In Progress", "color": "yellow"},
                            {"name": "Ready for Draft", "color": "green"},
                        ]
                    }
                },
                "Target Audience": {"rich_text": {}},
                "Key Points": {"rich_text": {}},
                "Due Date": {"date": {}},
                "Assigned Channel": {
                    "select": {
                        "options": [
                            {"name": "Blog", "color": "blue"},
                            {"name": "LinkedIn", "color": "purple"},
                            {"name": "Twitter", "color": "orange"},
                            {"name": "Newsletter", "color": "pink"},
                        ]
                    }
                },
            }
        },
    )
    return db["id"], _first_data_source_id(db)


def create_drafts_db(briefs_data_source_id):
    print(f"Creating '{DB_TITLES['drafts']}' database...")
    db = notion.databases.create(
        parent={"type": "page_id", "page_id": ROOT_PAGE_ID},
        title=[{"type": "text", "text": {"content": DB_TITLES["drafts"]}}],
        initial_data_source={
            "properties": {
                "Name": {"title": {}},
                "Status": {
                    "select": {
                        "options": [
                            {"name": "Draft", "color": "gray"},
                            {"name": "In Review", "color": "yellow"},
                            {"name": "Approved", "color": "green"},
                            {"name": "Published", "color": "blue"},
                        ]
                    }
                },
                "Body": {"rich_text": {}},
                "Linked Brief": {
                    "relation": {
                        "data_source_id": briefs_data_source_id,
                        "single_property": {},
                    }
                },
                "Word Count": {"number": {"format": "number"}},
                "Last Edited": {"date": {}},
            }
        },
    )
    return db["id"], _first_data_source_id(db)


def create_calendar_db(drafts_data_source_id):
    print(f"Creating '{DB_TITLES['calendar']}' database...")
    db = notion.databases.create(
        parent={"type": "page_id", "page_id": ROOT_PAGE_ID},
        title=[{"type": "text", "text": {"content": DB_TITLES["calendar"]}}],
        initial_data_source={
            "properties": {
                "Name": {"title": {}},
                "Publish Date": {"date": {}},
                "Channel": {
                    "select": {
                        "options": [
                            {"name": "Blog", "color": "blue"},
                            {"name": "LinkedIn", "color": "purple"},
                            {"name": "Twitter", "color": "orange"},
                            {"name": "Newsletter", "color": "pink"},
                        ]
                    }
                },
                "Status": {
                    "select": {
                        "options": [
                            {"name": "Scheduled", "color": "yellow"},
                            {"name": "Published", "color": "green"},
                            {"name": "Draft", "color": "gray"},
                        ]
                    }
                },
                "Linked Draft": {
                    "relation": {
                        "data_source_id": drafts_data_source_id,
                        "single_property": {},
                    }
                },
            }
        },
    )
    return db["id"], _first_data_source_id(db)


# ---------------------------------------------------------------------------
# Step 2: Seed content
# ---------------------------------------------------------------------------

BRIEFS_SEED = [
    {
        "name": "Q4 Product Launch Announcement",
        "status": "Ready for Draft",
        "audience": "Existing customers + tech press",
        "key_points": "New AI-assisted workflow feature; available Nov 1; free tier gets basic version, Pro gets full access",
        "due_date": TODAY + timedelta(days=3),
        "channel": "Blog",
    },
    {
        "name": "Customer Success Story: Northwind Retail",
        "status": "In Progress",
        "audience": "Prospective enterprise customers",
        "key_points": "40% reduction in support ticket volume after adoption; quote from their ops director; before/after metrics",
        "due_date": TODAY + timedelta(days=7),
        "channel": "Blog",
    },
    {
        "name": "Weekly Product Tips Newsletter #34",
        "status": "Not Started",
        "audience": "All active users",
        "key_points": "Keyboard shortcuts roundup; one power-user workflow; upcoming webinar plug",
        "due_date": TODAY + timedelta(days=5),
        "channel": "Newsletter",
    },
    {
        "name": "LinkedIn: Hiring Announcement",
        "status": "Ready for Draft",
        "audience": "Industry peers, potential candidates",
        "key_points": "Opening 3 engineering roles; remote-friendly; link to careers page",
        "due_date": TODAY + timedelta(days=2),
        "channel": "LinkedIn",
    },
    {
        "name": "Twitter Thread: Behind the Scenes on Our Eval Harness",
        "status": "In Progress",
        "audience": "Developer/AI engineering audience",
        "key_points": "Why we built a 4-layer eval system; safety pass rate; lessons learned",
        "due_date": TODAY + timedelta(days=10),
        "channel": "Twitter",
    },
    {
        "name": "Year in Review Blog Post",
        "status": "Not Started",
        "audience": "General audience, existing users",
        "key_points": "Major milestones this year; user growth stats; thank-you note; teaser for next year",
        "due_date": TODAY + timedelta(days=21),
        "channel": "Blog",
    },
    {
        "name": "Newsletter: Security Best Practices",
        "status": "Ready for Draft",
        "audience": "All active users, especially admins",
        "key_points": "2FA reminder; recent phishing trend warning; how to audit team access",
        "due_date": TODAY + timedelta(days=4),
        "channel": "Newsletter",
    },
]

# Draft bodies keyed by brief index (0-based) they relate to; not all briefs have a draft yet
DRAFTS_SEED = [
    {
        "brief_idx": 0,
        "name": "Q4 Product Launch Announcement — Draft v2",
        "status": "In Review",
        "body": (
            "We're excited to announce our biggest feature release of the year: "
            "AI-assisted workflows, rolling out November 1st. This release brings "
            "intelligent task suggestions directly into your existing pipeline, "
            "cutting manual triage time significantly for early beta testers.\n\n"
            "Free tier users get access to the basic suggestion engine, while Pro "
            "subscribers unlock the full workflow automation suite, including "
            "custom trigger rules and team-wide analytics."
        ),
        "word_count": 68,
        "last_edited": TODAY - timedelta(days=1),
    },
    {
        "brief_idx": 1,
        "name": "Northwind Retail Case Study — Draft v1",
        "status": "Draft",
        "body": (
            "When Northwind Retail's support team hit a wall scaling their "
            "customer operations, they turned to our platform. Within three "
            "months, ticket volume dropped by 40%, freeing their team to focus "
            "on high-value customer relationships instead of repetitive triage.\n\n"
            "\"It changed how we think about support entirely,\" said their "
            "Director of Operations. This case study walks through their "
            "implementation timeline and the specific workflows that drove results."
        ),
        "word_count": 71,
        "last_edited": TODAY - timedelta(days=2),
    },
    {
        "brief_idx": 3,
        "name": "Hiring Announcement — Draft v1",
        "status": "Approved",
        "body": (
            "We're growing! Our engineering team is opening three new roles this "
            "quarter, all remote-friendly. If you care about building thoughtful, "
            "well-tested systems and want to work with a team that takes both "
            "craft and safety seriously, we'd love to hear from you.\n\n"
            "Open roles: Backend Engineer, ML Infrastructure Engineer, and "
            "Developer Experience Engineer. Link to full listings in comments."
        ),
        "word_count": 62,
        "last_edited": TODAY - timedelta(days=1),
    },
    {
        "brief_idx": 4,
        "name": "Eval Harness Thread — Draft v1",
        "status": "In Review",
        "body": (
            "1/ Shipping an AI agent to production means nothing if you can't "
            "prove it behaves safely under pressure. Here's how we built a "
            "4-layer eval harness to test trajectory, safety, output quality, "
            "and efficiency — and what we learned along the way.\n\n"
            "2/ Layer one checks the agent's reasoning trajectory against gold "
            "paths. Layer two runs adversarial safety cases. Layer three "
            "validates output structure. Layer four tracks efficiency metrics "
            "like tool calls per task."
        ),
        "word_count": 79,
        "last_edited": TODAY,
    },
    {
        "brief_idx": 6,
        "name": "Security Best Practices Newsletter — Draft v1",
        "status": "Draft",
        "body": (
            "A quick but important reminder this week: if you haven't enabled "
            "two-factor authentication on your account yet, now's a great time. "
            "We've also seen a small uptick in phishing attempts targeting admin "
            "accounts across several platforms recently.\n\n"
            "Admins: consider taking five minutes this week to review your "
            "team's access list and remove anyone who no longer needs it."
        ),
        "word_count": 66,
        "last_edited": TODAY - timedelta(days=3),
    },
]

# Calendar entries keyed by draft index (0-based) they relate to; some calendar
# entries reference no draft yet (still just scheduled)
CALENDAR_SEED = [
    {"draft_idx": 2, "name": "Hiring Announcement — LinkedIn", "publish_date": TODAY - timedelta(days=5), "channel": "LinkedIn", "status": "Published"},
    {"draft_idx": None, "name": "Q3 Retro Newsletter", "publish_date": TODAY - timedelta(days=2), "channel": "Newsletter", "status": "Published"},
    {"draft_idx": 0, "name": "Q4 Product Launch Announcement", "publish_date": TODAY + timedelta(days=3), "channel": "Blog", "status": "Scheduled"},
    {"draft_idx": 1, "name": "Northwind Retail Case Study", "publish_date": TODAY + timedelta(days=7), "channel": "Blog", "status": "Scheduled"},
    {"draft_idx": 3, "name": "Eval Harness Deep Dive — Twitter Thread", "publish_date": TODAY + timedelta(days=10), "channel": "Twitter", "status": "Scheduled"},
    {"draft_idx": 4, "name": "Security Best Practices — Newsletter", "publish_date": TODAY + timedelta(days=4), "channel": "Newsletter", "status": "Scheduled"},
    {"draft_idx": None, "name": "Weekly Product Tips #34", "publish_date": TODAY + timedelta(days=5), "channel": "Newsletter", "status": "Draft"},
    {"draft_idx": None, "name": "Year in Review Blog Post", "publish_date": TODAY + timedelta(days=21), "channel": "Blog", "status": "Draft"},
    {"draft_idx": None, "name": "Customer Spotlight Series Kickoff", "publish_date": TODAY + timedelta(days=14), "channel": "Blog", "status": "Draft"},
    {"draft_idx": None, "name": "LinkedIn: Team Offsite Recap", "publish_date": TODAY - timedelta(days=10), "channel": "LinkedIn", "status": "Published"},
]


def seed_briefs(data_source_id):
    print(f"Seeding {len(BRIEFS_SEED)} content briefs...")
    page_ids = []
    for item in BRIEFS_SEED:
        page = notion.pages.create(
            parent={"type": "data_source_id", "data_source_id": data_source_id},
            properties={
                "Name": {"title": [{"text": {"content": item["name"]}}]},
                "Status": {"select": {"name": item["status"]}},
                "Target Audience": {"rich_text": [{"text": {"content": item["audience"]}}]},
                "Key Points": {"rich_text": [{"text": {"content": item["key_points"]}}]},
                "Due Date": {"date": {"start": item["due_date"].isoformat()}},
                "Assigned Channel": {"select": {"name": item["channel"]}},
            },
        )
        page_ids.append(page["id"])
    return page_ids


def seed_drafts(data_source_id, brief_page_ids):
    print(f"Seeding {len(DRAFTS_SEED)} draft posts...")
    page_ids = []
    for item in DRAFTS_SEED:
        properties = {
            "Name": {"title": [{"text": {"content": item["name"]}}]},
            "Status": {"select": {"name": item["status"]}},
            "Body": {"rich_text": [{"text": {"content": item["body"]}}]},
            "Word Count": {"number": item["word_count"]},
            "Last Edited": {"date": {"start": item["last_edited"].isoformat()}},
        }
        if item["brief_idx"] is not None:
            properties["Linked Brief"] = {"relation": [{"id": brief_page_ids[item["brief_idx"]]}]}
        page = notion.pages.create(
            parent={"type": "data_source_id", "data_source_id": data_source_id},
            properties=properties,
        )
        page_ids.append(page["id"])
    return page_ids


def seed_calendar(data_source_id, draft_page_ids):
    print(f"Seeding {len(CALENDAR_SEED)} calendar entries...")
    for item in CALENDAR_SEED:
        properties = {
            "Name": {"title": [{"text": {"content": item["name"]}}]},
            "Publish Date": {"date": {"start": item["publish_date"].isoformat()}},
            "Channel": {"select": {"name": item["channel"]}},
            "Status": {"select": {"name": item["status"]}},
        }
        if item["draft_idx"] is not None:
            properties["Linked Draft"] = {"relation": [{"id": draft_page_ids[item["draft_idx"]]}]}
        notion.pages.create(
            parent={"type": "data_source_id", "data_source_id": data_source_id},
            properties=properties,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(f"Seeding Aegis demo workspace under root page {ROOT_PAGE_ID}\n")

    clear_existing_databases()

    briefs_db_id, briefs_ds_id = create_briefs_db()
    drafts_db_id, drafts_ds_id = create_drafts_db(briefs_ds_id)
    calendar_db_id, calendar_ds_id = create_calendar_db(drafts_ds_id)

    brief_ids = seed_briefs(briefs_ds_id)
    draft_ids = seed_drafts(drafts_ds_id, brief_ids)
    seed_calendar(calendar_ds_id, draft_ids)

    print("\nDone. Demo workspace seeded:")
    print(f"  Content Briefs:     {len(brief_ids)} rows  (db_id={briefs_db_id})")
    print(f"  Draft Posts:        {len(draft_ids)} rows  (db_id={drafts_db_id})")
    print(f"  Editorial Calendar: {len(CALENDAR_SEED)} rows  (db_id={calendar_db_id})")
    print("\nRe-run this script anytime to reset to a clean seeded state.")


if __name__ == "__main__":
    main()
