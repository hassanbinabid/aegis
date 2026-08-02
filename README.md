# Aegis

Single-agent, ReAct-based AI system with MCP tool access, long-term memory,
layered guardrails, observability, and an eval harness.

See `AEGIS_HANDOFF.md` for build status and phase-by-phase decisions.

## Local setup (Windows / PowerShell)

```powershell
cd aegis
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
# fill in .env with your real keys, then:
python scripts\smoke_test_groq.py
```

## Run the API skeleton

```powershell
uvicorn app.main:app --reload --port 8000
```

Then check `http://127.0.0.1:8000/health`.
