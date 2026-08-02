"""
Aegis FastAPI entrypoint.
Phase 0: health check only. Agent routes get wired in during later phases.
"""
from fastapi import FastAPI

app = FastAPI(title="Aegis", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "aegis"}
