"""FastAPI entry point for the Night Watch real-time fraud decision engine."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from session_manager import RequestValidationError, SessionManager

session_manager = SessionManager()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    # Cancel any active gap timer tasks cleanly on shutdown
    for session in session_manager._sessions.values():
        if session.gap_timer_task is not None and not session.gap_timer_task.done():
            session.gap_timer_task.cancel()


app = FastAPI(title="Night Watch API", lifespan=lifespan)


@app.get("/health", status_code=200)
async def health() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post("/decide")
async def decide(request: Request) -> JSONResponse:
    """Evaluate a single Night Watch event synchronously."""
    raw_body = await request.body()
    try:
        payload = json.loads(raw_body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JSONResponse(status_code=400, content={"error": "MALFORMED_JSON"})

    if not isinstance(payload, dict):
        return JSONResponse(status_code=400, content={"error": "MALFORMED_JSON"})

    try:
        status_code, body = await session_manager.handle_event(payload)
    except RequestValidationError as exc:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.error_code})

    return JSONResponse(status_code=status_code, content=body)
