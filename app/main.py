"""FastAPI entrypoint: serves the web client and the /ws/call WebSocket."""
from __future__ import annotations

import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.staticfiles import StaticFiles

from .config import get_settings
from .db import BUILTIN_PATIENTS, parse_demo_patients
from .followup import FollowUpStore, valid_client_id
from .groq_client import GroqClient
from .selftest import run_selftest
from .session import CallSession
from .tts import TTSEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("quantum.main")

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.groq = GroqClient(settings)
    app.state.tts = TTSEngine(settings, app.state.groq)
    app.state.active_calls = 0
    app.state.call_starts = deque()
    app.state.followups = FollowUpStore()
    if not settings.groq_api_key:
        log.warning("GROQ_API_KEY is not set. Calls will be refused until it is.")
    yield
    await app.state.groq.aclose()


app = FastAPI(title="Quantum Agent", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "groq_key_configured": bool(app.state.settings.groq_api_key)}


@app.get("/api/config")
async def get_config():
    s = app.state.settings
    patients = [{"name": n, "dob": d} for n, d, _ in BUILTIN_PATIENTS] + \
               [{"name": n, "dob": d} for n, d in parse_demo_patients(s.demo_patients)]
    return {"agent_name": s.agent_name, "surgery_name": s.surgery_name, "test_patients": patients}


@app.get("/api/selftest")
async def selftest(request: Request):
    """Diagnostics for the developer. Refused for anyone who is not on the same machine."""
    host = request.client.host if request.client else ""
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(status_code=403, detail="selftest is only available locally")
    st = request.app.state
    return await run_selftest(st.settings, st.groq, st.tts)


@app.get("/api/followup/{client_id}")
async def get_followup(client_id: str):
    """Hand over (once) the text message a dropped call would have triggered."""
    if not valid_client_id(client_id):
        raise HTTPException(status_code=400, detail="invalid client id")
    return {"followup": app.state.followups.pop(client_id)}


@app.websocket("/ws/call")
async def ws_call(ws: WebSocket):
    await ws.accept()
    state = ws.app.state
    if not state.settings.groq_api_key:
        await ws.send_json({"type": "error", "message": "The server has no GROQ_API_KEY configured."})
        await ws.close(code=1011)
        return
    if state.active_calls >= state.settings.max_concurrent_calls:
        await ws.send_json({"type": "error", "message": "The demo line is busy. Please try again in a minute."})
        await ws.close(code=1013)
        return
    now = time.time()
    while state.call_starts and state.call_starts[0] < now - 3600:
        state.call_starts.popleft()
    if len(state.call_starts) >= state.settings.max_calls_per_hour:
        await ws.send_json({"type": "error", "message": "The demo has reached its hourly call limit. Please try again shortly."})
        await ws.close(code=1013)
        return
    state.call_starts.append(now)
    state.active_calls += 1
    try:
        await CallSession(ws, state.settings, state.groq, state.tts, state.followups).run()
    finally:
        state.active_calls -= 1
        try:
            await ws.close()
        except Exception:  # noqa: BLE001 - already closed by the client
            pass


# Mounted last so the routes above win.
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
