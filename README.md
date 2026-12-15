# Quantum Agent

A voice receptionist for a fictional GP surgery (Elmwood Surgery), built as a free, browser-based
demo of an AI phone agent. It answers calls in English and Hindi, verifies the caller, books
appointments, logs repeat prescriptions and fit notes, escalates emergencies, can be interrupted
mid-sentence, and writes structured call notes for the surgery team when the call ends.

Demo only: mock data, no medical advice.

## Run it on Windows

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# open .env and paste your GROQ_API_KEY
uvicorn app.main:app --reload
```

Open http://localhost:8000, press Start call, allow the microphone, and talk.
Use Python 3.12 (3.13/3.14 may lack wheels for some dependencies).

Run the tests (no network or API key needed): `pip install -r requirements-dev.txt` then `pytest`.

## How a turn works

```
browser mic -> voice activity detection (frontend/app.js) -> 16 kHz WAV over WebSocket
  -> Groq Whisper (STT) -> emergency rules (app/safety.py)
  -> LangGraph agent (app/brain.py): model <-> tools loop, text streamed as it is generated
  -> sentence chunker -> sentence guardrail (app/guardrails.py) -> TTS chain (app/tts.py)
  -> audio chunks back -> browser plays them
```

At hang-up, `app/notes.py` produces structured call notes, shown on the page.

| File | Job |
|---|---|
| `app/main.py` | FastAPI app, `/ws/call`, `/health`, serves `frontend/`, caps concurrent calls |
| `app/session.py` | One call: protocol, cancellable turns, barge-in, LLM and TTS pipelining, metrics, notes |
| `app/brain.py` | The LangGraph agent: `agent` node (streams the model), `tools` node, loop and emergency edges |
| `app/tools.py` | Tool schemas and handlers; identity checks are enforced here, in code |
| `app/db.py` | Per-call in-memory SQLite: patients, appointment slots, requests (all fictional) |
| `app/context.py` | Per-call state tools write to (verified patient, action log, flags) |
| `app/safety.py` | Deterministic 999 and self-harm check that runs before the model |
| `app/guardrails.py` | Sentence-level output guard: no dosages, diagnoses or reassurance |
| `app/followup.py` | Dropped-call follow-up: builds the text message, single-use in-memory store, 1 hour expiry |
| `app/notes.py` | Call notes: system facts plus model summary validated with Pydantic |
| `app/groq_client.py` | Plain-httpx Groq client: Whisper, streaming chat with tool calls, Orpheus TTS |
| `app/tts.py` | Orpheus -> edge-tts -> browser speech, with a circuit breaker |
| `frontend/app.js` | Patient phone (mic, VAD, playback, barge-in, animated orb) and surgery console (activity, requests, latency, notes, text follow-up, recent calls) |

## Design decisions worth explaining

- **Three safety layers.** (1) Rules catch emergencies before the model sees the text. (2) The model
  has a `flag_emergency` tool for phrasings the rules miss; the 999 script is fixed text, not
  model output. (3) Every sentence is checked by `guardrails.py` before it is spoken.
- **Authorisation in code, not in the prompt.** Booking, prescriptions and fit notes refuse to
  run until `verify_patient` succeeds. Name matching is fuzzy (speech-to-text mangles names), the
  date of birth must match exactly, and three failures lock the check and route to a human.
- **Durable state outside the graph.** A barge-in can cancel a turn halfway. Who is verified and
  what was booked live on `CallContext`, so cancellation cannot corrupt them. After a barge-in,
  only the sentences actually delivered go into history.
- **Streaming through tool calls.** Text streams out as the model writes it, so "Let me check
  that for you" is spoken while the tool runs. The LLM and TTS are pipelined through a queue.
- **Notes the model cannot falsify.** Identity, actions, urgency and emergency flags come from
  `CallContext`; the model only writes the summary and classifications, validated with Pydantic,
  with a deterministic fallback if its output is invalid.
- **TTS fallback chain.** Orpheus has English voices only, edge-tts is free but unofficial, and
  browser speech always works. A provider failing 3 times is skipped for 60 seconds.
- **Public-link protection.** The free Groq quota is shared by everyone with the link, so calls
  are capped by length (`MAX_CALL_SECONDS`) and concurrency (`MAX_CONCURRENT_CALLS`).
- **Privacy.** No audio is stored. Each call gets its own throwaway in-memory database of
  fictional patients.

## Demo script (about 3 minutes)

1. "Hi, I'd like to book an appointment. I'm Priya Sharma, born 14 March 1988." Watch the activity
   feed: identity verified, slots found. Pick one, and it books.
2. Interrupt it mid-sentence to show barge-in.
3. "Can I order my repeat prescription for Ramipril?" Then ask for a medicine not on her list and
   note it is not promised.
4. Switch to Hindi: "मुझे डॉक्टर के साथ अपॉइंटमेंट चाहिए।"
5. "I've got a pain in my chest." Show the 999 script and the red banner.
6. Press the red call button to hang up. The console shows the structured call notes.
7. Start another call, say your name and date of birth, then press **Drop call**. A follow-up text message appears in the console, and you can press Reply YES.

Test patients: Priya Sharma (1988-03-14, has an existing nurse appointment), Tom Okafor (1975-11-02, has an existing GP appointment), Mehul Desai (1992-07-21).
To demo with your own name, add `DEMO_PATIENTS=Your Name:1999-01-31` to `.env` (a fictional record is created at call start).

## Deploy to Render (free)

1. Push this repo to GitHub.
2. Render -> New -> Blueprint -> pick the repo (it reads `render.yaml`).
3. Set `GROQ_API_KEY` when prompted. HTTPS is automatic, which the browser needs for the mic.
4. The free tier sleeps when idle. Open the link a minute before any demo to wake it.

## Known limits

- Voice detection is energy-based: fine in a quiet room, can mis-trigger in noise.
- Regex emergency and guardrail patterns are English-first; Hindi relies on the prompt plus the
  model's `flag_emergency` tool.
- "Transfer to human" and dropped-call follow-up are simulated (logged, not connected to a phone line).
- The dropped-call text is simulated: it is stored server-side for an hour under a random id kept in your browser, and shown once. Nothing is sent.
- Groq model names change. If a model is rejected, update `LLM_MODEL` / `STT_MODEL` in `.env`.
- Llama models sometimes emit a malformed tool call; the agent retries once, then apologises.
