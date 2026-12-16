"""One phone call = one CallSession (one WebSocket).

Protocol (JSON text frames unless noted)
client -> server
  {"type":"start","language":"auto|en|hi","client_id":"<random>"}   begin the call, agent greets
  <binary frame>                             one utterance as 16 kHz mono WAV
  {"type":"barge_in"}                        caller started talking over the agent
  {"type":"set_language","language":...}
  {"type":"end"}
server -> client
  {"type":"status","state":"thinking|speaking|listening","turn":n}
  {"type":"transcript","role":"user|agent","text":...,"turn":n}
  {"type":"audio","turn":n,"seq":k,"mime":...,"provider":...}  followed by ONE binary frame
  {"type":"browser_tts","turn":n,"seq":k,"text":...,"lang":"hi-IN"}
  {"type":"metrics","turn":n,"stt_ms":..,"llm_first_token_ms":..,"first_audio_ms":..,"total_ms":..}
  {"type":"tool_event","turn":n,"name":...,"ok":bool,"summary":...}   what the agent just did
  {"type":"emergency","turn":n,"category":...}
  {"type":"call_notes","notes":{...}}                 sent after the caller ends the call
  {"type":"turn_done","turn":n} / {"type":"error","message":...}

Concurrency model: the receive loop never blocks. Each utterance runs as a cancellable
task, so a barge-in (or a new utterance) cancels the in-flight turn immediately.
Inside a turn, the LLM and TTS are pipelined through a queue, so sentence 1 is being
spoken while sentence 2 is still being generated.
"""
from __future__ import annotations

import asyncio
import json
from difflib import SequenceMatcher
import logging
import time
from contextlib import aclosing

from . import guardrails
from .brain import Brain
from .config import Settings
from .db import SurgeryDB, parse_demo_patients
from .context import CallContext
from .followup import FollowUpStore, build_sms, valid_client_id
from .groq_client import GroqClient, GroqError
from .notes import build_notes
from .safety import REPLIES, check_emergency
from .textutil import SentenceChunker, clean_for_speech, detect_lang, is_hallucination
from .tts import TTSEngine

log = logging.getLogger("quantum.session")

GREETING = {
    "en": "Hello, you've reached {surgery}. I'm {agent}, an AI assistant. How can I help you today?",
    "hi": "नमस्ते, आपने {surgery} में फ़ोन किया है। मैं {agent} हूँ, एक एआई सहायक। मैं आपकी क्या मदद कर सकती हूँ?",
}
APOLOGY = {
    "en": "Sorry, I'm having a technical problem at the moment. Please try again in a moment.",
    "hi": "माफ़ कीजिए, अभी कुछ तकनीकी समस्या आ रही है। कृपया थोड़ी देर में दोबारा कोशिश करें।",
}
UNCLEAR = {
    "en": "Sorry, I didn't quite catch that. Could you say it again?",
    "hi": "माफ़ कीजिए, मैं ठीक से सुन नहीं पाई। क्या आप दोबारा बोल सकते हैं?",
}
BROWSER_LANG = {"en": "en-GB", "hi": "hi-IN"}


MAX_SENTENCES_PER_TURN = 8


def _is_repeat(sentence: str, spoken: list[str]) -> bool:
    """True if this sentence says (nearly) what was already said earlier in the same reply."""
    low = sentence.lower()
    return any(SequenceMatcher(None, low, earlier.lower()).ratio() >= 0.7 for earlier in spoken)


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def _confidence(result: dict) -> float | None:
    """Mean Whisper log-probability over the segments, or None if it did not report any."""
    values = [s["avg_logprob"] for s in (result.get("segments") or []) if isinstance(s.get("avg_logprob"), (int, float))]
    return sum(values) / len(values) if values else None


def _is_noise(text: str, result: dict) -> bool:
    if not text or is_hallucination(text):
        return True
    segments = result.get("segments") or []
    return bool(segments) and all(s.get("no_speech_prob", 0) > 0.6 for s in segments)


class CallSession:
    MIN_AUDIO_BYTES = 8_000  # ~0.25 s of 16 kHz 16-bit mono; anything shorter is a click
    MAX_AUDIO_BYTES = 4_000_000

    def __init__(self, ws, settings: Settings, groq: GroqClient, tts: TTSEngine, followups: FollowUpStore | None = None):
        self.ws = ws
        self.settings = settings
        self.groq = groq
        self.tts = tts
        self.history: list[dict] = []
        self.ctx = CallContext(db=SurgeryDB(extra_patients=parse_demo_patients(settings.demo_patients)))
        self.followups = followups
        self.client_id: str | None = None
        self.brain = Brain(groq, settings, self.ctx)
        self._langs: set[str] = set()
        self.lang_pref = "auto"
        self.turn = 0
        self.started = False
        self._task: asyncio.Task | None = None
        self._send_lock = asyncio.Lock()
        self._ended = False

    # ------------------------------------------------------------------ sending
    async def send_json(self, obj: dict) -> None:
        async with self._send_lock:
            await self.ws.send_text(json.dumps(obj, ensure_ascii=False))

    async def send_audio(self, header: dict, data: bytes) -> None:
        # header and payload must stay adjacent, so they go out under one lock acquisition
        async with self._send_lock:
            await self.ws.send_text(json.dumps(header, ensure_ascii=False))
            await self.ws.send_bytes(data)

    async def _safe_send(self, obj: dict) -> None:
        try:
            await self.send_json(obj)
        except Exception:  # noqa: BLE001 - socket may already be closed
            pass

    async def _status(self, state: str, turn: int) -> None:
        await self.send_json({"type": "status", "state": state, "turn": turn})

    # --------------------------------------------------------------- main loop
    async def run(self) -> None:
        reason = "disconnect"
        try:
            async with asyncio.timeout(self.settings.max_call_seconds):
                reason = await self._loop()
        except TimeoutError:
            reason = "timeout"
            await self._safe_send(
                {"type": "error", "code": "time_limit", "message": "This demo call has reached its time limit."}
            )
        finally:
            await self._cancel_turn()
        if not self.started:
            return
        if reason in ("end", "timeout"):
            notes = await build_notes(self.ctx, self.history, self.groq)
            await self._safe_send({"type": "call_notes", "notes": notes})
        else:
            # Caller dropped without ending the call. A real deployment would text them a
            # follow-up link here; in the demo we just record that it would have happened.
            notes = await build_notes(self.ctx, self.history, None, dropped=True)
            if self.followups and self.client_id and self.ctx.turns >= 1:
                sms = build_sms(self.ctx, self.settings.surgery_name)
                self.followups.put(self.client_id, {"sms": sms, "notes": notes})
                log.info("dropped call, follow-up stored: %s", sms)

    async def _loop(self) -> str:
        while not self._ended:
            msg = await self.ws.receive()
            if msg["type"] == "websocket.disconnect":
                return "disconnect"
            if msg.get("text") is not None:
                await self._on_text(msg["text"])
            elif msg.get("bytes") is not None:
                await self._on_audio(msg["bytes"])
        return "end"

    async def _on_text(self, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return
        kind = msg.get("type")
        if kind == "set_language" and msg.get("language") in ("auto", "en", "hi"):
            self.lang_pref = msg["language"]
        elif kind == "start" and not self.started:
            self.started = True
            if valid_client_id(msg.get("client_id")):
                self.client_id = msg["client_id"]
            if msg.get("language") in ("auto", "en", "hi"):
                self.lang_pref = msg["language"]
            self._task = asyncio.create_task(self._greet())
        elif kind == "barge_in":
            await self._cancel_turn()
            await self._status("listening", self.turn)
        elif kind == "end":
            self._ended = True  # run() sees this, builds the call notes and sends them

    async def _on_audio(self, wav: bytes) -> None:
        if not self.started:
            return
        if len(wav) < self.MIN_AUDIO_BYTES:
            return
        if len(wav) > self.MAX_AUDIO_BYTES:
            await self._safe_send({"type": "error", "message": "That recording was too long."})
            return
        await self._cancel_turn()
        self.turn += 1
        self._task = asyncio.create_task(self._run_turn(self.turn, wav))

    async def _cancel_turn(self) -> None:
        task, self._task = self._task, None
        if task and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    # ------------------------------------------------------------------- turns
    async def _greet(self) -> None:
        lang = "hi" if self.lang_pref == "hi" else "en"
        text = GREETING[lang].format(surgery=self.settings.surgery_name, agent=self.settings.agent_name)
        t0 = time.perf_counter()
        try:
            await self._status("thinking", 0)
            await self._speak(text, 0, 0, lang, t0, {})
            self.history.append({"role": "assistant", "content": text})
            await self.send_json({"type": "transcript", "role": "agent", "text": text, "turn": 0})
            await self.send_json({"type": "turn_done", "turn": 0})
            await self._status("listening", 0)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("greeting failed")

    async def _run_turn(self, turn: int, wav: bytes) -> None:
        t0 = time.perf_counter()
        metrics: dict[str, int] = {}
        lang = "en"
        try:
            await self._status("thinking", turn)

            t = time.perf_counter()
            try:
                result = await self.groq.transcribe(
                    wav, language=None if self.lang_pref == "auto" else self.lang_pref
                )
            except GroqError as exc:
                log.warning("STT failed: %s", exc)
                await self._apologise(turn, lang, t0, metrics)
                return
            if self.lang_pref == "auto" and (result.get("language") or "").lower() not in ("english", "en", "hindi", "hi"):
                # Whisper sometimes labels accented English as another language and then transcribes
                # gibberish. We only support English and Hindi, so try again as English.
                log.info("auto-detect said %r, retrying as English", result.get("language"))
                try:
                    result = await self.groq.transcribe(wav, language="en")
                except GroqError as exc:
                    log.warning("STT retry failed: %s", exc)
            metrics["stt_ms"] = _ms(t)

            text = (result.get("text") or "").strip()
            if _is_noise(text, result):
                await self._status("listening", turn)
                return
            lang = self._pick_language(text, result)
            conf = _confidence(result)
            if conf is not None and conf < self.settings.stt_min_logprob:
                # Whisper itself is unsure. Acting on a probable mishearing (a wrong name, say) is worse
                # than asking again, so show what it heard and ask the caller to repeat.
                log.info("low-confidence transcript (%.2f): %r", conf, text)
                await self.send_json({"type": "transcript", "role": "user", "text": text, "turn": turn, "lang": lang, "uncertain": True})
                await self._speak(UNCLEAR[lang], turn, 0, lang, t0, metrics)
                await self.send_json({"type": "transcript", "role": "agent", "text": UNCLEAR[lang], "turn": turn})
                await self._finish(turn, t0, metrics)
                return
            self.ctx.turns += 1
            self._langs.add(lang)
            self.ctx.language = "+".join(sorted(self._langs))

            await self.send_json({"type": "transcript", "role": "user", "text": text, "turn": turn, "lang": lang})
            self.history.append({"role": "user", "content": text})

            safety = check_emergency(text)
            if safety.triggered:
                reply = safety.reply(lang)
                self.ctx.emergency = safety.category
                self.ctx.log("emergency_flagged", f"possible emergency flagged: {safety.category}")
                await self.send_json({"type": "tool_event", "turn": turn, "name": "emergency_rules", "ok": True,
                                      "summary": f"Emergency rules matched: {safety.category.replace('_', ' ')}",
                                      "card": {"kind": "emergency", "title": "Possible emergency",
                                               "detail": safety.category.replace("_", " "), "status": "999 advised"}})
                await self.send_json({"type": "emergency", "turn": turn, "category": safety.category})
                await self._speak(reply, turn, 0, lang, t0, metrics)
                self.history.append({"role": "assistant", "content": reply})
                await self.send_json({"type": "transcript", "role": "agent", "text": reply, "turn": turn})
            else:
                await self._llm_and_speak(turn, lang, t0, metrics)

            await self._finish(turn, t0, metrics)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("turn %s failed", turn)

    def _pick_language(self, text: str, result: dict) -> str:
        if self.lang_pref in ("en", "hi"):
            return self.lang_pref
        if detect_lang(text) == "hi":
            return "hi"
        return "hi" if (result.get("language") or "").lower() in ("hindi", "hi") else "en"

    async def _llm_and_speak(self, turn: int, lang: str, t0: float, metrics: dict) -> None:
        queue: asyncio.Queue[tuple[str, object] | None] = asyncio.Queue()
        t_llm = time.perf_counter()

        async def produce() -> None:
            chunker = SentenceChunker()
            first = True
            try:
                async with aclosing(self.brain.run_turn(self.history, self.lang_pref)) as stream:
                    async for ev in stream:
                        kind = ev["type"]
                        if kind == "text":
                            if first:
                                metrics["llm_first_token_ms"] = _ms(t_llm)
                                first = False
                            for sentence in chunker.feed(ev["delta"]):
                                await queue.put(("sentence", sentence))
                        elif kind == "break":  # end of one model call: speak what we have
                            for sentence in chunker.flush():
                                await queue.put(("sentence", sentence))
                        elif kind == "tool":
                            await self.send_json({"type": "tool_event", "turn": turn, "name": ev["name"],
                                                  "ok": ev["ok"], "summary": ev["summary"], "card": ev.get("card")})
                        elif kind == "emergency":
                            await queue.put(("emergency", ev["category"]))
                for sentence in chunker.flush():
                    await queue.put(("sentence", sentence))
            finally:
                await queue.put(None)

        producer = asyncio.create_task(produce())
        spoken: list[str] = []
        stopped_early = False
        repeats = 0
        try:
            seq = 0
            while True:
                item = await queue.get()
                if item is None:
                    break
                kind, value = item
                if kind == "emergency":
                    reply = REPLIES["emergency"]["hi" if lang == "hi" else "en"]
                    await self.send_json({"type": "emergency", "turn": turn, "category": value})
                    await self._speak(reply, turn, seq, lang, t0, metrics)
                    spoken.append(reply)
                    await self._agent_line(turn, spoken)
                    stopped_early = True
                    break
                clean = clean_for_speech(str(value))
                if not clean:
                    continue
                if _is_repeat(clean, spoken):
                    # A looping model repeats itself across tool rounds. Say it once, never five times.
                    repeats += 1
                    log.warning("suppressed repeated sentence: %s", clean[:60])
                    if repeats >= 2:
                        stopped_early = True
                        break
                    continue
                sentence_lang = detect_lang(clean, lang)
                verdict = guardrails.check_sentence(clean, sentence_lang)
                if verdict is not None:
                    self.ctx.guardrail_events.append(clean[:80])
                    log.warning("guardrail blocked: %s", clean[:80])
                    if verdict == "":
                        continue  # leaked tool syntax: drop silently
                    clean, stopped_early = verdict, True
                await self._speak(clean, turn, seq, sentence_lang, t0, metrics)
                seq += 1
                spoken.append(clean)
                await self._agent_line(turn, spoken)
                if stopped_early or len(spoken) >= MAX_SENTENCES_PER_TURN:
                    stopped_early = True
                    break
            if not stopped_early:
                await producer  # surface any model error
            if not spoken:
                await self._apologise_in_turn(turn, lang, t0, metrics, spoken)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - model, tool or graph failure
            log.error("agent failed: %r", exc, exc_info=True)
            await self._safe_send({"type": "error", "code": "agent_failed", "message":
                                   "Ava could not reach her language model. Open /api/selftest on the server for details."})
            if not spoken:
                await self._apologise_in_turn(turn, lang, t0, metrics, spoken)
        finally:
            if not producer.done():
                producer.cancel()
            if spoken:
                # Only what was actually delivered goes into history, so after a barge-in the
                # model knows exactly where the caller cut it off.
                self.history.append({"role": "assistant", "content": " ".join(spoken)})

    async def _agent_line(self, turn: int, spoken: list[str]) -> None:
        await self.send_json({"type": "transcript", "role": "agent", "text": " ".join(spoken), "turn": turn})

    async def _apologise_in_turn(self, turn: int, lang: str, t0: float, metrics: dict, spoken: list[str]) -> None:
        await self._speak(APOLOGY[lang], turn, 0, lang, t0, metrics)
        spoken.append(APOLOGY[lang])
        await self._agent_line(turn, spoken)

    async def _speak(self, text: str, turn: int, seq: int, lang: str, t0: float, metrics: dict) -> None:
        result = await self.tts.synthesize(text, lang)
        if "first_audio_ms" not in metrics:
            metrics["first_audio_ms"] = _ms(t0)
        if seq == 0:
            await self._status("speaking", turn)
        if result.kind == "audio":
            header = {"type": "audio", "turn": turn, "seq": seq, "mime": result.mime, "provider": result.provider}
            await self.send_audio(header, result.data)
        else:
            await self.send_json(
                {"type": "browser_tts", "turn": turn, "seq": seq, "text": text, "lang": BROWSER_LANG[lang]}
            )

    async def _apologise(self, turn: int, lang: str, t0: float, metrics: dict) -> None:
        await self._speak(APOLOGY[lang], turn, 0, lang, t0, metrics)
        await self._finish(turn, t0, metrics)

    async def _finish(self, turn: int, t0: float, metrics: dict) -> None:
        metrics["total_ms"] = _ms(t0)
        await self.send_json({"type": "metrics", "turn": turn, **metrics})
        await self.send_json({"type": "turn_done", "turn": turn})
        await self._status("listening", turn)
