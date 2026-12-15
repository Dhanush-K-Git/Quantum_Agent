"""End-to-end session tests with a fake WebSocket and fake Groq/TTS (no network)."""
import asyncio
import json

import httpx

from app.config import Settings
from app.groq_client import GroqClient, GroqError
from app.session import CallSession
from app.tts import TTSEngine, TTSResult

WAV = b"RIFF" + b"\x00" * 9000  # long enough to pass the minimum-size check


class FakeWS:
    def __init__(self):
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.sent: list = []

    async def receive(self):
        return await self.inbox.get()

    async def send_text(self, t):
        self.sent.append(json.loads(t))

    async def send_bytes(self, b):
        self.sent.append(("bytes", len(b)))

    def push_text(self, obj):
        self.inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(obj)})

    def push_audio(self, b=WAV):
        self.inbox.put_nowait({"type": "websocket.receive", "bytes": b})

    def disconnect(self):
        self.inbox.put_nowait({"type": "websocket.disconnect"})

    def types(self):
        return [m["type"] for m in self.sent if isinstance(m, dict)]

    def of(self, kind):
        return [m for m in self.sent if isinstance(m, dict) and m.get("type") == kind]


def tool_call(name, **args):
    return ("tool_calls", [{"id": f"c_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}])


DEFAULT = [[("text", "Sure, I can help with that. "), ("text", "Could I take your full name?")]]
NOTES_JSON = json.dumps({"summary": "Caller booked a GP appointment.", "intents": ["appointment"],
                         "follow_up_required": False, "follow_up_actions": [], "caller_sentiment": "positive"})


class FakeGroq:
    def __init__(self, transcript="I need an appointment", responses=None, llm_error=None, notes=NOTES_JSON):
        self.transcript, self.responses, self.llm_error, self.notes = transcript, responses or DEFAULT, llm_error, notes
        self.calls = []

    async def transcribe(self, wav, language=None):
        return {"text": self.transcript, "language": "english", "segments": [{"no_speech_prob": 0.01}]}

    async def chat_events(self, messages, *, tools=None, **kw):
        self.calls.append(messages)
        if self.llm_error:
            raise self.llm_error
        for ev in self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]:
            yield ev

    async def chat_complete(self, messages, **kw):
        if isinstance(self.notes, Exception):
            raise self.notes
        return self.notes


class FakeTTS:
    def __init__(self, delay=0.0):
        self.delay, self.spoken = delay, []

    async def synthesize(self, text, lang):
        await asyncio.sleep(self.delay)
        self.spoken.append((text, lang))
        return TTSResult("audio", "fake", b"AUDIO", "audio/wav")


async def wait_for(cond, timeout=3.0):
    end = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < end:
        if cond():
            return True
        await asyncio.sleep(0.01)
    return False


def make(groq=None, tts=None):
    ws = FakeWS()
    s = CallSession(ws, Settings(groq_api_key="x"), groq or FakeGroq(), tts or FakeTTS())
    return ws, s


def turn_done(ws, n):
    return any(m.get("turn") == n for m in ws.of("turn_done"))


async def start_call(ws, lang="en"):
    ws.push_text({"type": "start", "language": lang})
    assert await wait_for(lambda: turn_done(ws, 0))


def test_greeting_then_normal_turn():
    async def scenario():
        ws, s = make()
        runner = asyncio.create_task(s.run())
        await start_call(ws)
        ws.push_audio()
        assert await wait_for(lambda: turn_done(ws, 1))
        ws.disconnect()
        await runner
        agent_lines = [m for m in ws.of("transcript") if m["role"] == "agent" and m["turn"] == 1]
        assert agent_lines[-1]["text"] == "Sure, I can help with that. Could I take your full name?"
        assert {"stt_ms", "llm_first_token_ms", "first_audio_ms", "total_ms"} <= ws.of("metrics")[0].keys()
        assert s.history[-1]["role"] == "assistant"
    asyncio.run(scenario())


def test_regex_emergency_skips_llm():
    async def scenario():
        groq = FakeGroq(transcript="I have chest pain")
        ws, s = make(groq)
        runner = asyncio.create_task(s.run())
        await start_call(ws)
        ws.push_audio()
        assert await wait_for(lambda: turn_done(ws, 1))
        ws.disconnect()
        await runner
        assert ws.of("emergency") and groq.calls == []
        assert s.ctx.emergency == "breathing_or_chest"
    asyncio.run(scenario())


def test_llm_flagged_emergency_speaks_fixed_script_and_stops():
    async def scenario():
        groq = FakeGroq(transcript="my husband looks very grey and sweaty",
                        responses=[[("text", "I'm worried about that. "), tool_call("flag_emergency", category="possible heart attack")],
                                   [("text", "This second call must never happen.")]])
        tts = FakeTTS()
        ws, s = make(groq, tts)
        runner = asyncio.create_task(s.run())
        await start_call(ws)
        ws.push_audio()
        assert await wait_for(lambda: turn_done(ws, 1))
        ws.disconnect()
        await runner
        assert len(groq.calls) == 1
        assert any("999" in t for t, _ in tts.spoken)
        assert ws.of("emergency")[0]["category"] == "possible heart attack"
    asyncio.run(scenario())


def test_tool_loop_verifies_then_books():
    async def scenario():
        groq = FakeGroq(
            transcript="I'm Priya Sharma, born 14 March 1988, I need an appointment",
            responses=[
                [("text", "Let me check that for you. "), tool_call("verify_patient", full_name="Priya Sharma", date_of_birth="1988-03-14")],
                [tool_call("find_appointment_slots", appointment_type="gp")],
                [("text", "Thanks Priya. I have two slots, would you like the first one?")],
            ],
        )
        ws, s = make(groq)
        runner = asyncio.create_task(s.run())
        await start_call(ws)
        ws.push_audio()
        assert await wait_for(lambda: turn_done(ws, 1))
        ws.disconnect()
        await runner
        assert s.ctx.patient["full_name"] == "Priya Sharma"
        assert [e["name"] for e in ws.of("tool_event")] == ["verify_patient", "find_appointment_slots"]
        assert len(groq.calls) == 3
        assert any(m.get("role") == "tool" for m in groq.calls[1])  # tool result fed back to the model
        spoken = [m for m in ws.of("transcript") if m["role"] == "agent" and m["turn"] == 1][-1]["text"]
        assert spoken.startswith("Let me check that for you.") and "Thanks Priya" in spoken
    asyncio.run(scenario())


def test_guardrail_replaces_medical_advice_and_stops():
    async def scenario():
        groq = FakeGroq(responses=[[("text", "You should take 500 mg of paracetamol. "), ("text", "Then rest well.")]])
        tts = FakeTTS()
        ws, s = make(groq, tts)
        runner = asyncio.create_task(s.run())
        await start_call(ws)
        ws.push_audio()
        assert await wait_for(lambda: turn_done(ws, 1))
        ws.disconnect()
        await runner
        said = " ".join(t for t, _ in tts.spoken)
        assert "500 mg" not in said and "not able to give medical advice" in said and "rest well" not in said
        assert len(s.ctx.guardrail_events) == 1
    asyncio.run(scenario())


def test_barge_in_cancels_turn_and_keeps_only_spoken_sentences():
    async def scenario():
        groq = FakeGroq(responses=[[("text", "First sentence is spoken here. "), ("text", "Second sentence never gets heard. "), ("text", "Third one either.")]])
        tts = FakeTTS(delay=0.15)
        ws, s = make(groq, tts)
        runner = asyncio.create_task(s.run())
        await start_call(ws)
        ws.push_audio()
        assert await wait_for(lambda: any(t == "First sentence is spoken here." for t, _ in tts.spoken))
        ws.push_text({"type": "barge_in"})
        await asyncio.sleep(0.4)
        assert not turn_done(ws, 1)
        assert s.history[-1] == {"role": "assistant", "content": "First sentence is spoken here."}
        ws.disconnect()
        await runner
    asyncio.run(scenario())


def test_llm_failure_gets_spoken_apology():
    async def scenario():
        ws, s = make(FakeGroq(llm_error=GroqError(429, "rate limited")))
        runner = asyncio.create_task(s.run())
        await start_call(ws)
        ws.push_audio()
        assert await wait_for(lambda: turn_done(ws, 1))
        ws.disconnect()
        await runner
        assert any("Sorry" in m["text"] for m in ws.of("transcript"))
    asyncio.run(scenario())


def test_silence_hallucination_is_ignored():
    async def scenario():
        ws, s = make(FakeGroq(transcript="Thank you."))
        runner = asyncio.create_task(s.run())
        await start_call(ws)
        ws.push_audio()
        await asyncio.sleep(0.2)
        ws.disconnect()
        await runner
        assert not [m for m in ws.of("transcript") if m["role"] == "user"]
    asyncio.run(scenario())


def test_hindi_reply_is_synthesised_as_hindi():
    async def scenario():
        groq = FakeGroq(transcript="मुझे अपॉइंटमेंट चाहिए", responses=[[("text", "ज़रूर, मैं मदद करूँगी। "), ("text", "आपका पूरा नाम क्या है?")]])
        tts = FakeTTS()
        ws, s = make(groq, tts)
        runner = asyncio.create_task(s.run())
        await start_call(ws, "auto")
        ws.push_audio()
        assert await wait_for(lambda: turn_done(ws, 1))
        ws.disconnect()
        await runner
        assert tts.spoken[-1][1] == "hi"
    asyncio.run(scenario())


def test_end_call_sends_structured_notes():
    async def scenario():
        groq = FakeGroq(transcript="Priya Sharma 14 March 1988, book me in",
                        responses=[[tool_call("verify_patient", full_name="Priya Sharma", date_of_birth="1988-03-14")],
                                   [tool_call("find_appointment_slots", appointment_type="gp")],
                                   [tool_call("book_appointment", slot_id="GP-1", reason="repeat sore throat")],
                                   [("text", "You're booked in.")]])
        ws, s = make(groq)
        runner = asyncio.create_task(s.run())
        await start_call(ws)
        ws.push_audio()
        assert await wait_for(lambda: turn_done(ws, 1))
        ws.push_text({"type": "end"})
        await runner
        notes = ws.of("call_notes")[0]["notes"]
        assert notes["caller"] == {"name": "Priya Sharma", "verified": True}
        assert notes["summary"] == "Caller booked a GP appointment."
        assert [a["type"] for a in notes["actions"]] == ["identity_verified", "appointment_booked"]
        assert notes["urgency"] == "routine"
    asyncio.run(scenario())


def test_notes_fall_back_when_model_output_is_invalid():
    async def scenario():
        groq = FakeGroq(notes="not json at all")
        ws, s = make(groq)
        runner = asyncio.create_task(s.run())
        await start_call(ws)
        ws.push_audio()
        assert await wait_for(lambda: turn_done(ws, 1))
        ws.push_text({"type": "end"})
        await runner
        notes = ws.of("call_notes")[0]["notes"]
        assert notes["summary"].startswith("Call handled by the AI receptionist")
    asyncio.run(scenario())


def test_dropped_call_does_not_crash():
    async def scenario():
        ws, s = make()
        runner = asyncio.create_task(s.run())
        await start_call(ws)
        ws.disconnect()
        await runner
        assert not ws.of("call_notes")
    asyncio.run(scenario())


def test_tts_chain_falls_back_to_browser_and_trips_breaker():
    async def scenario():
        s = Settings(groq_api_key="x", tts_order_en=("orpheus", "browser"))
        http = httpx.AsyncClient(base_url=s.groq_base_url, transport=httpx.MockTransport(lambda r: httpx.Response(500, text="down")))
        engine = TTSEngine(s, GroqClient(s, http))
        for _ in range(3):
            assert (await engine.synthesize("hello", "en")).kind == "browser"
        assert not engine._available("orpheus")
    asyncio.run(scenario())


def test_groq_event_stream_assembles_text_and_fragmented_tool_calls():
    async def scenario():
        sse = (
            'data: {"choices":[{"delta":{"role":"assistant","content":"Hel"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"verify_patient","arguments":"{\\"full_na"}}]}}]}\n\n'
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"me\\": \\"A B\\"}"}}]}}]}\n\n'
            "data: [DONE]\n\n"
        )
        s = Settings(groq_api_key="x")
        http = httpx.AsyncClient(base_url=s.groq_base_url, transport=httpx.MockTransport(lambda r: httpx.Response(200, text=sse)))
        events = [e async for e in GroqClient(s, http).chat_events([{"role": "user", "content": "hi"}])]
        assert events[0] == ("text", "Hel") and events[1] == ("text", "lo")
        kind, calls = events[2]
        assert kind == "tool_calls" and calls[0]["function"]["name"] == "verify_patient"
        assert json.loads(calls[0]["function"]["arguments"]) == {"full_name": "A B"}
    asyncio.run(scenario())
