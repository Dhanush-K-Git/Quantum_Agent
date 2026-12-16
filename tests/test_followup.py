import asyncio

from fastapi.testclient import TestClient

from app.config import Settings
from app.context import CallContext
from app.followup import FollowUpStore, build_sms, valid_client_id
from app.main import app
from tests.test_session import FakeGroq, FakeTTS, FakeWS, make, start_call, tool_call, turn_done, wait_for  # noqa: F401
from app.session import CallSession


def test_sms_variants():
    c = CallContext()
    assert "call you back" in build_sms(c, "Elmwood Surgery")
    c.patient = {"id": 1, "full_name": "Priya Sharma", "first_name": "Priya", "repeat_meds": []}
    c.log("appointment_booked", "booked GP appointment on Monday 14 December at 09:10")
    sms = build_sms(c, "Elmwood Surgery")
    assert sms.startswith("Hi Priya") and "Monday 14 December at 09:10" in sms
    c.emergency = "chest pain"
    assert "999" in build_sms(c, "Elmwood Surgery")


def test_store_is_single_use_and_validates_ids():
    store = FollowUpStore()
    store.put("abcdefgh-1234", {"sms": "x"})
    assert store.pop("abcdefgh-1234") == {"sms": "x"}
    assert store.pop("abcdefgh-1234") is None
    assert not valid_client_id("../../etc") and not valid_client_id("short") and valid_client_id("abcdefgh-1234")


def _session_with_store():
    ws = FakeWS()
    store = FollowUpStore()
    groq = FakeGroq(transcript="I'm Priya Sharma, 14 March 1988",
                    responses=[[tool_call("verify_patient", full_name="Priya Sharma", date_of_birth="1988-03-14")],
                               [("text", "Thanks Priya, what do you need?")]])
    return ws, store, CallSession(ws, Settings(groq_api_key="x"), groq, FakeTTS(), store)


def test_dropped_call_stores_sms_but_clean_end_does_not():
    async def scenario():
        ws, store, s = _session_with_store()
        runner = asyncio.create_task(s.run())
        ws.push_text({"type": "start", "language": "en", "client_id": "dropped-call-0001"})
        assert await wait_for(lambda: turn_done(ws, 0))
        ws.push_audio()
        assert await wait_for(lambda: turn_done(ws, 1))
        ws.disconnect()  # no "end": the call dropped
        await runner
        item = store.pop("dropped-call-0001")
        assert item and "Priya" in item["sms"] and item["notes"]["dropped_call"] is True

        ws, store, s = _session_with_store()
        runner = asyncio.create_task(s.run())
        ws.push_text({"type": "start", "language": "en", "client_id": "clean-end-0001"})
        assert await wait_for(lambda: turn_done(ws, 0))
        ws.push_audio()
        assert await wait_for(lambda: turn_done(ws, 1))
        ws.push_text({"type": "end"})
        await runner
        assert store.pop("clean-end-0001") is None
    asyncio.run(scenario())


def test_followup_endpoint_returns_once():
    with TestClient(app) as client:
        client.app.state.followups.put("endpoint-test-01", {"sms": "hello"})
        assert client.get("/api/followup/endpoint-test-01").json() == {"followup": {"sms": "hello"}}
        assert client.get("/api/followup/endpoint-test-01").json() == {"followup": None}
        assert client.get("/api/followup/bad id").status_code in (400, 404)


# ---- model handling, fallback, diagnostics ---------------------------------------------------
import json as _json

import httpx as _httpx

from app.groq_client import GroqClient as _GroqClient, GroqError as _GroqError


def test_retired_model_in_env_is_ignored(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "llama-3.3-70b-versatile")
    s = Settings.from_env()
    assert s.llm_model == "openai/gpt-oss-120b"


def _sse(text):
    return ('data: {"choices":[{"delta":{"content":"%s"}}]}\n\ndata: [DONE]\n\n' % text)


def test_model_fallback_when_primary_is_gone():
    async def scenario():
        seen = []

        def handler(request):
            model = _json.loads(request.content)["model"]
            seen.append(model)
            if model == "openai/gpt-oss-120b":
                return _httpx.Response(404, text='{"error":{"message":"model_not_found"}}')
            return _httpx.Response(200, text=_sse("hello"))

        s = Settings(groq_api_key="x")
        client = _GroqClient(s, _httpx.AsyncClient(base_url=s.groq_base_url, transport=_httpx.MockTransport(handler)))
        events = [e async for e in client.chat_events([{"role": "user", "content": "hi"}])]
        assert events == [("text", "hello")]
        assert seen == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"] and client.last_model == "openai/gpt-oss-20b"
    asyncio.run(scenario())


def test_bad_tool_call_does_not_trigger_fallback():
    async def scenario():
        s = Settings(groq_api_key="x")
        http = _httpx.AsyncClient(base_url=s.groq_base_url, transport=_httpx.MockTransport(
            lambda r: _httpx.Response(400, text='{"error":{"code":"tool_use_failed"}}')))
        client = _GroqClient(s, http)
        try:
            [e async for e in client.chat_events([{"role": "user", "content": "hi"}])]
            raise AssertionError("expected an error")
        except _GroqError as exc:
            assert "tool_use_failed" in str(exc)
    asyncio.run(scenario())


def test_gpt_oss_requests_low_reasoning_effort():
    async def scenario():
        bodies = []

        def handler(request):
            bodies.append(_json.loads(request.content))
            return _httpx.Response(200, text=_sse("ok"))

        s = Settings(groq_api_key="x")
        client = _GroqClient(s, _httpx.AsyncClient(base_url=s.groq_base_url, transport=_httpx.MockTransport(handler)))
        [e async for e in client.chat_events([{"role": "user", "content": "hi"}])]
        assert bodies[0]["reasoning_effort"] == "low" and bodies[0]["max_completion_tokens"] == 700
    asyncio.run(scenario())


def test_selftest_is_local_only_and_config_endpoint_works():
    with TestClient(app) as client:
        assert client.get("/api/selftest").status_code == 403  # TestClient is not 127.0.0.1
        cfg = client.get("/api/config").json()
        assert cfg["agent_name"] == "Ava" and cfg["surgery_name"] == "Elmwood Surgery"
        assert {"name": "Priya Sharma", "dob": "1988-03-14"} in cfg["test_patients"]


def test_unsupported_detected_language_is_retried_as_english():
    async def scenario():
        calls = []

        class TamilThenEnglish(FakeGroq):
            async def transcribe(self, wav, language=None):
                calls.append(language)
                if language is None:
                    return {"text": "கனைப்புக்கும் போய்ண்ட்மேன்ட்டா", "language": "tamil", "segments": []}
                return {"text": "Can I book an appointment please?", "language": "english", "segments": []}

        ws, s = make(TamilThenEnglish())
        runner = asyncio.create_task(s.run())
        await start_call(ws, "auto")
        ws.push_audio()
        assert await wait_for(lambda: turn_done(ws, 1))
        ws.disconnect()
        await runner
        assert calls == [None, "en"]
        assert any(m["text"] == "Can I book an appointment please?" for m in ws.of("transcript") if m["role"] == "user")
    asyncio.run(scenario())


def test_low_confidence_transcript_asks_to_repeat_without_calling_the_model():
    async def scenario():
        class Unsure(FakeGroq):
            async def transcribe(self, wav, language=None):
                return {"text": "my name is Danesh Koomar", "language": "english",
                        "segments": [{"avg_logprob": -1.6, "no_speech_prob": 0.05}]}

        groq = Unsure()
        ws, s = make(groq)
        runner = asyncio.create_task(s.run())
        await start_call(ws)
        ws.push_audio()
        assert await wait_for(lambda: turn_done(ws, 1))
        ws.disconnect()
        await runner
        assert groq.calls == []
        assert any("didn't quite catch" in m["text"] for m in ws.of("transcript") if m["role"] == "agent")
    asyncio.run(scenario())


def test_whisper_prompt_includes_patient_names():
    s = Settings(groq_api_key="x", demo_patients=("Dhanush Kumar:1999-05-20",))
    prompt = _GroqClient(s)._stt_prompt()
    assert "Priya Sharma" in prompt and "Dhanush Kumar" in prompt


def test_hourly_call_cap_protects_the_shared_quota():
    with TestClient(app) as client:
        client.app.state.settings = Settings(groq_api_key="x", max_calls_per_hour=1)
        with client.websocket_connect("/ws/call"):
            pass
        with client.websocket_connect("/ws/call") as ws:
            assert "hourly call limit" in ws.receive_json()["message"]


def test_looping_model_cannot_retry_verification_or_repeat_itself():
    """Regression for the live failure: the model re-called verify_patient with the same failing details
    several times in one reply and apologised each time, producing a minute-long monologue."""
    async def scenario():
        bad = tool_call("verify_patient", full_name="Danesh Koomar", date_of_birth="1999-05-20")
        ask = ("text", "Sorry, I didn't catch that. Could you please repeat your full name and date of birth? ")
        groq = FakeGroq(transcript="my name is Dhanush Kumar, born twentieth of May 1999",
                        responses=[[ask, bad], [ask, bad], [ask, bad], [ask, bad],
                                   [("text", "I'm still unable to verify you. Could you spell your name?")]])
        tts = FakeTTS()
        ws, s = make(groq, tts)
        runner = asyncio.create_task(s.run())
        await start_call(ws)
        ws.push_audio()
        assert await wait_for(lambda: turn_done(ws, 1))
        ws.disconnect()
        await runner
        assert s.ctx.verify_attempts == 1  # one real attempt, not four
        said = [t for t, _ in tts.spoken if t != tts.spoken[0][0]]
        assert len(said) <= 3, said  # the apology is spoken once, not on every loop
        assert len({t.lower() for t in said}) == len(said)
    asyncio.run(scenario())


def test_failed_verification_tells_staff_what_was_heard():
    from app.db import SurgeryDB
    from app.tools import run_tool
    c = CallContext(db=SurgeryDB())
    r = run_tool("verify_patient", {"full_name": "Danesh Koomar", "date_of_birth": "20 May 1999"}, c)
    assert "Ava heard: Danesh Koomar, 1999-05-20" in r["ui"]
    c.begin_turn()
    again = run_tool("verify_patient", {"full_name": "Danesh Koomar", "date_of_birth": "20 May 1999"}, c)
    assert again["verified"] is False and c.verify_attempts == 2
    again2 = run_tool("verify_patient", {"full_name": "x", "date_of_birth": "1 Jan 2000"}, c)
    assert again2["error"] == "already_tried_this_turn" and c.verify_attempts == 2


# ---- one question per turn (regression for the repeated-question reply) -----------------------
def _spoken_after_turn(groq):
    async def scenario():
        tts = FakeTTS()
        ws, s = make(groq, tts)
        runner = asyncio.create_task(s.run())
        await start_call(ws)
        ws.push_audio()
        assert await wait_for(lambda: turn_done(ws, 1))
        ws.disconnect()
        await runner
        return [t for t, _ in tts.spoken][1:], groq, ws  # [1:] skips the greeting
    return asyncio.run(scenario())


def test_question_is_asked_once_even_across_tool_rounds():
    """The reply in the screenshot: the same question asked three ways after a tool call."""
    groq = FakeGroq(transcript="Can I book an appointment? Is there a slot available?", responses=[
        [("text", "Sure, could you tell me in a few words what the appointment is for? Just a brief reason, please. "),
         tool_call("find_appointment_slots", appointment_type="gp")],
        [("text", "Could you let me know the reason for the appointment in a few words? I'm sorry, I didn't catch that.")],
    ])
    said, groq, ws = _spoken_after_turn(groq)
    assert said == ["Sure, could you tell me in a few words what the appointment is for?"]
    assert len(groq.calls) == 2  # the tool still ran and the model still saw the result
    assert [e["name"] for e in ws.of("tool_event")] == ["find_appointment_slots"]


def test_text_after_the_first_question_in_one_reply_is_dropped():
    groq = FakeGroq(responses=[[("text", "What is it for? Just a brief reason please. Also, which day suits you?")]])
    said, _, _ = _spoken_after_turn(groq)
    assert said == ["What is it for?"]


def test_statement_then_question_across_tool_rounds_is_fully_spoken():
    groq = FakeGroq(responses=[
        [("text", "Let me check that for you. "), tool_call("find_appointment_slots", appointment_type="gp")],
        [("text", "I have Tuesday at ten thirty or Wednesday at two. Which suits you?")],
    ])
    said, _, _ = _spoken_after_turn(groq)
    assert said == ["Let me check that for you.", "I have Tuesday at ten thirty or Wednesday at two.", "Which suits you?"]


def test_stray_ellipses_are_cleaned_before_speech():
    from app.textutil import clean_for_speech
    assert clean_for_speech("Just a brief reason, please.......Could you say") == "Just a brief reason, please.Could you say"
    assert clean_for_speech("Well\u2026 okay") == "Well. okay"


def test_prompt_is_short_and_states_the_one_question_rule():
    from app.prompts import build_system_prompt
    prompt = build_system_prompt(Settings(groq_api_key="x"))
    assert "at most ONE question" in prompt and "in this order" in prompt
    assert len(prompt.split()) < 520
