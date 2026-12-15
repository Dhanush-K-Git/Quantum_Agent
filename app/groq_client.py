"""Thin async wrapper over Groq's OpenAI-compatible REST API (plain httpx, no SDK).

Why httpx and not the SDK: three endpoints are all we need, streaming is a few lines of
SSE parsing, and it makes every failure mode (429s, timeouts) explicit and testable
with httpx.MockTransport.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator

import httpx

from .config import Settings

log = logging.getLogger("quantum.groq")


class GroqError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"Groq API error {status}: {message}")
        self.status = status


class GroqClient:
    def __init__(self, settings: Settings, http: httpx.AsyncClient | None = None):
        self._s = settings
        self.last_model: str | None = None
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(
            base_url=settings.groq_base_url, timeout=httpx.Timeout(30.0, connect=10.0)
        )

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._s.groq_api_key}"}

    async def _post(self, path: str, **kwargs) -> httpx.Response:
        """POST with one quick retry on rate limit / transient server errors."""
        resp: httpx.Response | None = None
        for attempt in range(2):
            resp = await self._http.post(path, headers=self._headers(), **kwargs)
            if resp.status_code in (429, 500, 502, 503) and attempt == 0:
                log.warning("Groq %s returned %s, retrying once", path, resp.status_code)
                await asyncio.sleep(0.6)
                continue
            break
        assert resp is not None
        if resp.status_code >= 400:
            raise GroqError(resp.status_code, resp.text[:300])
        return resp

    STT_HINT = "A phone call to a GP surgery in England: appointment, repeat prescription, fit note, date of birth."

    def _stt_prompt(self) -> str:
        """Vocabulary hint for Whisper. Including the real patient names helps it spell them correctly."""
        from .db import all_patient_names, parse_demo_patients
        names = all_patient_names(parse_demo_patients(self._s.demo_patients))
        return f"{self.STT_HINT} Names that may be spoken: {', '.join(names)}."

    async def transcribe(self, wav: bytes, language: str | None = None) -> dict:
        """Speech to text. Returns Groq's verbose_json (text, language, segments)."""
        data = {"model": self._s.stt_model, "response_format": "verbose_json", "temperature": "0"}
        if language:
            data["language"] = language
        if language != "hi":
            data["prompt"] = self._stt_prompt()  # nudges vocabulary and spelling towards what callers actually say
        resp = await self._post(
            "audio/transcriptions", data=data, files={"file": ("utterance.wav", wav, "audio/wav")}
        )
        return resp.json()

    # ------------------------------------------------------------------ models
    def _models(self) -> list[str]:
        return [self._s.llm_model, *[m for m in self._s.llm_fallback_models if m != self._s.llm_model]]

    @staticmethod
    def _should_fall_back(exc: GroqError) -> bool:
        """Fall back for a missing, retired or rate-limited model, but not for a malformed tool call."""
        text = str(exc).lower()
        if exc.status in (404, 429, 503):
            return True
        return exc.status == 400 and any(w in text for w in ("decommission", "does not exist", "model_not_found", "no longer supported"))

    def _chat_payload(self, model: str, messages: list[dict], *, stream: bool, temperature: float, max_tokens: int | None) -> dict:
        payload: dict = {"model": model, "messages": messages, "stream": stream, "temperature": temperature,
                         "max_completion_tokens": max_tokens or self._s.llm_max_tokens}
        if model.startswith("openai/gpt-oss") and self._s.llm_reasoning_effort:
            payload["reasoning_effort"] = self._s.llm_reasoning_effort
        return payload

    async def list_models(self) -> list[str]:
        resp = await self._http.get("models", headers=self._headers())
        if resp.status_code >= 400:
            raise GroqError(resp.status_code, resp.text[:300])
        return [m["id"] for m in resp.json().get("data", [])]

    # -------------------------------------------------------------------- chat
    async def chat_events(
        self, messages: list[dict], *, tools: list[dict] | None = None,
        temperature: float = 0.3, max_tokens: int | None = None,
    ) -> AsyncIterator[tuple[str, object]]:
        """Stream one model call as events: ("text", delta) ... then ("tool_calls", [...]) if any.

        Tries the configured model first, then the fallbacks, but only while nothing has been
        streamed yet, so a caller never hears half of one model's answer and half of another's.
        """
        models = self._models()
        for i, model in enumerate(models):
            yielded = False
            try:
                async for event in self._chat_events_once(model, messages, tools, temperature, max_tokens):
                    yielded = True
                    yield event
                self.last_model = model
                return
            except GroqError as exc:
                if yielded or i == len(models) - 1 or not self._should_fall_back(exc):
                    raise
                log.warning("model %s unavailable (%s), trying %s", model, exc.status, models[i + 1])

    async def _chat_events_once(self, model, messages, tools, temperature, max_tokens) -> AsyncIterator[tuple[str, object]]:
        """One streamed call. Tool-call arguments arrive as JSON fragments over many chunks, so they
        are accumulated per call index and emitted once, complete, at the end of the stream."""
        payload = self._chat_payload(model, messages, stream=True, temperature=temperature, max_tokens=max_tokens)
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        calls: dict[int, dict] = {}
        async with self._http.stream("POST", "chat/completions", headers=self._headers(), json=payload) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", "replace")
                raise GroqError(resp.status_code, body[:300])
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                if delta.get("content"):  # gpt-oss also sends delta.reasoning; we never speak that
                    yield ("text", delta["content"])
                for tc in delta.get("tool_calls") or []:
                    slot = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name") and not slot["name"]:
                        slot["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]
        if calls:
            yield ("tool_calls", [
                {"id": c["id"] or f"call_{i}", "type": "function",
                 "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                for i, c in sorted(calls.items())
            ])

    async def chat_complete(
        self, messages: list[dict], *, json_mode: bool = False, temperature: float = 0.1, max_tokens: int = 900
    ) -> str:
        """One non-streaming completion (used for the end-of-call notes), with model fallback."""
        models = self._models()
        for i, model in enumerate(models):
            payload = self._chat_payload(model, messages, stream=False, temperature=temperature, max_tokens=max_tokens)
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            try:
                resp = await self._post("chat/completions", json=payload)
            except GroqError as exc:
                if i == len(models) - 1 or not self._should_fall_back(exc):
                    raise
                continue
            self.last_model = model
            return resp.json()["choices"][0]["message"].get("content") or ""
        return ""

    async def speech(self, text: str, *, model: str, voice: str) -> bytes:
        """Text to speech (Orpheus). Returns WAV bytes."""
        resp = await self._post(
            "audio/speech",
            json={"model": model, "voice": voice, "input": text, "response_format": "wav"},
        )
        return resp.content
