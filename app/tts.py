"""Text to speech with a provider fallback chain and a tiny circuit breaker.

English:  Groq Orpheus -> edge-tts -> browser speech
Hindi:    edge-tts -> browser speech
Order is configurable (TTS_ORDER_EN / TTS_ORDER_HI).

Why a chain: Orpheus only has English (and Saudi Arabic) voices, edge-tts is free but
unofficial and can be blocked from some cloud IPs, and browser speech is the floor that
always works. A provider that fails 3 times in a row is skipped for 60 seconds so one
outage does not add seconds of latency to every sentence.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

from .config import Settings
from .groq_client import GroqClient

log = logging.getLogger("quantum.tts")


@dataclass
class TTSResult:
    kind: str  # "audio" (bytes to play) or "browser" (client speaks it itself)
    provider: str
    data: bytes = b""
    mime: str = ""


class TTSEngine:
    FAIL_LIMIT = 3
    COOLDOWN_SECONDS = 60

    def __init__(self, settings: Settings, groq: GroqClient):
        self.s = settings
        self.groq = groq
        self._fails: dict[str, int] = {}
        self._skip_until: dict[str, float] = {}

    def _available(self, provider: str) -> bool:
        return time.monotonic() >= self._skip_until.get(provider, 0.0)

    def _record(self, provider: str, ok: bool) -> None:
        if ok:
            self._fails[provider] = 0
            return
        self._fails[provider] = self._fails.get(provider, 0) + 1
        if self._fails[provider] >= self.FAIL_LIMIT:
            self._skip_until[provider] = time.monotonic() + self.COOLDOWN_SECONDS
            self._fails[provider] = 0
            log.warning("TTS provider %s disabled for %ss", provider, self.COOLDOWN_SECONDS)

    async def synthesize(self, text: str, lang: str) -> TTSResult:
        order = self.s.tts_order_hi if lang == "hi" else self.s.tts_order_en
        for provider in order:
            if provider == "browser":
                return TTSResult("browser", "browser")
            if provider == "orpheus" and lang != "en":
                continue
            if not self._available(provider):
                continue
            try:
                result = await asyncio.wait_for(
                    self._run(provider, text, lang), timeout=self.s.tts_timeout_seconds
                )
                self._record(provider, True)
                return result
            except Exception as exc:  # noqa: BLE001 - any provider failure falls through
                log.warning("TTS provider %s failed: %s", provider, exc)
                self._record(provider, False)
        return TTSResult("browser", "browser")

    async def _run(self, provider: str, text: str, lang: str) -> TTSResult:
        if provider == "orpheus":
            audio = await self.groq.speech(text, model=self.s.orpheus_model, voice=self.s.orpheus_voice)
            return TTSResult("audio", "orpheus", audio, "audio/wav")
        if provider == "edge":
            return await self._edge(text, lang)
        raise ValueError(f"unknown TTS provider: {provider}")

    async def _edge(self, text: str, lang: str) -> TTSResult:
        import edge_tts  # imported lazily so tests and Orpheus-only setups do not need it

        voice = self.s.edge_voice_hi if lang == "hi" else self.s.edge_voice_en
        buf = bytearray()
        async for chunk in edge_tts.Communicate(text, voice).stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
        if not buf:
            raise RuntimeError("edge-tts returned no audio")
        return TTSResult("audio", "edge", bytes(buf), "audio/mpeg")
