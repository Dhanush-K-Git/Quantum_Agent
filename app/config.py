"""Central configuration. Every tunable lives here and can be overridden in .env.

Each field is read from the environment variable with the same name in UPPER_CASE
(e.g. llm_model -> LLM_MODEL). Tuples are comma separated.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, fields
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger("quantum.config")

# Models Groq has shut down. If an old .env still names one, we ignore it instead of failing every call.
RETIRED_MODELS = {
    "llama-3.3-70b-versatile", "llama-3.1-8b-instant", "llama3-70b-8192", "llama3-8b-8192",
    "qwen/qwen3-32b", "qwen/qwen3.6-27b", "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct", "playai-tts",
}


@dataclass(frozen=True)
class Settings:
    # Groq
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-120b"
    llm_fallback_models: tuple[str, ...] = ("openai/gpt-oss-20b",)
    llm_reasoning_effort: str = "low"  # gpt-oss models think before answering; low keeps voice replies fast
    stt_model: str = "whisper-large-v3"  # more accurate than -turbo on accented speech, a little slower
    llm_max_tokens: int = 700  # reasoning tokens count too, so this is larger than the spoken reply needs
    max_history: int = 20
    max_tool_iterations: int = 4

    # Text to speech
    orpheus_model: str = "canopylabs/orpheus-v1-english"
    orpheus_voice: str = "hannah"
    edge_voice_en: str = "en-GB-SoniaNeural"
    edge_voice_hi: str = "hi-IN-SwaraNeural"
    tts_order_en: tuple[str, ...] = ("orpheus", "edge", "browser")
    tts_order_hi: tuple[str, ...] = ("edge", "browser")
    tts_timeout_seconds: int = 10

    # Speech recognition quality: replies are not acted on when Whisper's own confidence is below this
    stt_min_logprob: float = -1.0

    # Extra fictional patients so you can demo with your own name: "Full Name:YYYY-MM-DD,Other Name:YYYY-MM-DD"
    demo_patients: tuple[str, ...] = ()

    # Persona
    agent_name: str = "Ava"
    surgery_name: str = "Elmwood Surgery"

    # Public-link protection
    max_call_seconds: int = 300
    max_concurrent_calls: int = 3
    max_calls_per_hour: int = 60  # across everyone, so a shared link cannot drain the free Groq quota

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        values: dict[str, object] = {}
        for f in fields(cls):
            raw = os.getenv(f.name.upper())
            if raw is None or raw.strip() == "":
                continue
            default = getattr(defaults, f.name)
            if isinstance(default, tuple):
                values[f.name] = tuple(p.strip() for p in raw.split(",") if p.strip())
            elif isinstance(default, float):
                values[f.name] = float(raw)
            elif isinstance(default, int):
                values[f.name] = int(raw)
            else:
                values[f.name] = raw.strip()
        for key in ("llm_model",):
            if values.get(key) in RETIRED_MODELS:
                log.warning("%s=%s was retired by Groq; using the default %s instead", key.upper(), values[key], getattr(defaults, key))
                del values[key]
        if any(m in RETIRED_MODELS for m in values.get("llm_fallback_models", ())):
            values["llm_fallback_models"] = tuple(m for m in values["llm_fallback_models"] if m not in RETIRED_MODELS)
        return cls(**values)


@lru_cache
def get_settings() -> Settings:
    return Settings.from_env()
