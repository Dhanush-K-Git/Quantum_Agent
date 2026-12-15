"""One-call health check for every external dependency, so a failure is visible without log digging.

Served at /api/selftest, and only to requests from the same machine (it spends API quota).
"""
from __future__ import annotations

from .config import Settings
from .groq_client import GroqClient
from .tools import TOOLS
from .tts import TTSEngine


def _err(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"[:400]


async def run_selftest(settings: Settings, groq: GroqClient, tts: TTSEngine) -> dict:
    out: dict = {"configured": {"llm": settings.llm_model, "fallbacks": list(settings.llm_fallback_models),
                                "stt": settings.stt_model, "tts_en": list(settings.tts_order_en), "tts_hi": list(settings.tts_order_hi)}}
    try:
        ids = await groq.list_models()
        out["models"] = {
            "ok": True, "count": len(ids),
            "llm_listed": settings.llm_model in ids, "stt_listed": settings.stt_model in ids,
            "orpheus_listed": settings.orpheus_model in ids,
            "chat_models_available": sorted(i for i in ids if "gpt-oss" in i or "qwen" in i or "llama" in i)[:12],
        }
    except Exception as exc:  # noqa: BLE001
        out["models"] = {"ok": False, "error": _err(exc), "hint": "Check GROQ_API_KEY in .env"}
    try:
        text = ""
        async for kind, value in groq.chat_events(
            [{"role": "user", "content": "Reply with just the word: ready"}], tools=TOOLS, temperature=0.1
        ):
            if kind == "text":
                text += value
        out["llm"] = {"ok": True, "model_used": groq.last_model, "reply": text.strip()[:60]}
    except Exception as exc:  # noqa: BLE001
        out["llm"] = {"ok": False, "error": _err(exc)}
    for provider, lang in (("orpheus", "en"), ("edge", "en"), ("edge", "hi")):
        key = f"tts_{provider}_{lang}"
        try:
            result = await tts._run(provider, "Hello, this is a test.", lang)
            out[key] = {"ok": True, "bytes": len(result.data)}
        except Exception as exc:  # noqa: BLE001
            out[key] = {"ok": False, "error": _err(exc)}
    out["all_ok"] = all(v.get("ok") for k, v in out.items() if isinstance(v, dict) and "ok" in v and not k.startswith("tts_edge"))
    return out
