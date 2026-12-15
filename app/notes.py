"""End-of-call structured notes.

Two sources on purpose: facts the system KNOWS (identity, actions, emergency flags) come from
CallContext and can never be altered by the model; the model only writes the free-text
summary and classifications, and its JSON is validated with Pydantic. If the model fails,
the deterministic part still produces useful notes.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from .context import CallContext
from .groq_client import GroqClient

log = logging.getLogger("quantum.notes")

Intent = Literal["appointment", "repeat_prescription", "fit_note", "test_results", "pharmacy_first",
                 "general_enquiry", "human_request", "other"]


class LLMNotes(BaseModel):
    summary: str
    intents: list[Intent] = Field(default_factory=list)
    follow_up_required: bool = False
    follow_up_actions: list[str] = Field(default_factory=list)
    caller_sentiment: Literal["positive", "neutral", "frustrated", "distressed"] = "neutral"


_INTENT_FROM_ACTION = {
    "appointment_booked": "appointment", "appointment_cancelled": "appointment", "prescription_requested": "repeat_prescription",
    "fit_note_requested": "fit_note", "transfer_requested": "human_request",
}

_PROMPT = """You write clinical-admin call notes for a GP surgery's reception team. Using the transcript and action log, return ONLY a JSON object with these keys:
summary: two or three plain English sentences, for staff, even if the call was in another language
intents: array from [appointment, repeat_prescription, fit_note, test_results, pharmacy_first, general_enquiry, human_request, other]
follow_up_required: true if staff must do something
follow_up_actions: array of short strings
caller_sentiment: one of positive, neutral, frustrated, distressed
Do not add medical interpretation. Do not invent details that are not in the transcript."""


def _deterministic(ctx: CallContext, history: list[dict]) -> LLMNotes:
    intents = sorted({_INTENT_FROM_ACTION[a["type"]] for a in ctx.actions if a["type"] in _INTENT_FROM_ACTION})
    done = "; ".join(a["detail"] for a in ctx.actions) or "no actions were completed"
    follow = [a["detail"] for a in ctx.actions if a["type"] in
              ("prescription_requested", "fit_note_requested", "callback_requested", "transfer_requested")]
    return LLMNotes(summary=f"Call handled by the AI receptionist: {done}.", intents=intents or ["other"],
                    follow_up_required=bool(follow), follow_up_actions=follow)


async def build_notes(ctx: CallContext, history: list[dict], groq: GroqClient | None, dropped: bool = False) -> dict:
    llm_part: LLMNotes | None = None
    if groq is not None and history:
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in history if m.get("content"))
        actions = json.dumps(ctx.actions, ensure_ascii=False)
        try:
            raw = await groq.chat_complete(
                [{"role": "system", "content": _PROMPT},
                 {"role": "user", "content": f"Transcript:\n{transcript}\n\nAction log:\n{actions}"}],
                json_mode=True,
            )
            llm_part = LLMNotes.model_validate_json(raw)
        except (ValidationError, ValueError, Exception) as exc:  # noqa: BLE001 - never let notes break a call
            log.warning("LLM notes failed, using deterministic notes: %s", exc)
    notes = llm_part or _deterministic(ctx, history)

    if ctx.emergency:
        urgency = "emergency"
    elif any(a["type"] == "callback_requested" and "(urgent)" in a["detail"] for a in ctx.actions):
        urgency = "urgent"
    else:
        urgency = "routine"

    return {
        "caller": {"name": ctx.patient["full_name"] if ctx.patient else None, "verified": ctx.patient is not None},
        "language": ctx.language,
        "urgency": urgency,
        "summary": notes.summary,
        "intents": notes.intents,
        "follow_up_required": notes.follow_up_required or bool(ctx.emergency) or bool(ctx.transfer_reason),
        "follow_up_actions": notes.follow_up_actions,
        "caller_sentiment": notes.caller_sentiment,
        "actions": ctx.actions,
        "emergency_category": ctx.emergency,
        "transfer_reason": ctx.transfer_reason,
        "guardrail_events": len(ctx.guardrail_events),
        "dropped_call": dropped,
        "turns": ctx.turns,
        "duration_seconds": int(time.time() - ctx.started_at),
    }
