"""Per-call state that tools mutate. Lives outside the LangGraph state on purpose.

If a barge-in cancels a turn halfway through, graph state is discarded but this survives,
so 'who is verified' and 'what was done' are always true to what actually happened.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .db import SurgeryDB


@dataclass
class CallContext:
    db: SurgeryDB = field(default_factory=SurgeryDB)
    patient: dict | None = None
    offered_slot: dict | None = None  # the one slot Ava has just offered; "yes" books exactly this
    offered_ids: set = field(default_factory=set)
    verify_attempts: int = 0
    actions: list[dict] = field(default_factory=list)
    emergency: str | None = None
    transfer_reason: str | None = None
    guardrail_events: list[str] = field(default_factory=list)
    language: str = "en"
    turns: int = 0
    started_at: float = field(default_factory=time.time)
    # Reset at the start of every caller utterance (see begin_turn)
    verify_tried_this_turn: bool = False
    turn_calls: set = field(default_factory=set)

    def begin_turn(self) -> None:
        self.verify_tried_this_turn = False
        self.turn_calls = set()

    def log(self, kind: str, detail: str) -> None:
        self.actions.append({"type": kind, "detail": detail})

    def facts_for_prompt(self) -> str:
        who = f"verified as {self.patient['full_name']}" if self.patient else "not verified yet"
        done = "; ".join(a["detail"] for a in self.actions) or "nothing yet"
        return f"Caller is {who}. Actions already completed on this call: {done}."
