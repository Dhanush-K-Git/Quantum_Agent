"""Dropped-call follow-up. Real texts need a paid SMS provider, so the demo stores the message
the surgery WOULD have sent and the page displays it as a text-message card.

Records are keyed by a random id the browser generates, held in memory only, expire after an
hour, and are handed over once (popped) so one visitor can never read another's.
"""
from __future__ import annotations

import re
import time

from .context import CallContext

_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")


def valid_client_id(client_id: object) -> bool:
    return isinstance(client_id, str) and bool(_ID.match(client_id))


class FollowUpStore:
    TTL_SECONDS = 3600
    MAX_ITEMS = 500

    def __init__(self) -> None:
        self._items: dict[str, tuple[float, dict]] = {}

    def _purge(self) -> None:
        cutoff = time.time() - self.TTL_SECONDS
        for key in [k for k, (ts, _) in self._items.items() if ts < cutoff]:
            del self._items[key]
        while len(self._items) > self.MAX_ITEMS:
            del self._items[min(self._items, key=lambda k: self._items[k][0])]

    def put(self, client_id: str, item: dict) -> None:
        self._purge()
        self._items[client_id] = (time.time(), item)

    def pop(self, client_id: str) -> dict | None:
        self._purge()
        entry = self._items.pop(client_id, None)
        return entry[1] if entry else None


def build_sms(ctx: CallContext, surgery: str) -> str:
    first = ctx.patient["first_name"] if ctx.patient else None
    if ctx.emergency:
        return (f"If you or someone else is in danger, call 999 now. For urgent advice, NHS 111 is open "
                f"24 hours a day. - {surgery}")
    done = [a["detail"] for a in ctx.actions if a["type"] not in ("identity_verified",)]
    if done:
        what = " and ".join(done)
        return (f"Hi {first or 'there'}, we got cut off, but this is already done: {what}. "
                f"Reply CHANGE if that is not right. - {surgery}")
    if ctx.language == "hi":
        name = f" {first}" if first else ""
        return (f"नमस्ते{name}, हमारी कॉल कट गई। अपना अनुरोध पूरा करने के लिए YES लिखकर जवाब दें, "
                f"टीम आपको वापस कॉल करेगी। - {surgery}")
    return (f"Hi {first or 'there'}, we were cut off before we finished your request. "
            f"Reply YES and the team will call you back. - {surgery}")
