"""Deterministic emergency check that runs BEFORE the LLM sees anything.

Why rules first: a safety response must not depend on a model's mood, latency or
rate limit. Day 2 adds an LLM classifier as a second layer for paraphrases the
patterns miss; this layer stays as the guaranteed floor.

Known limitation (say so in the interview): regexes miss creative phrasing, and the
negation check is intentionally narrow so that it errs towards triggering.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_NEGATION = re.compile(r"\b(no|without|not having|don'?t have|do not have|haven'?t got)\b")

_PATTERNS: dict[str, list[str]] = {
    "breathing_or_chest": [
        r"chest pain", r"pain in (?:my |the )?chest", r"(?:tight|crushing)\w* (?:in|across) (?:my |the )?chest",
        r"can'?t breathe", r"cannot breathe", r"struggling to breathe", r"difficulty breathing",
        r"trouble breathing", r"gasping",
        r"सीने में (?:तेज़ |तेज )?दर्द", r"छाती में (?:तेज़ |तेज )?दर्द", r"साँस नहीं", r"सांस नहीं", r"सांस लेने में (?:बहुत )?(?:तकलीफ|दिक्कत)",
    ],
    "stroke": [
        r"face (?:is )?droop", r"slurred speech", r"can'?t (?:move|feel) (?:my )?(?:arm|leg|side)", r"\bstroke\b",
        r"लकवा",
    ],
    "severe_bleeding": [
        r"bleeding (?:heavily|badly|a lot)", r"won'?t stop bleeding", r"heavy bleeding", r"खून (?:बहुत )?बह रहा",
    ],
    "unresponsive_or_seizure": [
        r"unconscious", r"not responding", r"unresponsive", r"passed out", r"collapsed", r"having a seizure",
        r"बेहोश", r"दौरा पड़",
    ],
    "allergic_reaction": [
        r"anaphyla", r"throat (?:is )?(?:closing|swelling)", r"(?:tongue|lips|face) (?:is |are )?swelling",
    ],
    "overdose_or_poisoning": [
        r"overdos", r"took too many (?:pills|tablets)", r"swallowed (?:bleach|poison)",
    ],
}

_SELF_HARM = [
    r"kill myself", r"end my life", r"want to die", r"suicid", r"hurt myself", r"don'?t want to be here anymore",
    r"आत्महत्या", r"मरना चाहत", r"जान दे", r"खुद को (?:नुकसान|चोट)",
]

REPLIES = {
    "emergency": {
        "en": (
            "I'm sorry you're going through this. What you've described could be an emergency. "
            "Please hang up and call 999 right now. If you can't, ask someone nearby to call for you."
        ),
        "hi": (
            "आपकी बात सुनकर मुझे चिंता हो रही है। यह आपात स्थिति हो सकती है। "
            "कृपया अभी फ़ोन रखें और तुरंत 999 पर कॉल करें। अगर आप नहीं कर सकते, तो पास के किसी व्यक्ति से कॉल करने को कहें।"
        ),
    },
    "self_harm": {
        "en": (
            "I'm really sorry you're feeling this way, and I'm glad you told me. "
            "If you might act on these thoughts, or you're in immediate danger, please call 999 now. "
            "You can also call Samaritans, free, at any time, on 116 123. Are you safe right now?"
        ),
        "hi": (
            "आप जिस दौर से गुज़र रहे हैं, उसके लिए मुझे बहुत खेद है, और आपने मुझे बताया, यह अच्छा है। "
            "अगर आप खुद को नुकसान पहुँचा सकते हैं या अभी खतरे में हैं, तो कृपया तुरंत 999 पर कॉल करें। "
            "आप सैमेरिटन्स को भी, मुफ़्त, किसी भी समय 116 123 पर कॉल कर सकते हैं। क्या आप अभी सुरक्षित हैं?"
        ),
    },
}


@dataclass(frozen=True)
class SafetyResult:
    triggered: bool
    category: str = ""
    kind: str = ""  # "emergency" or "self_harm"

    def reply(self, lang: str) -> str:
        return REPLIES[self.kind]["hi" if lang == "hi" else "en"]


def _normalise(text: str) -> str:
    return text.lower().replace("\u2019", "'").replace("\u2018", "'")


def _negated(text: str, start: int) -> bool:
    window = text[max(0, start - 25) : start]
    clause = re.split(r"[.,;!?]", window)[-1]
    return bool(_NEGATION.search(clause))


def check_emergency(text: str) -> SafetyResult:
    t = _normalise(text)
    for pattern in _SELF_HARM:
        if re.search(pattern, t):
            return SafetyResult(True, "self_harm", "self_harm")
    for category, patterns in _PATTERNS.items():
        for pattern in patterns:
            m = re.search(pattern, t)
            if m and not _negated(t, m.start()):
                return SafetyResult(True, category, "emergency")
    return SafetyResult(False)
