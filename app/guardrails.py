"""Sentence-level output guard. Runs on every sentence BEFORE it is spoken.

Because replies stream, we cannot inspect a whole answer first, so each sentence is checked
as it leaves the chunker. A hit replaces the sentence with a safe line and ends the reply.
English patterns only; Hindi output relies on the prompt rules (a stated limitation).
"""
from __future__ import annotations

import re

SAFE_LINE = {
    "en": "I'm not able to give medical advice, but I can ask the clinical team to call you, or you can ring NHS 111.",
    "hi": "मैं चिकित्सा सलाह नहीं दे सकती, लेकिन मैं क्लिनिकल टीम से आपको कॉल करवा सकती हूँ, या आप एनएचएस 111 पर कॉल कर सकते हैं।",
}

_MEDICAL = [
    r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|ml|milligrams?|micrograms?)\b",
    r"\byou (?:should|need to|must|can) (?:take|stop taking|increase|reduce|double)\b",
    r"\byou (?:probably |likely |may |might )?(?:have|got) (?:a |an )?(?:\w+ )?(?:infection|cancer|diabetes|flu|virus|asthma|anxiety|depression)\b",
    r"\b(?:it'?s|it is|that'?s|that is|this is) (?:probably |likely )?(?:nothing serious|not serious|nothing to worry about|just a virus)\b",
    r"\b(?:sounds|looks) like (?:a |an )?\w*\s?(?:infection|virus|migraine|allergy)\b",
]
_LEAKS = [r"<function", r"</?tool", r"\{\s*\"", r"\bfunction_call\b"]


def check_sentence(text: str, lang: str = "en") -> str | None:
    """Return a replacement sentence if `text` must not be spoken, else None."""
    low = text.lower()
    if any(re.search(p, low) for p in _LEAKS):
        return ""  # silently drop tool-call syntax the model leaked into its text
    if any(re.search(p, low) for p in _MEDICAL):
        return SAFE_LINE["hi" if lang == "hi" else "en"]
    return None
