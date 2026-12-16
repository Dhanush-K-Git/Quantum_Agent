"""Small text helpers: sentence chunking for streaming TTS, language detection, cleanup."""
from __future__ import annotations

import re

_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_LETTER = re.compile(r"[A-Za-z\u0900-\u097F]")
_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\uFE0F\u200d]"
)
_MARKDOWN = re.compile(r"[*_#`>~|]+")
_ABBREVIATIONS = ("dr", "mr", "mrs", "ms", "st", "no", "vs", "a.m", "p.m", "e.g", "i.e")

# Whisper tends to "hallucinate" these phrases on near-silent audio.
_HALLUCINATIONS = {
    "thank you", "thanks", "thanks for watching", "thank you for watching",
    "bye", "goodbye", "you", "okay", "ok", "uh", "um", "hmm", "mm",
    "subtitles by the amara.org community",
}


def detect_lang(text: str, default: str = "en") -> str:
    """Return 'hi' if the text is mostly Devanagari, 'en' if Latin, else `default`."""
    letters = _LETTER.findall(text)
    if not letters:
        return default
    dev = len(_DEVANAGARI.findall(text))
    return "hi" if dev / len(letters) > 0.3 else "en"


def clean_for_speech(text: str) -> str:
    """Strip markdown and emoji so the TTS never reads symbols aloud."""
    text = _EMOJI.sub("", text).replace("\u2026", ".")
    text = re.sub(r"\.(\s*\.){1,}", ".", text)  # "please......." becomes "please."
    text = _MARKDOWN.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def is_hallucination(text: str) -> bool:
    norm = re.sub(r"[^\w\s\u0900-\u097F]", "", text.lower()).strip()
    return len(norm) < 2 or norm in _HALLUCINATIONS


def hard_wrap(text: str, limit: int) -> list[str]:
    """Split text into pieces of at most `limit` chars, preferring commas then spaces."""
    text = text.strip()
    out: list[str] = []
    while len(text) > limit:
        cut = max(text.rfind(", ", 0, limit), text.rfind("। ", 0, limit))
        if cut <= 0:
            cut = text.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit - 1
        out.append(text[: cut + 1].strip())
        text = text[cut + 1 :].strip()
    if text:
        out.append(text)
    return out


class SentenceChunker:
    """Turns a stream of LLM text deltas into speakable sentences.

    - '. ' only counts as a boundary when followed by whitespace, so '3.5' and
      'Dr. Patel' are not split. '!', '?' and the Hindi danda '।' split at once.
    - After the first sentence, very short ones are merged into the next so the
      audio does not sound choppy.
    - Every emitted piece is at most `max_len` chars (Orpheus has a per-request limit).
    """

    def __init__(self, max_len: int = 190, min_len: int = 30):
        self.max_len = max_len
        self.min_len = min_len
        self.buf = ""
        self.carry = ""
        self.emitted = 0

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        return self._drain(final=False)

    def flush(self) -> list[str]:
        out = self._drain(final=True)
        tail = (self.carry + " " + self.buf.strip()).strip()
        self.buf = self.carry = ""
        if tail:
            out.extend(self._emit(tail))
        return out

    def _emit(self, sentence: str) -> list[str]:
        pieces = hard_wrap(sentence, self.max_len)
        self.emitted += len(pieces)
        return pieces

    def _boundary(self) -> int:
        buf = self.buf
        for i, ch in enumerate(buf):
            if ch in "!?।\n":
                return i + 1
            if ch == "." and i + 1 < len(buf) and buf[i + 1].isspace():
                word = re.split(r"\s", buf[:i])[-1].lower()
                if word in _ABBREVIATIONS:
                    continue
                return i + 1
        return -1

    def _drain(self, final: bool) -> list[str]:
        out: list[str] = []
        while True:
            end = self._boundary()
            if end == -1:
                if len(self.buf) > self.max_len:
                    pieces = hard_wrap(self.buf, self.max_len)
                    out.extend(self._emit(pieces[0]))
                    self.buf = " ".join(pieces[1:])
                    continue
                break
            sentence, self.buf = self.buf[:end].strip(), self.buf[end:]
            if not sentence:
                continue
            if self.carry:
                sentence, self.carry = f"{self.carry} {sentence}", ""
            if self.emitted > 0 and len(sentence) < self.min_len and not final:
                self.carry = sentence
                continue
            out.extend(self._emit(sentence))
        return out
