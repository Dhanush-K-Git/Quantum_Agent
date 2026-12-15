from app.textutil import SentenceChunker, clean_for_speech, detect_lang, hard_wrap, is_hallucination


def chunk(deltas):
    c = SentenceChunker()
    out = []
    for d in deltas:
        out += c.feed(d)
    return out + c.flush()


def test_splits_on_sentence_end_across_deltas():
    out = chunk(["Sure, I can help with", " that. Could I take your", " full name?"])
    assert out == ["Sure, I can help with that.", "Could I take your full name?"]


def test_does_not_split_decimals_or_abbreviations():
    out = chunk(["Dr. Patel is free at 3.5 hours from now. Is that ok?"])
    assert out[0].startswith("Dr. Patel is free at 3.5 hours")


def test_hindi_danda_splits_immediately():
    c = SentenceChunker()
    assert c.feed("नमस्ते। मैं आपकी मदद") == ["नमस्ते।"]


def test_short_followups_are_merged():
    out = chunk(["Of course, I can look into that for you right now. ", "Okay. ", "Give me a moment please."])
    assert out == ["Of course, I can look into that for you right now.", "Okay. Give me a moment please."]


def test_every_piece_respects_max_len():
    long = "word " * 120
    assert all(len(p) <= 190 for p in chunk([long]))
    assert all(len(p) <= 50 for p in hard_wrap(long, 50))


def test_language_detection():
    assert detect_lang("नमस्ते, मुझे अपॉइंटमेंट चाहिए") == "hi"
    assert detect_lang("I need an appointment") == "en"
    assert detect_lang("12345", default="hi") == "hi"


def test_clean_for_speech_strips_markdown_and_emoji():
    assert clean_for_speech("**Hello** 😊 there #1") == "Hello there 1"


def test_hallucination_filter():
    assert is_hallucination("Thank you.")
    assert is_hallucination(" . ")
    assert not is_hallucination("I need a repeat prescription")
