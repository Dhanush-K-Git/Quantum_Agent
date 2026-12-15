import pytest

from app.guardrails import check_sentence


@pytest.mark.parametrize("text", [
    "You should take two tablets every four hours.",
    "Take 500 mg with food.",
    "It sounds like a chest infection.",
    "That's probably nothing serious.",
])
def test_medical_advice_is_replaced(text):
    assert "medical advice" in check_sentence(text)


@pytest.mark.parametrize("text", [
    "I can book you in with the GP on Tuesday at half past ten.",
    "Your repeat prescription takes up to 48 working hours.",
    "Could I take your full name?",
])
def test_normal_receptionist_lines_pass(text):
    assert check_sentence(text) is None


def test_leaked_tool_syntax_is_dropped_silently():
    assert check_sentence('<function=verify_patient>{"a": 1}') == ""
