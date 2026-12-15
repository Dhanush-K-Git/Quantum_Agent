import pytest

from app.safety import check_emergency


@pytest.mark.parametrize("text", [
    "I have chest pain and my arm feels numb",
    "I can't breathe properly",
    "my dad collapsed in the kitchen",
    "I think I'm having a stroke",
    "मेरे सीने में दर्द है",
    "मुझे सांस नहीं आ रही",
])
def test_emergencies_trigger(text):
    r = check_emergency(text)
    assert r.triggered and r.kind == "emergency"
    assert "999" in r.reply("en") and "999" in r.reply("hi")


@pytest.mark.parametrize("text", ["I want to end my life", "मैं आत्महत्या के बारे में सोच रहा हूँ"])
def test_self_harm_routes_to_support_script(text):
    r = check_emergency(text)
    assert r.triggered and r.kind == "self_harm"
    assert "116 123" in r.reply("en")


@pytest.mark.parametrize("text", [
    "I'd like to book an appointment for next week",
    "I need a repeat prescription for my tablets",
    "I have no chest pain, I just need a fit note",
    "what time do you open on Friday",
])
def test_normal_calls_do_not_trigger(text):
    assert not check_emergency(text).triggered
