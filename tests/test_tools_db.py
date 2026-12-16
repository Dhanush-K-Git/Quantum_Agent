from datetime import date

from app.context import CallContext
from app.db import SurgeryDB, parse_dob
from app.tools import run_tool


def ctx():
    return CallContext(db=SurgeryDB(today=date(2026, 12, 11)))  # a Friday


def verify(c, name="Priya Sharma", dob="1988-03-14"):
    return run_tool("verify_patient", {"full_name": name, "date_of_birth": dob}, c)


def test_parse_dob_handles_spoken_formats():
    assert parse_dob("14 March 1988") == "1988-03-14"
    assert parse_dob("14/03/1988") == "1988-03-14"
    assert parse_dob("not a date") is None


def test_verify_tolerates_transcription_errors_in_name_but_not_dob():
    assert verify(ctx(), "Priyaa Sharma")["verified"] is True
    assert verify(ctx(), "Priya Sharma", "1988-03-15")["verified"] is False


def test_booking_blocked_until_verified():
    c = ctx()
    r = run_tool("book_appointment", {"slot_id": "GP-1", "reason": "check-up"}, c)
    assert r["ok"] is False and r["error"] == "not_verified"
    assert run_tool("request_repeat_prescription", {"medication_name": "Ramipril"}, c)["error"] == "not_verified"
    assert run_tool("request_fit_note", {"days": 3}, c)["error"] == "not_verified"


def test_three_failed_verifications_lock_and_point_to_human():
    c = ctx()
    for _ in range(3):
        c.begin_turn()  # each real attempt follows a new caller utterance
        assert verify(c, "Nobody Here", "2000-01-01")["verified"] is False
    c.begin_turn()
    r = verify(c)  # even the correct details are refused now
    assert r["error"] == "too_many_attempts" and "transfer_to_human" in r["instruction"]


def test_slots_skip_weekends_and_cannot_be_double_booked():
    c = ctx()
    slots = c.db.free_slots("gp", limit=50)
    assert slots[0]["when"].startswith("Monday 14 December")
    assert all(not s["when"].startswith(("Saturday", "Sunday")) for s in slots)
    verify(c)
    first = slots[0]["slot_id"]
    assert run_tool("book_appointment", {"slot_id": first, "reason": "check-up"}, c)["ok"] is True
    assert run_tool("book_appointment", {"slot_id": first, "reason": "check-up"}, c)["error"] == "slot_unavailable"
    assert first not in [s["slot_id"] for s in c.db.free_slots("gp", limit=50)]


def test_prescription_not_on_repeat_list_is_not_promised():
    c = ctx()
    verify(c)
    assert run_tool("request_repeat_prescription", {"medication_name": "Ramipril"}, c)["on_repeat_list"] is True
    r = run_tool("request_repeat_prescription", {"medication_name": "Diazepam"}, c)
    assert r["on_repeat_list"] is False and "review" in r["message"]


def test_bad_arguments_and_unknown_tools_do_not_raise():
    c = ctx()
    assert run_tool("verify_patient", {}, c)["ok"] is False
    assert run_tool("drop_database", {}, c)["ok"] is False


def test_tool_results_carry_cards_for_the_staff_console():
    c = ctx()
    assert verify(c)["card"] == {"kind": "identity", "name": "Priya Sharma"}
    slot = c.db.free_slots("gp")[0]["slot_id"]
    card = run_tool("book_appointment", {"slot_id": slot, "reason": "check-up"}, c)["card"]
    assert card["kind"] == "appointment" and card["status"] == "Booked" and "Reason: check-up" in card["detail"]
    assert run_tool("request_repeat_prescription", {"medication_name": "Diazepam"}, c)["card"]["status"] == "Needs clinician review"


def test_existing_appointments_can_be_listed_and_cancelled_only_by_their_owner():
    c = ctx()
    verify(c)
    appts = run_tool("get_my_appointments", {}, c)["appointments"]
    assert len(appts) == 1 and appts[0]["kind"] == "nurse"
    result = run_tool("cancel_appointment", {"slot_id": appts[0]["slot_id"]}, c)
    assert result["ok"] and result["card"]["status"] == "Cancelled"
    assert run_tool("get_my_appointments", {}, c)["appointments"] == []
    # the freed slot is bookable again
    assert appts[0]["slot_id"] in [s["slot_id"] for s in c.db.free_slots("nurse", limit=50)]

    tom = ctx()
    verify(tom, "Tom Okafor", "1975-11-02")
    tom_slot = run_tool("get_my_appointments", {}, tom)["appointments"][0]["slot_id"]
    other = ctx()
    verify(other)
    assert run_tool("cancel_appointment", {"slot_id": tom_slot}, other)["error"] == "not_found"


def test_appointment_tools_need_verification():
    c = ctx()
    assert run_tool("get_my_appointments", {}, c)["error"] == "not_verified"
    assert run_tool("cancel_appointment", {"slot_id": "GP-1"}, c)["error"] == "not_verified"


def test_only_one_handover_per_call():
    c = ctx()
    first = run_tool("transfer_to_human", {"reason": "verification failed"}, c)
    again = run_tool("transfer_to_human", {"reason": "verification failed again"}, c)
    assert first["card"]["status"] == "Awaiting reception callback"
    assert "card" not in again and len([a for a in c.actions if a["type"] == "transfer_requested"]) == 1


def test_demo_patients_from_env_can_verify():
    from app.db import parse_demo_patients
    extra = parse_demo_patients(["Dhanush Kumar:1999-05-20", "bad entry", "Nobody:not-a-date"])
    assert extra == [("Dhanush Kumar", "1999-05-20")]
    c = CallContext(db=SurgeryDB(today=date(2026, 12, 11), extra_patients=extra))
    assert verify(c, "Danush Kumar", "1999-05-20")["verified"] is True  # a speech-to-text spelling still matches


def test_booking_requires_a_reason_but_accepts_a_decline():
    c = ctx()
    verify(c)
    slot = c.db.free_slots("gp")[0]["slot_id"]
    blocked = run_tool("book_appointment", {"slot_id": slot, "reason": "  "}, c)
    assert blocked["error"] == "reason_missing" and slot in [s["slot_id"] for s in c.db.free_slots("gp", limit=50)]
    ok = run_tool("book_appointment", {"slot_id": slot, "reason": "caller prefers not to say"}, c)
    assert ok["ok"] is True
    assert "reason: caller prefers not to say" in c.actions[-1]["detail"]


def test_reason_is_stored_listed_and_cleared_on_cancel():
    c = ctx()
    verify(c)
    slot = c.db.free_slots("gp")[0]["slot_id"]
    run_tool("book_appointment", {"slot_id": slot, "reason": "ongoing back problem"}, c)
    assert any(a["reason"] == "ongoing back problem" for a in run_tool("get_my_appointments", {}, c)["appointments"])
    run_tool("cancel_appointment", {"slot_id": slot}, c)
    assert c.db.conn.execute("SELECT reason FROM slots WHERE id = ?", (slot,)).fetchone()["reason"] is None


def test_calling_on_behalf_records_both_people_and_flags_permission_check():
    c = ctx()
    r = run_tool("request_callback", {"topic": "change mother's appointment", "on_behalf_of": "Meera Rao",
                                      "caller_relationship": "Asha Rao, daughter"}, c)
    assert "on behalf of Meera Rao" in r["card"]["detail"] and "must check permission" in r["card"]["detail"]
    assert c.patient is None  # nothing was verified or changed


# ---- one offered slot, never chosen by the model (regression for "slot no longer available" loop) ----
def test_only_one_slot_is_offered_and_remembered():
    c = ctx()
    r = run_tool("find_appointment_slots", {"appointment_type": "gp"}, c)
    assert r["slot"]["when"].startswith("Monday 14 December") and "slots" not in r
    assert c.offered_slot["when"] == r["slot"]["when"]


def test_yes_books_exactly_the_offered_slot_even_if_the_model_passes_a_wrong_id():
    c = ctx()
    verify(c)
    offered = run_tool("find_appointment_slots", {"appointment_type": "gp"}, c)["slot"]["when"]
    booked = run_tool("book_appointment", {"slot_id": "GP-999-made-up", "reason": "check-up"}, c)
    assert booked["ok"] is True and booked["booked"]["when"] == offered
    assert c.offered_slot is None
    again = run_tool("book_appointment", {"reason": "check-up"}, c)  # nothing is on offer any more
    assert again["error"] == "no_slot_offered"


def test_declined_slot_is_replaced_by_a_different_one():
    c = ctx()
    first = run_tool("find_appointment_slots", {"appointment_type": "gp"}, c)["slot"]["when"]
    second = run_tool("find_appointment_slots", {"appointment_type": "gp", "offer_another": True}, c)["slot"]["when"]
    third = run_tool("find_appointment_slots", {"appointment_type": "gp", "offer_another": True}, c)["slot"]["when"]
    assert len({first, second, third}) == 3


def test_day_and_time_of_day_preferences_filter_the_single_offer():
    c = ctx()
    afternoon = run_tool("find_appointment_slots", {"appointment_type": "gp", "time_of_day": "afternoon"}, c)["slot"]["when"]
    assert int(afternoon.split(" at ")[1].split(":")[0]) >= 12
    morning = run_tool("find_appointment_slots", {"appointment_type": "gp", "time_of_day": "morning"}, c)["slot"]["when"]
    assert int(morning.split(" at ")[1].split(":")[0]) < 12
    wed = run_tool("find_appointment_slots", {"preferred_day": "Wednesday"}, c)["slot"]["when"]
    assert wed.startswith("Wednesday")
    none = run_tool("find_appointment_slots", {"preferred_day": "Saturday"}, c)
    assert none["slot"] is None and c.offered_slot["when"] == wed  # a miss does not wipe the current offer
