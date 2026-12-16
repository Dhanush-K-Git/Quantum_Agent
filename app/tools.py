"""Tools the receptionist can call, plus the code-level rules around them.

Authorisation lives HERE, not in the prompt: booking, prescriptions and fit notes refuse to
run until verify_patient has succeeded, no matter what the model decides.
"""
from __future__ import annotations

from .context import CallContext
from .db import parse_dob

MAX_VERIFY_ATTEMPTS = 3
NEEDS_IDENTITY = {"book_appointment", "get_my_appointments", "cancel_appointment", "request_repeat_prescription", "request_fit_note"}

TOOLS = [
    {"type": "function", "function": {
        "name": "verify_patient",
        "description": "Check the caller's identity from full name and date of birth. Required before booking, prescriptions or fit notes.",
        "parameters": {"type": "object", "properties": {
            "full_name": {"type": "string", "description": "Caller's full name as they said it"},
            "date_of_birth": {"type": "string", "description": "Date of birth as YYYY-MM-DD. Convert spoken dates yourself."},
        }, "required": ["full_name", "date_of_birth"]}}},
    {"type": "function", "function": {
        "name": "find_appointment_slots",
        "description": "Find ONE available appointment slot to offer the caller. It remembers the slot, so booking needs no slot id.",
        "parameters": {"type": "object", "properties": {
            "appointment_type": {"type": "string", "enum": ["gp", "nurse"], "description": "Default gp"},
            "preferred_day": {"type": "string", "description": "Optional weekday name in English, e.g. Tuesday"},
            "time_of_day": {"type": "string", "enum": ["morning", "afternoon"], "description": "Optional"},
            "offer_another": {"type": "boolean", "description": "True when the caller declined the slot just offered and wants a different one"},
        }}}},
    {"type": "function", "function": {
        "name": "book_appointment",
        "description": "Book the slot you just offered (the system remembers which). Needs a verified caller and a short reason.",
        "parameters": {"type": "object", "properties": {
            "reason": {"type": "string", "description": "What the appointment is for, in the caller's own words, as a short administrative note. No medical interpretation. If they decline to say, pass 'caller prefers not to say'."},
        }, "required": ["reason"]}}},
    {"type": "function", "function": {
        "name": "get_my_appointments",
        "description": "List the caller's upcoming appointments. Needs a verified caller.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "cancel_appointment",
        "description": "Cancel one of the caller's own appointments. Needs a verified caller. To reschedule, cancel then book a new slot.",
        "parameters": {"type": "object", "properties": {"slot_id": {"type": "string"}}, "required": ["slot_id"]}}},
    {"type": "function", "function": {
        "name": "request_repeat_prescription",
        "description": "Log a repeat prescription request. Needs a verified caller.",
        "parameters": {"type": "object", "properties": {"medication_name": {"type": "string"}}, "required": ["medication_name"]}}},
    {"type": "function", "function": {
        "name": "request_fit_note",
        "description": "Log a fit note request. Needs a verified caller. Do not ask for medical details.",
        "parameters": {"type": "object", "properties": {"days": {"type": "integer", "description": "Number of days needed"}}, "required": ["days"]}}},
    {"type": "function", "function": {
        "name": "request_callback",
        "description": "Ask the team to call the caller back about something you cannot answer or do. Also use it when the caller is calling on behalf of someone else.",
        "parameters": {"type": "object", "properties": {
            "topic": {"type": "string", "description": "Short English description of what they need"},
            "urgency": {"type": "string", "enum": ["routine", "urgent"]},
            "on_behalf_of": {"type": "string", "description": "Only if the caller is calling for another person: that person's name"},
            "caller_relationship": {"type": "string", "description": "Only if calling for another person: caller's name and relationship, e.g. 'Asha Rao, daughter'"},
        }, "required": ["topic"]}}},
    {"type": "function", "function": {
        "name": "transfer_to_human",
        "description": "Pass the caller to the reception team: they ask for a person, identity checks keep failing, or you cannot help.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
    {"type": "function", "function": {
        "name": "flag_emergency",
        "description": "Call this the moment anything the caller says might be a medical emergency or a risk to life, even if unsure.",
        "parameters": {"type": "object", "properties": {"category": {"type": "string", "description": "Short English label, e.g. chest pain"}}, "required": ["category"]}}},
]


def _verify(args: dict, ctx: CallContext) -> dict:
    if ctx.patient:
        return {"ok": True, "verified": True, "first_name": ctx.patient["first_name"], "ui": "Already verified"}
    if ctx.verify_attempts >= MAX_VERIFY_ATTEMPTS:
        return {"ok": False, "verified": False, "error": "too_many_attempts",
                "instruction": "Call transfer_to_human.", "ui": "Identity check locked"}
    if ctx.verify_tried_this_turn:
        # The model must not retry on its own with the same words: new details can only come from the caller.
        return {"ok": False, "verified": False, "error": "already_tried_this_turn",
                "instruction": "You already checked once for this message and it failed. Do NOT call verify_patient again. "
                               "Reply once: ask the caller to say their full name and date of birth again, slowly, or to spell their name. Then stop and wait.",
                "ui": "Waiting for the caller to repeat their details"}
    ctx.verify_tried_this_turn = True
    ctx.verify_attempts += 1
    dob = parse_dob(args["date_of_birth"])
    patient = ctx.db.find_patient(args["full_name"], dob) if dob else None
    if patient:
        ctx.patient = patient
        ctx.log("identity_verified", f"identity verified for {patient['full_name']}")
        return {"ok": True, "verified": True, "first_name": patient["first_name"], "ui": f"Identity verified: {patient['full_name']}",
                "card": {"kind": "identity", "name": patient["full_name"]}}
    left = MAX_VERIFY_ATTEMPTS - ctx.verify_attempts
    hint = "Ask them to repeat their full name and date of birth." if left else "Call transfer_to_human."
    # Deliberately does not say which field was wrong.
    heard = f"{args.get('full_name', '?')}, {dob or args.get('date_of_birth', '?')}"
    return {"ok": False, "verified": False, "attempts_left": left, "instruction": hint,
            "ui": f"Identity check failed. Ava heard: {heard}"}


def _slots(args: dict, ctx: CallContext) -> dict:
    kind = args.get("appointment_type") or "gp"
    exclude = ctx.offered_ids if args.get("offer_another") else ()
    found = ctx.db.free_slots(kind, args.get("preferred_day"), limit=1, exclude=exclude, part_of_day=args.get("time_of_day"))
    if not found:
        return {"ok": True, "slot": None, "instruction": "Nothing matches. Offer a different day or time of day, or request_callback.", "ui": "No matching slot"}
    slot = found[0]
    ctx.offered_slot = slot
    ctx.offered_ids.add(slot["slot_id"])
    return {"ok": True, "slot": {"when": slot["when"], "type": slot["kind"]},
            "instruction": "Offer ONLY this slot, e.g. 'I have <when>. Does that suit you?'. If they say yes, call book_appointment (no slot id).",
            "ui": f"Offered {slot['kind'].upper()}: {slot['when']}"}


def _book(args: dict, ctx: CallContext) -> dict:
    reason = (args.get("reason") or "").strip()
    if not reason:
        # Enforced here, not just in the prompt: a booking with no reason is not complete.
        return {"ok": False, "error": "reason_missing", "ui": "Blocked: no reason for the appointment",
                "instruction": "Ask the caller briefly what the appointment is for. If they decline, use 'caller prefers not to say'."}
    # The model never picks the slot: the one just offered is booked. (A slot id is only used if nothing was
    # offered, which keeps direct use of the tool working.)
    target = (ctx.offered_slot or {}).get("slot_id") or args.get("slot_id")
    if not target:
        return {"ok": False, "error": "no_slot_offered", "ui": "Blocked: no slot offered yet",
                "instruction": "Call find_appointment_slots first, offer the slot, and wait for the caller to agree."}
    slot = ctx.db.book(ctx.patient["id"], target, reason)
    if not slot:
        ctx.offered_slot = None
        return {"ok": False, "error": "slot_unavailable", "instruction": "Call find_appointment_slots again and offer the new slot.", "ui": "Slot unavailable"}
    ctx.offered_slot, ctx.offered_ids = None, set()
    ctx.log("appointment_booked", f"booked {slot['kind'].upper()} appointment on {slot['when']} (reason: {reason})")
    return {"ok": True, "booked": slot, "ui": f"Booked {slot['kind'].upper()}: {slot['when']}",
            "card": {"kind": "appointment", "title": f"{slot['kind'].upper()} appointment", "detail": f"{slot['when']}. Reason: {reason}", "status": "Booked"}}


def _my_appointments(args: dict, ctx: CallContext) -> dict:
    appts = ctx.db.appointments_for(ctx.patient["id"])
    return {"ok": True, "appointments": appts, "ui": f"Found {len(appts)} upcoming appointment{'s' if len(appts) != 1 else ''}"}


def _cancel(args: dict, ctx: CallContext) -> dict:
    slot = ctx.db.cancel(ctx.patient["id"], args["slot_id"])
    if not slot:
        return {"ok": False, "error": "not_found", "instruction": "Check the caller's appointments with get_my_appointments.", "ui": "Appointment not found"}
    ctx.log("appointment_cancelled", f"cancelled {slot['kind'].upper()} appointment on {slot['when']}")
    return {"ok": True, "cancelled": slot, "ui": f"Cancelled {slot['kind'].upper()}: {slot['when']}",
            "card": {"kind": "appointment_cancelled", "title": f"{slot['kind'].upper()} appointment cancelled", "detail": slot["when"], "status": "Cancelled"}}


def _prescription(args: dict, ctx: CallContext) -> dict:
    med = args["medication_name"].strip()
    on_list = any(med.lower() in m.lower() or m.lower() in med.lower() for m in ctx.patient["repeat_meds"])
    ctx.db.add_prescription(ctx.patient["id"], med, on_list)
    ctx.log("prescription_requested", f"repeat prescription requested: {med}" + ("" if on_list else " (not on repeat list, needs review)"))
    msg = "Request logged. Usually ready within 48 working hours." if on_list else \
          "That medicine is not on their repeat list, so a clinician will review it. Do not promise it."
    return {"ok": True, "on_repeat_list": on_list, "message": msg, "ui": f"Prescription request: {med}",
            "card": {"kind": "prescription", "title": "Repeat prescription", "detail": med,
                     "status": "Requested, awaiting practice action" if on_list else "Needs clinician review"}}


def _fit_note(args: dict, ctx: CallContext) -> dict:
    days = max(1, int(args["days"]))
    ctx.db.add_fit_note(ctx.patient["id"], days)
    ctx.log("fit_note_requested", f"fit note requested for {days} days")
    return {"ok": True, "message": "Request logged. Usually ready within 3 working days.", "ui": f"Fit note request: {days} days",
            "card": {"kind": "fit_note", "title": "Fit note request", "detail": f"{days} days", "status": "Requested, awaiting practice action"}}


def _callback(args: dict, ctx: CallContext) -> dict:
    urgency = args.get("urgency", "routine")
    topic = args["topic"]
    if args.get("on_behalf_of"):
        # Caller and patient are different people, and the practice decides what is allowed. Record both.
        topic += f" (caller is phoning on behalf of {args['on_behalf_of']}; caller: {args.get('caller_relationship') or 'not given'}; practice must check permission)"
    ctx.db.add_callback(ctx.patient["id"] if ctx.patient else None, topic, urgency)
    ctx.log("callback_requested", f"callback requested ({urgency}): {topic}")
    return {"ok": True, "message": "The team will call back.", "ui": f"Callback requested: {args['topic']}",
            "card": {"kind": "callback", "title": "Callback requested", "detail": topic,
                     "status": "Urgent" if urgency == "urgent" else "Routine"}}


def _transfer(args: dict, ctx: CallContext) -> dict:
    if ctx.transfer_reason:  # one handover per call, however many times the model asks
        return {"ok": True, "instruction": "Already requested. Do not mention it again unless asked.", "ui": "Handover already requested"}
    ctx.transfer_reason = args["reason"]
    ctx.log("transfer_requested", f"transfer to reception team: {args['reason']}")
    return {"ok": True, "instruction": "Tell the caller you are passing them to the reception team, who will contact them. This demo cannot connect a live call.",
            "ui": "Transfer to reception requested",
            "card": {"kind": "transfer", "title": "Handover to reception", "detail": args["reason"], "status": "Awaiting reception callback"}}


def _emergency(args: dict, ctx: CallContext) -> dict:
    ctx.emergency = args["category"]
    ctx.log("emergency_flagged", f"possible emergency flagged: {args['category']}")
    return {"ok": True, "ui": f"Emergency flagged: {args['category']}",
            "card": {"kind": "emergency", "title": "Possible emergency", "detail": args["category"], "status": "999 advised"}}


HANDLERS = {
    "verify_patient": _verify, "find_appointment_slots": _slots, "book_appointment": _book,
    "request_repeat_prescription": _prescription, "request_fit_note": _fit_note,
    "get_my_appointments": _my_appointments, "cancel_appointment": _cancel,
    "request_callback": _callback, "transfer_to_human": _transfer, "flag_emergency": _emergency,
}


def run_tool(name: str, args: dict, ctx: CallContext) -> dict:
    handler = HANDLERS.get(name)
    if handler is None:
        return {"ok": False, "error": f"unknown tool {name}", "ui": "Unknown tool"}
    if name in NEEDS_IDENTITY and not ctx.patient:
        return {"ok": False, "error": "not_verified", "ui": "Blocked: caller not verified",
                "instruction": "Ask for the caller's full name and date of birth, then call verify_patient."}
    try:
        return handler(args, ctx)
    except (KeyError, TypeError, ValueError) as exc:
        return {"ok": False, "error": f"bad arguments: {exc}", "ui": "Tool call failed"}
