"""Mock surgery system: an in-memory SQLite database created fresh for every call.

Per-call isolation is deliberate for a public demo: strangers cannot see each other's
bookings, and slots never run out. All patients and slots here are fictional.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher

BUILTIN_PATIENTS = [
    ("Priya Sharma", "1988-03-14", ["Ramipril", "Salbutamol inhaler"]),
    ("Tom Okafor", "1975-11-02", ["Atorvastatin"]),
    ("Mehul Desai", "1992-07-21", []),
]
_GP_TIMES = ["09:10", "10:30", "14:20", "16:00"]
_NURSE_TIMES = ["09:40", "11:15", "15:00"]

_DOB_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d %B %Y", "%d %b %Y", "%B %d %Y", "%B %d, %Y")


def parse_dob(raw: str) -> str | None:
    raw = (raw or "").strip()
    for fmt in _DOB_FORMATS:
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def spoken_slot(start: datetime) -> str:
    return f"{start.strftime('%A')} {start.day} {start.strftime('%B')} at {start.strftime('%H:%M')}"


class SurgeryDB:
    def __init__(self, today: date | None = None, extra_patients: list[tuple[str, str]] | None = None):
        self.today = today or date.today()
        self.extra_patients = extra_patients or []
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_schema()
        self._seed()

    def _create_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE patients (id INTEGER PRIMARY KEY, full_name TEXT, dob TEXT, repeat_meds TEXT);
            CREATE TABLE slots (id TEXT PRIMARY KEY, kind TEXT, start TEXT, booked_by INTEGER, reason TEXT);
            CREATE TABLE prescription_requests (id INTEGER PRIMARY KEY, patient_id INTEGER, medication TEXT, on_repeat_list INTEGER);
            CREATE TABLE fit_note_requests (id INTEGER PRIMARY KEY, patient_id INTEGER, days INTEGER);
            CREATE TABLE callbacks (id INTEGER PRIMARY KEY, patient_id INTEGER, topic TEXT, urgency TEXT);
            """
        )

    def _seed(self) -> None:
        for name, dob, meds in [*BUILTIN_PATIENTS, *[(n, d, []) for n, d in self.extra_patients]]:
            self.conn.execute(
                "INSERT INTO patients (full_name, dob, repeat_meds) VALUES (?,?,?)", (name, dob, json.dumps(meds))
            )
        day, added, n = self.today, 0, 0
        while added < 5:
            day += timedelta(days=1)
            if day.weekday() >= 5:
                continue
            added += 1
            for kind, times in (("gp", _GP_TIMES), ("nurse", _NURSE_TIMES)):
                for t in times:
                    n += 1
                    start = datetime.fromisoformat(f"{day.isoformat()}T{t}")
                    self.conn.execute(
                        "INSERT INTO slots (id, kind, start) VALUES (?,?,?)", (f"{kind.upper()}-{n}", kind, start.isoformat())
                    )
        # A couple of existing appointments so "when is my appointment?" and "cancel it" have something to find.
        for patient_name, kind, offset, why in (("Priya Sharma", "nurse", 1, "blood pressure check"), ("Tom Okafor", "gp", 4, "medication review")):
            pid = self.conn.execute("SELECT id FROM patients WHERE full_name = ?", (patient_name,)).fetchone()["id"]
            slot = self.conn.execute("SELECT id FROM slots WHERE kind = ? ORDER BY start LIMIT 1 OFFSET ?", (kind, offset)).fetchone()
            self.conn.execute("UPDATE slots SET booked_by = ?, reason = ? WHERE id = ?", (pid, why, slot["id"]))
        self.conn.commit()

    # ---------------------------------------------------------------- patients
    def find_patient(self, full_name: str, dob_iso: str) -> dict | None:
        """Exact date of birth plus a fuzzy name match, because speech-to-text mangles names."""
        wanted = " ".join(full_name.lower().split())
        for row in self.conn.execute("SELECT * FROM patients WHERE dob = ?", (dob_iso,)):
            if SequenceMatcher(None, wanted, row["full_name"].lower()).ratio() >= 0.82:
                return {
                    "id": row["id"], "full_name": row["full_name"],
                    "first_name": row["full_name"].split()[0], "repeat_meds": json.loads(row["repeat_meds"]),
                }
        return None

    def appointments_for(self, patient_id: int) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM slots WHERE booked_by = ? ORDER BY start", (patient_id,)).fetchall()
        return [{"slot_id": r["id"], "kind": r["kind"], "when": spoken_slot(datetime.fromisoformat(r["start"])), "reason": r["reason"] or ""} for r in rows]

    def cancel(self, patient_id: int, slot_id: str) -> dict | None:
        """Only the patient who holds a slot can cancel it."""
        row = self.conn.execute("SELECT * FROM slots WHERE id = ? AND booked_by = ?", (slot_id, patient_id)).fetchone()
        if not row:
            return None
        self.conn.execute("UPDATE slots SET booked_by = NULL, reason = NULL WHERE id = ?", (slot_id,))
        self.conn.commit()
        return {"slot_id": slot_id, "kind": row["kind"], "when": spoken_slot(datetime.fromisoformat(row["start"]))}

    # ------------------------------------------------------------------- slots
    def free_slots(self, kind: str, day_name: str | None = None, limit: int = 3, exclude=(), part_of_day: str | None = None) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM slots WHERE kind = ? AND booked_by IS NULL ORDER BY start", (kind,)
        ).fetchall()
        out = []
        for r in rows:
            start = datetime.fromisoformat(r["start"])
            if day_name and start.strftime("%A").lower() != day_name.strip().lower():
                continue
            if r["id"] in exclude:
                continue
            if part_of_day == "morning" and start.hour >= 12:
                continue
            if part_of_day == "afternoon" and start.hour < 12:
                continue
            out.append({"slot_id": r["id"], "kind": kind, "when": spoken_slot(start)})
            if len(out) == limit:
                break
        return out

    def book(self, patient_id: int, slot_id: str, reason: str = "") -> dict | None:
        row = self.conn.execute("SELECT * FROM slots WHERE id = ? AND booked_by IS NULL", (slot_id,)).fetchone()
        if not row:
            return None
        self.conn.execute("UPDATE slots SET booked_by = ?, reason = ? WHERE id = ?", (patient_id, reason, slot_id))
        self.conn.commit()
        return {"slot_id": slot_id, "kind": row["kind"], "when": spoken_slot(datetime.fromisoformat(row["start"])), "reason": reason}

    # ---------------------------------------------------------------- requests
    def add_prescription(self, patient_id: int, medication: str, on_repeat: bool) -> None:
        self.conn.execute(
            "INSERT INTO prescription_requests (patient_id, medication, on_repeat_list) VALUES (?,?,?)",
            (patient_id, medication, int(on_repeat)),
        )
        self.conn.commit()

    def add_fit_note(self, patient_id: int, days: int) -> None:
        self.conn.execute("INSERT INTO fit_note_requests (patient_id, days) VALUES (?,?)", (patient_id, days))
        self.conn.commit()

    def add_callback(self, patient_id: int | None, topic: str, urgency: str) -> None:
        self.conn.execute(
            "INSERT INTO callbacks (patient_id, topic, urgency) VALUES (?,?,?)", (patient_id, topic, urgency)
        )
        self.conn.commit()


def parse_demo_patients(items) -> list[tuple[str, str]]:
    """Turn ["Full Name:1999-05-20", ...] from DEMO_PATIENTS into (name, iso_dob) pairs, skipping bad entries."""
    out = []
    for item in items:
        name, _, dob = item.rpartition(":")
        iso = parse_dob(dob)
        if name.strip() and iso:
            out.append((name.strip(), iso))
    return out


def all_patient_names(extra: list[tuple[str, str]] | None = None) -> list[str]:
    return [n for n, _, _ in BUILTIN_PATIENTS] + [n for n, _ in (extra or [])]
