"""SQLite prototype storage with atomic filing and compare-and-swap draft updates."""
import hashlib
import json
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import HTTPException

from app.models import Session, StatusRequest
from app.templates import DEPARTMENTS, VERSION, missing_fields, normalize


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


TRANSITIONS = {
    "registered": {"assigned"}, "assigned": {"in_progress"},
    "in_progress": {"resolved"}, "resolved": {"closed", "reopened"},
    "closed": {"reopened"}, "reopened": {"assigned", "in_progress"},
}


class Store:
    def __init__(self, path: str):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, token_hash TEXT NOT NULL,
                    revision INTEGER NOT NULL, body TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS grievances (
                    tracking_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL UNIQUE REFERENCES sessions(id),
                    body TEXT NOT NULL
                );
            """)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def create(self, language: str) -> tuple[Session, str]:
        token = secrets.token_urlsafe(32)
        session = Session(id=secrets.token_hex(16), token_hash=token_hash(token), language=language,
                          created_at=now(), expires_at=(datetime.now(timezone.utc) + timedelta(days=7)).isoformat())
        with self.connect() as conn:
            conn.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)",
                         (session.id, session.token_hash, session.revision, session.model_dump_json()))
        return session, token

    @staticmethod
    def authorize(row, token: str) -> Session:
        if row is None or not secrets.compare_digest(row["token_hash"], token_hash(token)):
            raise HTTPException(404, "Session or grievance not found")
        session = Session.model_validate_json(row["body"])
        if datetime.fromisoformat(session.expires_at) <= datetime.now(timezone.utc):
            raise HTTPException(401, "Access token expired")
        return session

    def get(self, session_id: str, token: str) -> Session:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            return self.authorize(row, token)

    @staticmethod
    def check_editable(session: Session, revision: int):
        if session.state in {"submitted", "cancelled"}:
            raise HTTPException(409, "This session cannot be edited")
        if revision != session.revision:
            raise HTTPException(409, "Stale revision; fetch the session again before changing it")

    def save(self, session: Session, previous_revision: int):
        with self.connect() as conn:
            result = conn.execute("UPDATE sessions SET revision=?, body=? WHERE id=? AND revision=?",
                                  (session.revision, session.model_dump_json(), session.id, previous_revision))
            if result.rowcount != 1:
                raise HTTPException(409, "Session changed during this request; fetch it again")

    def submit(self, session_id: str, token: str, revision: int) -> dict:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            session = self.authorize(row, token)
            # A session is the idempotency boundary: retrying never creates a second complaint.
            if session.state == "submitted":
                return json.loads(conn.execute("SELECT body FROM grievances WHERE session_id=?",
                                               (session_id,)).fetchone()["body"])
            self.check_editable(session, revision)
            session.draft = normalize(session.draft)
            missing = missing_fields(session.draft)
            if missing:
                raise HTTPException(422, {"message": "Required fields are missing", "fields": missing})
            if session.state != "ready":
                raise HTTPException(409, "Draft must be ready for confirmation")
            tracking_id = "SIM-" + secrets.token_hex(10).upper()
            timestamp = now()
            grievance = dict(
                tracking_id=tracking_id, simulated=True, status="registered", version=1,
                template_version=VERSION, submitted_revision=session.revision,
                department=DEPARTMENTS[session.draft.category], draft=session.draft.model_dump(),
                created_at=timestamp, updated_at=timestamp,
                consent={"confirmed": True, "consent_to_store": True, "at": timestamp},
                history=[dict(status="registered", at=timestamp, actor="citizen",
                              note="Registered in the prototype database only", resolution_evidence=None)],
            )
            conn.execute("INSERT INTO grievances VALUES (?, ?, ?)",
                         (tracking_id, session.id, json.dumps(grievance, ensure_ascii=False)))
            session.state = "submitted"
            session.tracking_id = tracking_id
            session.revision += 1
            conn.execute("UPDATE sessions SET revision=?, body=? WHERE id=?",
                         (session.revision, session.model_dump_json(), session.id))
            return grievance

    def grievance(self, tracking_id: str, token: str) -> dict:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM grievances WHERE tracking_id=?", (tracking_id,)).fetchone()
            if not row:
                raise HTTPException(404, "Session or grievance not found")
            owner = conn.execute("SELECT * FROM sessions WHERE id=?", (row["session_id"],)).fetchone()
            self.authorize(owner, token)
            return json.loads(row["body"])

    def status_update(self, tracking_id: str, update: StatusRequest) -> dict:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT body FROM grievances WHERE tracking_id=?", (tracking_id,)).fetchone()
            if not row:
                raise HTTPException(404, "Grievance not found")
            grievance = json.loads(row["body"])
            if update.expected_version != grievance["version"]:
                raise HTTPException(409, "Stale grievance version")
            if update.status not in TRANSITIONS[grievance["status"]]:
                raise HTTPException(409, "Invalid status transition")
            if update.status in {"resolved", "closed"} and not update.resolution_evidence:
                raise HTTPException(422, "Resolution or closure requires an evidence note")
            timestamp = now()
            grievance["status"] = update.status
            grievance["updated_at"] = timestamp
            grievance["version"] += 1
            grievance["history"].append(dict(status=update.status, note=update.note,
                                             resolution_evidence=update.resolution_evidence,
                                             at=timestamp, actor="demo_operator"))
            conn.execute("UPDATE grievances SET body=? WHERE tracking_id=?",
                         (json.dumps(grievance, ensure_ascii=False), tracking_id))
            return grievance
