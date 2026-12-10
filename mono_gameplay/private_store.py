"""Private durable records, immutable artifacts, and unresolved-action barriers."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import time

from .decision_protocol_v1 import DecisionError, canonical, loads, require


def private_directory(path):
    path = Path(path).absolute()
    if path.exists() or path.is_symlink():
        info = path.lstat()
        require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid(),
                "private_store_privacy", "Strategy records require owned directories, not links.")
        return path
    require(not path.parent.is_symlink(), "private_store_privacy", "The record parent cannot be a symbolic link.")
    if not path.parent.exists():
        private_directory(path.parent)
    path.mkdir(mode=0o700)
    return path


def write(path, value):
    path = Path(path).absolute()
    private_directory(path.parent)
    data = canonical(value) + b"\n"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def read(path, limit=4 * 1024 * 1024):
    path = Path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid(),
                "private_store_privacy", "Strategy artifacts must be owned regular files.")
        return loads(stream.read(limit + 1), limit)


class Store:
    def __init__(self, directory):
        self.directory = private_directory(directory)
        self.path = self.directory / "strategy.sqlite"
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
        info = self.path.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid(),
                "private_store_privacy", "Strategy database must be an owned regular file.")
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS requests (
                    request_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, match_id TEXT NOT NULL,
                    decision_seq INTEGER NOT NULL, digest TEXT NOT NULL, state TEXT NOT NULL,
                    decision_id TEXT, UNIQUE(session_id,match_id,decision_seq));
                CREATE UNIQUE INDEX IF NOT EXISTS decision_identity
                    ON requests(session_id,match_id,decision_id) WHERE decision_id IS NOT NULL;
                CREATE TABLE IF NOT EXISTS steps (
                    session_id TEXT NOT NULL, match_id TEXT NOT NULL, decision_id TEXT NOT NULL,
                    step_id TEXT NOT NULL, state TEXT NOT NULL, result_path TEXT,
                    PRIMARY KEY(session_id,match_id,decision_id,step_id));
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, match_id TEXT NOT NULL,
                    digest TEXT NOT NULL, route TEXT NOT NULL, state TEXT NOT NULL);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA busy_timeout=5000")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def artifact(self, name, value):
        require(type(name) is str and "/" not in name and "\\" not in name and name not in ("", ".", ".."),
                "strategy_artifact_name", "Artifact names must not contain paths.")
        path = self.directory / name
        write(path, value)
        from mono_probe.error_log import record_result
        record_result(path, value)
        return path

    def require_resolved(self):
        with self.connect() as db:
            self.require_resolved_steps(db)
            row = db.execute("SELECT event_id FROM events WHERE state!='acked' LIMIT 1").fetchone()
            require(row is None, "strategy_notification_pending", "A strategy notification is not acknowledged; no next decision.")
            row = db.execute("SELECT request_id FROM requests WHERE state IN ('pending','responded') LIMIT 1").fetchone()
            require(row is None, "strategy_request_pending", "An earlier request or plan has no final execution report.")

    def require_resolved_steps(self, db):
        row = db.execute("SELECT 1 FROM steps WHERE state IN ('claimed','effect_unknown','cleanup_unconfirmed') LIMIT 1").fetchone()
        require(row is None, "EFFECT_UNKNOWN", "An earlier strategy step is unresolved; no new model action.")

    def claim_request(self, request):
        self.require_resolved()
        data = canonical(request)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT 1 FROM requests WHERE request_id=?", (request["request_id"],)).fetchone()
            require(existing is None, "REQUEST_ID_CONFLICT", "A decision request cannot be reused or retried.")
            previous = db.execute("SELECT MAX(decision_seq) FROM requests WHERE session_id=? AND match_id=?",
                                  (request["session_id"], request["match_id"])).fetchone()[0]
            require(previous is None or request["decision_seq"] > previous, "REQUEST_ID_CONFLICT", "Decision sequence must increase.")
            self.require_resolved_steps(db)
            require(db.execute("SELECT 1 FROM events WHERE state!='acked' LIMIT 1").fetchone() is None and
                    db.execute("SELECT 1 FROM requests WHERE state IN ('pending','responded') LIMIT 1").fetchone() is None,
                    "strategy_request_pending", "Another request or notification is active.")
            db.execute("INSERT INTO requests VALUES(?,?,?,?,?,'pending',NULL)",
                       (request["request_id"], request["session_id"], request["match_id"], request["decision_seq"],
                        hashlib.sha256(data).hexdigest()))
        self.artifact(request["request_id"] + ".request.json", request)

    def record_response(self, request, response):
        self.artifact(request["request_id"] + ".response.json", response)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state FROM requests WHERE request_id=?", (request["request_id"],)).fetchone()
            require(row is not None and row["state"] == "pending", "REQUEST_ID_CONFLICT", "Response was already consumed or request was invalidated.")
            try:
                db.execute("UPDATE requests SET state='responded',decision_id=? WHERE request_id=?",
                           (response["decision_id"], request["request_id"]))
            except sqlite3.IntegrityError as error:
                raise DecisionError("REQUEST_ID_CONFLICT", "Decision ID was already used for this match.") from error

    def fail_request(self, request_id, code):
        self.artifact(request_id + ".failure.json", {"code": code, "recorded_at_ms": time.time_ns() // 1_000_000})
        with self.connect() as db:
            db.execute("UPDATE requests SET state='failed' WHERE request_id=? AND state='pending'", (request_id,))

    def finish_request(self, request_id):
        with self.connect() as db:
            row = db.execute("SELECT state FROM requests WHERE request_id=?", (request_id,)).fetchone()
            require(row is not None and row["state"] in ("responded", "failed"), "REQUEST_ID_CONFLICT", "Request cannot finish without its actual response or failure.")
            db.execute("UPDATE requests SET state='finished' WHERE request_id=?", (request_id,))

    def claim_step(self, request, response, step):
        identity = (request["session_id"], request["match_id"], response["decision_id"], step["step_id"])
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state,decision_id FROM requests WHERE request_id=?", (request["request_id"],)).fetchone()
            require(row is not None and row["state"] == "responded" and row["decision_id"] == response["decision_id"],
                    "REQUEST_ID_CONFLICT", "Plan does not belong to an accepted outstanding request.")
            self.require_resolved_steps(db)
            try:
                db.execute("INSERT INTO steps VALUES(?,?,?,?,'claimed',NULL)", identity)
            except sqlite3.IntegrityError as error:
                raise DecisionError("REQUEST_ID_CONFLICT", "This strategy step was already claimed; never dispatch it twice.") from error
        self.artifact(response["decision_id"] + "." + step["step_id"] + ".intent.json", step)
        return identity

    def finish_step(self, identity, result):
        require(result["outcome"] in ("not_dispatched", "effect_confirmed", "commit_confirmed", "effect_unknown", "cleanup_unconfirmed"),
                "INVALID_RESPONSE", "Only actual step outcomes may finish a claimed step.")
        path = self.artifact(identity[2] + "." + identity[3] + ".result.json", result)
        with self.connect() as db:
            cursor = db.execute("UPDATE steps SET state=?,result_path=? WHERE session_id=? AND match_id=? AND decision_id=? AND step_id=? AND state='claimed'",
                                (result["outcome"], path.name, *identity))
            require(cursor.rowcount == 1, "REQUEST_ID_CONFLICT", "Strategy step result is already fixed.")

    def queue_event(self, route, message):
        digest = hashlib.sha256(canonical(message)).hexdigest()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM events WHERE event_id=?", (message["event_id"],)).fetchone()
            if row:
                require(row["digest"] == digest and row["route"] == route, "REQUEST_ID_CONFLICT", "Event identity changed.")
                return row["state"]
            db.execute("INSERT INTO events VALUES(?,?,?,?,?,'pending')",
                       (message["event_id"], message["session_id"], message["match_id"], digest, route))
        self.artifact(message["event_id"] + ".event.json", message)
        return "pending"

    def ack_event(self, event_id, ack):
        path = self.directory / (event_id + ".ack.json")
        if not path.exists():
            self.artifact(path.name, ack)
        with self.connect() as db:
            cursor = db.execute("UPDATE events SET state='acked' WHERE event_id=?", (event_id,))
            require(cursor.rowcount == 1, "REQUEST_ID_CONFLICT", "Unknown event acknowledgment.")

    def pending_events(self):
        with self.connect() as db:
            return [(row["route"], read(self.directory / (row["event_id"] + ".event.json")))
                    for row in db.execute("SELECT route,event_id FROM events WHERE state!='acked' ORDER BY rowid")]
