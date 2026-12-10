"""Private decision execution history, event outbox, and exchange idempotency."""

from contextlib import contextmanager
import hashlib
import json
import sqlite3

from . import private_store, decision_contract_v2 as contract, decision_protocol_v2 as wire
from .decision_protocol_v1 import DecisionError, canonical, require


IDENTITY_FIELDS = ("execution_id", "match_id", "decision_id", "step_id",
                   "controller_session_id", "connection_generation")


def _text(value):
    return canonical(value).decode("utf-8")


def _route(route):
    require(type(route) is str and bool(route), "INVALID_REQUEST", "A message route is required.")


def _body(body):
    return body if type(body) is bytes else canonical(body)


class DecisionStore(private_store.Store):
    """Keep v2 records separate from v1; a durable claim never authorizes a retry."""

    def __init__(self, directory):
        super().__init__(directory)
        with self.connect() as db:
            db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS v2_executions (
                    execution_id TEXT PRIMARY KEY NOT NULL,
                    match_id TEXT NOT NULL, decision_id TEXT NOT NULL, step_id TEXT NOT NULL,
                    intent_json TEXT NOT NULL, receipt_json TEXT,
                    UNIQUE(match_id,decision_id,step_id));
                CREATE TABLE IF NOT EXISTS v2_execution_updates (
                    event_id TEXT PRIMARY KEY NOT NULL, execution_id TEXT NOT NULL,
                    revision INTEGER NOT NULL, update_json TEXT NOT NULL,
                    UNIQUE(execution_id,revision));
                CREATE TABLE IF NOT EXISTS v2_outbox (
                    event_id TEXT PRIMARY KEY NOT NULL, route TEXT NOT NULL,
                    message_json TEXT NOT NULL, ack_json TEXT);
                CREATE TABLE IF NOT EXISTS v2_exchanges (
                    route TEXT NOT NULL, identity_json TEXT NOT NULL,
                    body BLOB NOT NULL, response_json TEXT NOT NULL,
                    PRIMARY KEY(route,identity_json));
            """)

    @contextmanager
    def connect(self):
        with super().connect() as db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA temp_store=MEMORY")
            yield db

    def claim_execution(self, intent):
        data = _text(intent)
        intent = json.loads(data)
        require(type(intent) is dict and "execution_id" in intent,
                "INVALID_REQUEST", "An execution intent requires its identity.")
        contract.validate("Id", intent["execution_id"])
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT intent_json FROM v2_executions WHERE execution_id=?",
                             (intent["execution_id"],)).fetchone()
            if row is not None:
                require(row["intent_json"] == data, "REQUEST_ID_CONFLICT", "Execution intent changed.")
                return False
            require(set(IDENTITY_FIELDS + ("action", "context")) <= set(intent),
                    "INVALID_REQUEST", "Execution intents require their complete identity, action and context.")
            for field in IDENTITY_FIELDS[1:-1]:
                contract.validate("Id", intent[field])
            require(type(intent["connection_generation"]) is int and intent["connection_generation"] >= 1 and
                    type(intent["action"]) is dict and type(intent["context"]) is dict,
                    "INVALID_REQUEST", "An execution needs a connection generation and structured action/context.")
            require(db.execute("SELECT 1 FROM v2_executions WHERE match_id=? AND decision_id=? AND step_id=?",
                               (intent["match_id"], intent["decision_id"], intent["step_id"])).fetchone() is None,
                    "REQUEST_ID_CONFLICT", "This logical step already has an execution.")
            self._require_resolved_executions(db)
            try:
                db.execute("""
                    INSERT INTO v2_executions
                    (execution_id,match_id,decision_id,step_id,intent_json) VALUES(?,?,?,?,?)
                """, (intent["execution_id"], intent["match_id"], intent["decision_id"], intent["step_id"], data))
            except sqlite3.IntegrityError as error:
                raise DecisionError("REQUEST_ID_CONFLICT", "This logical step already has an execution.") from error
        return True

    @staticmethod
    def _execution(db, execution_id, *, missing_ok=False):
        row = db.execute("SELECT intent_json,receipt_json FROM v2_executions WHERE execution_id=?",
                         (execution_id,)).fetchone()
        if row is None and missing_ok:
            return None
        require(row is not None, "REQUEST_ID_CONFLICT", "Unknown execution identity.")
        receipt = json.loads(row["receipt_json"]) if row["receipt_json"] is not None else None
        updates = [json.loads(update["update_json"]) for update in db.execute(
            "SELECT update_json FROM v2_execution_updates WHERE execution_id=? ORDER BY revision",
            (execution_id,))]
        return {"intent": json.loads(row["intent_json"]), "receipt": receipt, "updates": updates,
                "view": contract.execution_view(receipt, updates) if receipt is not None else None}

    def execution(self, execution_id):
        contract.validate("Id", execution_id)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            return self._execution(db, execution_id)

    def find_execution(self, execution_id):
        contract.validate("Id", execution_id)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            return self._execution(db, execution_id, missing_ok=True)

    def finish_execution(self, execution_id, receipt):
        data = _text(receipt)
        receipt = json.loads(data)
        contract.validate("ExecutionReceipt", receipt)
        require(receipt["execution_id"] == execution_id,
                "REQUEST_ID_CONFLICT", "Receipt belongs to another execution.")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            execution = self._execution(db, execution_id)
            require(all(receipt[field] == execution["intent"][field] for field in IDENTITY_FIELDS),
                    "REQUEST_ID_CONFLICT", "Receipt does not match the originally claimed execution identity.")
            if execution["receipt"] is not None:
                require(_text(execution["receipt"]) == data, "REQUEST_ID_CONFLICT", "Original receipt is immutable.")
                return
            db.execute("UPDATE v2_executions SET receipt_json=? WHERE execution_id=?", (data, execution_id))

    def append_update(self, update, *, notify=False):
        data = _text(update)
        update = json.loads(data)
        contract.validate("ExecutionUpdate", update)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT update_json FROM v2_execution_updates WHERE event_id=?",
                             (update["event_id"],)).fetchone()
            if row is not None:
                require(row["update_json"] == data, "REQUEST_ID_CONFLICT", "Update event identity changed.")
                return
            execution = self._execution(db, update["execution_id"])
            require(execution["receipt"] is not None, "INVALID_V2_CONTRACT", "Updates require the original receipt.")
            contract.execution_view(execution["receipt"], [*execution["updates"], update])
            db.execute("INSERT INTO v2_execution_updates VALUES(?,?,?,?)",
                       (update["event_id"], update["execution_id"], update["revision"], data))
            if notify:
                record = self._execution(db, update["execution_id"])
                event = {
                    "schema_version": wire.VERSION, "message_type": "event",
                    "contract_id": execution["intent"]["context"]["contract_id"],
                    "event_id": wire.new_id("event"),
                    "sequence": db.execute("SELECT COALESCE(MAX(sequence),0)+1 FROM game_adapter_events").fetchone()[0],
                    "payload": {key: record[key] for key in ("receipt", "updates", "view")},
                }
                wire.validate(event, "event")
                data = _text(event)
                db.execute("INSERT INTO game_adapter_events VALUES(?,?)", (event["sequence"], data))
                db.execute("INSERT INTO v2_outbox(event_id,route,message_json) VALUES(?,?,?)",
                           (event["event_id"], "/v2/events", data))

    def _require_resolved_executions(self, db):
        for row in db.execute("SELECT execution_id FROM v2_executions"):
            view = self._execution(db, row["execution_id"])["view"]
            require(view is not None and not contract.execution_blocks_future_input(view),
                    "EFFECT_UNKNOWN", "An earlier execution has unresolved dispatch or submission; never retry it.")

    def require_resolved(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._require_resolved_executions(db)
            require(db.execute("SELECT 1 FROM v2_outbox WHERE ack_json IS NULL LIMIT 1").fetchone() is None,
                    "strategy_notification_pending", "A v2 notification is not acknowledged; no next decision.")

    def queue_message(self, route, message):
        _route(route)
        data = _text(message)
        message = json.loads(data)
        require(type(message) is dict and "event_id" in message,
                "INVALID_REQUEST", "Outbox messages require an event identity.")
        contract.validate("Id", message["event_id"])
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT route,message_json,ack_json FROM v2_outbox WHERE event_id=?",
                             (message["event_id"],)).fetchone()
            if row is not None:
                require(row["route"] == route and row["message_json"] == data,
                        "REQUEST_ID_CONFLICT", "Queued notification identity changed.")
                return "acked" if row["ack_json"] is not None else "pending"
            db.execute("INSERT INTO v2_outbox(event_id,route,message_json) VALUES(?,?,?)",
                       (message["event_id"], route, data))
        return "pending"

    def pending_messages(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            return [(row["route"], json.loads(row["message_json"])) for row in db.execute(
                "SELECT route,message_json FROM v2_outbox WHERE ack_json IS NULL ORDER BY rowid")]

    def ack_message(self, event_id, ack):
        data = _text(ack)
        ack = json.loads(data)
        require(type(ack) is dict and ack.get("event_id") == event_id,
                "REQUEST_ID_CONFLICT", "Acknowledgment must identify its queued event.")
        contract.validate("Id", event_id)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT message_json,ack_json FROM v2_outbox WHERE event_id=?",
                             (event_id,)).fetchone()
            require(row is not None, "REQUEST_ID_CONFLICT", "Unknown notification acknowledgment.")
            message = json.loads(row["message_json"])
            require(all(field not in message or field in ack and _text(ack[field]) == _text(message[field])
                        for field in ("execution_id", "revision")),
                    "REQUEST_ID_CONFLICT", "Acknowledgment does not identify the queued execution revision.")
            if message.get("schema_version") == "2.0":
                payload = message.get("payload")
                require(type(payload) is dict and "contract_id" in message,
                        "INVALID_V2_CONTRACT", "A v2 event requires its payload and contract identity.")
                expected = {"contract_id": message["contract_id"],
                            "payload_sha256": hashlib.sha256(canonical(payload)).hexdigest(),
                            "execution_id": None, "revision": None}
                if "receipt" in payload:
                    require(set(payload) == {"receipt", "updates", "view"},
                            "INVALID_V2_CONTRACT", "Execution events require the complete immutable record.")
                    view = contract.execution_view(payload["receipt"], payload["updates"])
                    require(_text(view) == _text(payload["view"]), "INVALID_V2_CONTRACT",
                            "Queued execution view differs from its immutable history.")
                    expected.update(execution_id=payload["receipt"]["execution_id"], revision=view["revision"])
                require(all(field in ack and _text(ack[field]) == _text(value)
                            for field, value in expected.items()),
                        "REQUEST_ID_CONFLICT", "Acknowledgment does not match the queued v2 contract and payload.")
            if row["ack_json"] is not None:
                require(row["ack_json"] == data, "REQUEST_ID_CONFLICT", "Acknowledgment is already immutable.")
                return
            db.execute("UPDATE v2_outbox SET ack_json=? WHERE event_id=?", (data, event_id))

    def lookup_exchange(self, route, identity, body):
        _route(route)
        identity, body = _text(identity), _body(body)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT body,response_json FROM v2_exchanges WHERE route=? AND identity_json=?",
                             (route, identity)).fetchone()
            if row is None:
                return None
            require(row["body"] == body, "REQUEST_ID_CONFLICT", "Exchange identity was reused with another body.")
            return json.loads(row["response_json"])

    def save_exchange(self, route, identity, body, response):
        _route(route)
        identity, body, response = _text(identity), _body(body), _text(response)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT body,response_json FROM v2_exchanges WHERE route=? AND identity_json=?",
                             (route, identity)).fetchone()
            if row is not None:
                require(row["body"] == body and row["response_json"] == response,
                        "REQUEST_ID_CONFLICT", "Exchange request or original response changed.")
                return
            db.execute("INSERT INTO v2_exchanges VALUES(?,?,?,?)", (route, identity, body, response))
