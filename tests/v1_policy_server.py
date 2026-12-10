"""Loopback v1 policy server used only by tests."""

import argparse
from copy import deepcopy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import secrets
import socket
import threading
import time

from mono_gameplay import decision_protocol_v1 as protocol
from mono_gameplay import private_store
from mono_gameplay.decision_protocol_v1 import DecisionError, require

SCENARIOS = ("single", "sequence", "wait", "stop", "invalid_json", "stale", "duplicate_step",
             "unsupported_action", "oversized", "timeout", "wrong_ack", "drop_ack")


class MockState:
    def __init__(self, directory, scenario="single", delay_seconds=1):
        require(scenario in SCENARIOS, "mock_scenario", "Unknown mock scenario.")
        require(type(delay_seconds) in (int, float) and 0 <= delay_seconds <= 60,
                "mock_delay", "Mock delay must be bounded.")
        self.store = private_store.Store(directory)
        self.scenario, self.delay_seconds = scenario, delay_seconds
        self.lock = threading.Lock()
        with self.store.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS mock_messages (
                    route TEXT NOT NULL, identity TEXT NOT NULL, digest TEXT NOT NULL, response TEXT NOT NULL,
                    PRIMARY KEY(route,identity));
                CREATE TABLE IF NOT EXISTS mock_ends (
                    session_id TEXT NOT NULL, match_id TEXT NOT NULL, event_id TEXT NOT NULL,
                    PRIMARY KEY(session_id,match_id));
            """)

    def response(self, request):
        scenario = self.scenario
        actions = request["action_candidates"]
        picked = deepcopy(actions[-1] if scenario == "unsupported_action" else actions[0]) if actions else None
        steps = [{"step_id": "step-1", "action": picked}] if picked is not None else []
        mode, status, wait = "single", "act" if steps else "wait", 0 if steps else min(250, request["limits"]["max_wait_ms"])
        if scenario == "sequence" and request["capabilities"]["sequence_supported"]:
            mode = "validated_sequence"
            picked = []
            for kind in ("play_minion", "attack", "end_turn"):
                action = next((row for row in actions if row["kind"] == kind), None)
                if action is not None:
                    picked.append(deepcopy(action))
            if request["observation"]["choice"] is not None or not picked:
                picked = [deepcopy(actions[0])] if actions else []
            steps = [{"step_id": f"step-{i}", "action": action}
                     for i, action in enumerate(picked[:request["limits"]["max_actions"]], 1)]
        if scenario in ("wait", "stop"):
            status, steps = scenario, []
            wait = min(250, request["limits"]["max_wait_ms"]) if scenario == "wait" else 0
        response = {"schema_version": "1.0", "message_type": "decision_response",
            "request_id": request["request_id"], "observation_id": request["observation"]["observation_id"],
            "decision_id": "mock-" + secrets.token_hex(16), "status": status, "execution_mode": mode,
            "actions": steps, "wait_ms": wait, "reason": "Deterministic mock; not a strategy model.", "model_state": None}
        if scenario == "stale":
            response["observation_id"] = "mock-stale-observation"
        elif scenario == "duplicate_step":
            response["execution_mode"] = "validated_sequence"
            response["actions"] = steps * 2
        elif scenario == "unsupported_action":
            response["actions"][0]["action"] = {"kind": "quit_client"}
        return response

    def handle(self, route, message):
        kind = {"/v1/decide": "decision_request", "/v1/execution-reports": "execution_report",
                "/v1/match-ends": "match_end"}.get(route)
        require(kind is not None, "INVALID_REQUEST", "Unknown mock endpoint.")
        protocol.validate(message, kind)
        if kind == "decision_request":
            protocol.validate_request(message)
        elif kind == "execution_report":
            protocol.validate_report(message)
        else:
            protocol.validate_end(message)
        identity = message["request_id"] if kind == "decision_request" else message["event_id"]
        digest = hashlib.sha256(protocol.canonical(message)).hexdigest()
        with self.lock, self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT digest,response FROM mock_messages WHERE route=? AND identity=?", (route, identity)).fetchone()
            if previous is not None:
                require(previous["digest"] == digest, "REQUEST_ID_CONFLICT", "The same mock identity has a different body.")
                result = json.loads(previous["response"])
                if kind != "decision_request":
                    result["status"] = "duplicate"
                return result
            if kind == "match_end":
                previous = db.execute("SELECT event_id FROM mock_ends WHERE session_id=? AND match_id=?",
                                      (message["session_id"], message["match_id"])).fetchone()
                require(previous is None, "REQUEST_ID_CONFLICT", "The mock match already has its final outcome.")
                db.execute("INSERT INTO mock_ends VALUES(?,?,?)",
                           (message["session_id"], message["match_id"], message["event_id"]))
            if kind == "decision_request":
                require(db.execute("SELECT 1 FROM mock_ends WHERE session_id=? AND match_id=?",
                                   (message["session_id"], message["match_id"])).fetchone() is None,
                        "MATCH_CHANGED", "The mock match has already ended.")
                result = self.response(message)
            else:
                result = {"schema_version": "1.0", "message_type": "ack", "event_id": identity, "status": "accepted"}
                if self.scenario == "wrong_ack":
                    result["event_id"] = "mock-wrong-event"
            self.store.artifact("mock-" + secrets.token_hex(16) + ".json", {"route": route, "message": message, "response": result})
            db.execute("INSERT INTO mock_messages VALUES(?,?,?,?)", (route, identity, digest, protocol.canonical(result).decode()))
            return result


class Server(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def __init__(self, address, state):
        require(ipaddress.ip_address(address[0]).is_loopback, "mock_bind", "Mock strategy service must bind loopback.")
        self.address_family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
        self.state = state
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.settimeout(3)

    def log_message(self, *_):
        pass

    def reply(self, status, value=None, body=None):
        body = protocol.canonical(value) if body is None else body
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        finally:
            self.close_connection = True

    def do_GET(self):
        self.reply(405, {"schema_version": "1.0", "message_type": "error", "request_id": None,
                         "code": "INVALID_REQUEST", "message": "Use the documented POST endpoints."})

    def do_POST(self):
        identity = None
        try:
            length = self.headers.get("Content-Length")
            require(self.headers.get("Transfer-Encoding") is None and length is not None and length.isdecimal(),
                    "INVALID_REQUEST", "Mock requires an explicit bounded Content-Length.")
            require(int(length) <= protocol.REQUEST_BYTES, "PAYLOAD_TOO_LARGE", "Mock request exceeded its byte limit.")
            require(self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() == "application/json",
                    "INVALID_REQUEST", "Mock expects application/json.")
            raw = self.rfile.read(int(length))
            require(len(raw) == int(length), "INVALID_REQUEST", "Truncated mock request.")
            message = protocol.loads(raw, protocol.REQUEST_BYTES)
            identity = message.get("request_id") if type(message) is dict else None
            result = self.server.state.handle(self.path, message)
            scenario = self.server.state.scenario
            if self.path == "/v1/decide":
                if scenario == "timeout":
                    time.sleep(self.server.state.delay_seconds)
                if scenario == "invalid_json":
                    return self.reply(200, body=b'{"unfinished":')
                if scenario == "oversized":
                    return self.reply(200, body=b" " * (protocol.RESPONSE_BYTES + 1))
            elif scenario == "drop_ack":
                return self.reply(503, {"schema_version": "1.0", "message_type": "error", "request_id": identity,
                                        "code": "INTERNAL_ERROR", "message": "Intentional mock notification failure."})
            self.reply(200, result)
        except DecisionError as error:
            status = 409 if error.code == "REQUEST_ID_CONFLICT" else 413 if error.code == "PAYLOAD_TOO_LARGE" else 400
            self.reply(status, {"schema_version": "1.0", "message_type": "error", "request_id": identity,
                                "code": error.code if error.code in protocol.validator().schema["$defs"]["code"]["enum"] else "INVALID_REQUEST",
                                "message": str(error)[:512]})
        except Exception as error:
            from mono_probe.probe import describe_error
            describe_error(error, "mock_strategy_handler")
            self.reply(500, {"schema_version": "1.0", "message_type": "error", "request_id": identity,
                             "code": "INTERNAL_ERROR", "message": "Mock handler failure; see private local diagnostics."})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--scenario", choices=SCENARIOS, default="single")
    parser.add_argument("--delay-seconds", type=float, default=1)
    parser.add_argument("--records", type=str, default=str(protocol.ROOT / "local/mock-strategy" / secrets.token_hex(16)))
    args = parser.parse_args(argv)
    server = Server((args.host, args.port), MockState(args.records, args.scenario, args.delay_seconds))
    try:
        print(json.dumps({"status": "listening", "host": args.host, "port": server.server_port, "scenario": args.scenario}), flush=True)
        server.serve_forever(poll_interval=.1)
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
