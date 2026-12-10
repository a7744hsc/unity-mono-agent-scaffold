"""Loopback policy service: public decision snapshots in, candidate references out."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
from pathlib import Path
import re
import socket
import threading
import time
from typing import Any

from . import lab_logging, policy_api, decision_protocol_v1 as p, decision_protocol_v2 as wire
from . import decision_store


_UNSET_REASONING_EFFORT = object()


def decide(request):
    return policy_api.execute_policy_request(policy_api.WarriorRulesPolicy(), request)


class PolicyCatalog:
    """Pin each selectable policy to its own persistent contracts and receipts."""

    def __init__(self, directory, *, default_backend=policy_api.DEFAULT_POLICY_BACKEND, **config):
        self.directory = Path(directory)
        p.require(default_backend in policy_api.POLICY_NAMES, "INVALID_REQUEST", "Unknown default policy backend.")
        max_tok = config.get("llm_max_output_tokens")
        p.require(
            max_tok is None or (type(max_tok) is int and 1 <= max_tok <= 32768),
            "INVALID_REQUEST",
            "llm_max_output_tokens must be an integer in 1..32768.",
        )
        eff = config.get("llm_reasoning_effort")
        p.require(
            eff is None or eff in policy_api.LLM_REASONING_EFFORTS,
            "INVALID_REQUEST",
            f"llm_reasoning_effort must be one of {policy_api.LLM_REASONING_EFFORTS}.",
        )
        self.default_backend = default_backend
        self.config = config
        self.states: dict[str, PolicyServiceState] = {}
        self.lock = threading.Lock()

    def select(self, policy_id: str):
        if policy_id.startswith("resume_"):
            with self.lock:
                state = self.states.get(policy_id)
            p.require(state is not None, "POLICY_UNAVAILABLE", "Recovered policy route is not registered.")
            return state
        legacy = policy_id == "unify" and (self.directory / "policy-catalog/unify/v2-policy.json").is_file()
        p.require(policy_id in policy_api.POLICY_NAMES or legacy,
                  "INVALID_REQUEST", f"Unknown policy: {policy_id}")
        with self.lock:
            if policy_id not in self.states:
                backend = "random" if legacy else policy_id
                config = dict(self.config)
                # Scope non-default LLM overrides strictly to default_backend when explicitly set,
                # or only to policies supporting the full configured override set when default_backend is 'random'.
                allow_overrides = (
                    backend == self.default_backend
                    if self.default_backend != policy_api.DEFAULT_POLICY_BACKEND
                    else (
                        backend in policy_api.REASONING_EFFORT_POLICIES
                        and (
                            config.get("llm_max_output_tokens") is None
                            or backend in policy_api.MAX_OUTPUT_TOKENS_POLICIES
                        )
                    )
                )
                if not allow_overrides or backend not in policy_api.REASONING_EFFORT_POLICIES:
                    config.pop("llm_reasoning_effort", None)
                if not allow_overrides or backend not in policy_api.MAX_OUTPUT_TOKENS_POLICIES:
                    config["llm_max_output_tokens"] = None
                if not allow_overrides or backend not in policy_api.DUAL_CAPABLE_POLICIES:
                    config.pop("llm_dual", None)
                if backend in policy_api.DUAL_LLM_POLICIES and backend != self.default_backend:
                    for option in ("llm_endpoint", "llm_model", "llm_max_output_tokens", "llm_timeout_ms"):
                        config[option] = None
                state = PolicyServiceState(self.directory / "policy-catalog" / policy_id, policy=backend, **config)
                self.states[policy_id] = state
            return self.states[policy_id]

    def reopen(self, directory: Path, marker: dict):
        directory = Path(directory)
        p.require(directory.is_absolute() and directory.resolve() == directory and directory.is_relative_to(p.ROOT / "local")
                  and directory != p.ROOT / "local"
                  and (directory / "strategy.sqlite").is_file() and not (directory / "strategy.sqlite").is_symlink(),
                  "POLICY_UNAVAILABLE", "Original policy journal is unavailable.")
        from . import private_store

        saved = private_store.read(directory / "v2-policy.json")
        p.require(isinstance(saved, dict) and saved == marker and isinstance(saved.get("config"), dict)
                  and isinstance(saved.get("name"), str),
                  "VERSION_UNSUPPORTED", "Original policy marker changed or is invalid.")
        backend_name = {"random_policy": "random", "warrior_rules": "warrior"}.get(saved.get("name"), saved.get("name"))
        p.require(backend_name in policy_api.POLICY_NAMES,
                  "VERSION_UNSUPPORTED", "Original policy identity cannot be restored.")
        cfg = saved["config"]
        kwargs = {
            "seed": cfg.get("seed", cfg.get("configured_seed")),
            "llm_endpoint": cfg.get("endpoint"),
            "llm_model": cfg.get("model"),
            "llm_timeout_ms": cfg.get("timeout_ms"),
            "llm_reasoning_effort": cfg.get("reasoning_effort", "none"),
            "llm_max_output_tokens": cfg.get("max_output_tokens"),
        }
        dual_marker = cfg.get("dual_models") or (cfg.get("models") if backend_name in policy_api.DUAL_LLM_POLICIES else None)
        if dual_marker is not None:
            kwargs["llm_dual"] = policy_api.DualModelConfig.from_marker(dual_marker)
            kwargs["llm_model"] = None
            kwargs["llm_reasoning_effort"] = "none"
        backend, _ = policy_api.resolve_policy(backend_name, **kwargs)
        p.require(backend.descriptor().service_marker(wire.fingerprint()) == saved,
                  "VERSION_UNSUPPORTED", "Installed policy does not match the original journal.")
        key = f"resume_{wire.digest({'records': str(directory), 'marker': saved})[:32]}"
        with self.lock:
            if key not in self.states:
                self.states[key] = PolicyServiceState(directory, policy=backend_name, **kwargs)
            return key, self.states[key]

    def latest_decision(self, default):
        with self.lock:
            states = (default, *self.states.values())
        return max((state.latest_decision() for state in states),
                   key=lambda decision: decision.get("published_at_ms") or 0)


class PolicyServiceState:
    def __init__(
        self,
        directory,
        policy=decide,
        *,
        seed=None,
        llm_endpoint=None,
        llm_model=None,
        llm_reasoning_effort=_UNSET_REASONING_EFFORT,
        llm_max_output_tokens=None,
        llm_timeout_ms=None,
        llm_dual=None,
    ):
        self.store = decision_store.DecisionStore(directory)
        spec = "warrior" if policy is decide else policy
        if llm_reasoning_effort is _UNSET_REASONING_EFFORT:
            llm_reasoning_effort = (
                None if spec in (policy_api.WARRIOR_V7_POLICY, policy_api.WARRIOR_V8_POLICY) else "none"
            )
        self.policy_object, resolved_policy = policy_api.resolve_policy(
            spec,
            seed=seed,
            llm_endpoint=llm_endpoint,
            llm_model=llm_model,
            llm_reasoning_effort=llm_reasoning_effort,
            llm_max_output_tokens=llm_max_output_tokens,
            llm_timeout_ms=llm_timeout_ms,
            llm_dual=llm_dual,
            llm_diagnostics_dir=Path(directory) / "llm-diagnostics",
        )
        self._decision_debug_lock = threading.Lock()
        self._decision_revision = 0
        self._latest_decision: dict[str, Any] | None = None
        self._pending_policy_trace: dict[str, Any] | None = None
        if self.policy_object is not None:
            self.policy = lambda request: policy_api.execute_policy_request(
                self.policy_object,
                request,
                trace_sink=self._accept_policy_trace,
            )
        else:
            self.policy = resolved_policy
        self.lock = threading.Lock()
        with self.store.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS v2_contracts (id TEXT PRIMARY KEY, welcome TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS v2_service_ends (match_id TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS v2_service_bindings (
                    match_id TEXT PRIMARY KEY, generation INTEGER NOT NULL, controller TEXT NOT NULL, decision_seq INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS v2_service_receipts (
                    execution_id TEXT PRIMARY KEY, record_json TEXT NOT NULL);
            """)
        if self.policy_object is not None:
            self.marker = self.policy_object.descriptor().service_marker(wire.fingerprint())
        else:
            self.marker = {
                "schema_sha256": wire.fingerprint(),
                "policy_interface": "callable_custom",
                "policy": getattr(policy, "__name__", "callable"),
                "backend_kind": "custom",
            }
        marker = self.store.directory / "v2-policy.json"
        from . import private_store
        if marker.exists():
            p.require(private_store.read(marker) == self.marker, "VERSION_UNSUPPORTED", "Service journal belongs to another contract.")
        else:
            private_store.write(marker, self.marker)

    def _accept_policy_trace(self, trace: dict[str, Any]) -> None:
        self._pending_policy_trace = trace

    def _publish_decision(self, value: dict[str, Any]) -> None:
        with self._decision_debug_lock:
            self._decision_revision += 1
            self._latest_decision = {
                "revision": self._decision_revision,
                "published_at_ms": time.time_ns() // 1_000_000,
                **value,
            }

    def latest_decision(self, *, now_ms: int | None = None) -> dict[str, Any]:
        current_ms = now_ms if now_ms is not None else time.time_ns() // 1_000_000
        with self._decision_debug_lock:
            value = self._latest_decision
            revision = self._decision_revision
        if value is None:
            return {
                "status": "empty",
                "revision": revision,
                "published_at_ms": None,
                "age_ms": None,
                "policy": self.marker,
            }
        return {**value, "age_ms": max(0, current_ms - value["published_at_ms"])}

    def _decision_identity(self, request: dict[str, Any]) -> dict[str, Any]:
        snapshot = request["payload"]["snapshot"]
        state = snapshot["state"]
        return {
            "request_id": request["request_id"],
            "decision_seq": request["decision_seq"],
            "snapshot_id": snapshot["context"]["snapshot_id"],
            "decision_context_id": snapshot["context"]["decision_context_id"],
            "match_id": snapshot["context"]["match_id"],
            "phase": (
                state["observation"]["phase"]
                if state["kind"] == "traditional"
                else state.get("phase")
            ),
            "candidate_count": len(snapshot["legal_actions"]),
        }

    def _plan_execution_confirmed(self, contract_id: str, report: dict[str, Any]) -> bool:
        steps = report["steps"]
        if (report["status"] != "executed" or report["code"] != "OK" or not steps
                or any(step["outcome"] != "executed" or step["execution_id"] is None for step in steps)
                or len({step["execution_id"] for step in steps}) != len(steps)):
            return False
        with self.store.connect() as db:
            row = db.execute(
                "SELECT body, response_json FROM v2_exchanges WHERE route='/v2/decide' AND identity_json=?",
                (p.canonical(report["request_id"]).decode(),),
            ).fetchone()
            if row is None:
                return False
            response = json.loads(row["response_json"])
            if ((response["contract_id"], response["decision_id"]) != (contract_id, report["decision_id"])
                    or [step["step_id"] for step in steps] != [action["step_id"] for action in response["actions"]]):
                return False
            context = json.loads(row["body"])["payload"]["snapshot"]["context"]
            for step in steps:
                execution = db.execute(
                    "SELECT record_json FROM v2_service_receipts WHERE execution_id=?", (step["execution_id"],),
                ).fetchone()
                if execution is None:
                    return False
                record = json.loads(execution["record_json"])
                receipt, facts = record["receipt"], record["view"]["facts"]
                if (receipt["decision_id"] != response["decision_id"] or receipt["step_id"] != step["step_id"]
                        or any(receipt[key] != context[key] for key in
                               ("match_id", "controller_session_id", "connection_generation"))
                        or facts["submission"] != "confirmed" or facts["progress"] != "stable"):
                    return False
        return True

    def handle(self, route, message):
        with lab_logging.runtime_mode(skip_jsonschema=True):
            try:
                return self._handle_impl(route, message)
            except (KeyError, TypeError, ValueError, IndexError, AttributeError) as err:
                lab_logging.dump_error_json(
                    f"service.{route.strip('/') or 'unknown'}",
                    message,
                    err,
                    schema_kind=wire.ROUTES.get(route),
                )
                raise p.DecisionError("INVALID_REQUEST", f"Malformed v2 {route} payload: {err}") from err
            except p.DecisionError as err:
                if err.code in ("INVALID_V2_CONTRACT", "INVALID_REQUEST", "INVALID_RESPONSE") and route in wire.ROUTES:
                    lab_logging.dump_error_json(
                        f"service.{route.strip('/')}",
                        message,
                        err,
                        schema_kind=wire.ROUTES.get(route),
                    )
                raise

    def _handle_impl(self, route, message):
        p.require(route in wire.ROUTES, "INVALID_REQUEST", "Unknown v2 endpoint; no v1 fallback.")
        wire.validate(message, wire.ROUTES[route])
        identity = message["event_id"] if route == "/v2/events" else message["request_id"]
        with self.lock:
            previous = self.store.lookup_exchange(route, identity, message)
            if previous is not None:
                return previous
            if route == "/v2/handshake":
                p.require(wire.VERSION in message["versions"] and message["schema_sha256"] == wire.fingerprint() and
                          set(message["features"]) == set(wire.FEATURES), "VERSION_UNSUPPORTED",
                          "No exact supported v2 contract; never silently downgrade.")
                result = {"schema_version": wire.VERSION, "message_type": "welcome", "request_id": identity,
                    "contract_id": wire.new_id("contract"), "version": wire.VERSION, "features": list(wire.FEATURES),
                    "schema_sha256": wire.fingerprint(), "max_message_bytes": message["max_message_bytes"]}
                with self.store.connect() as db:
                    db.execute("INSERT INTO v2_contracts VALUES(?,?)", (result["contract_id"], p.canonical(result).decode()))
            else:
                with self.store.connect() as db:
                    known = db.execute("SELECT welcome FROM v2_contracts WHERE id=?", (message["contract_id"],)).fetchone()
                p.require(known is not None, "VERSION_UNSUPPORTED", "Handshake contract is not active.")
                welcome = json.loads(known[0])
                p.require(len(p.canonical(message)) <= welcome["max_message_bytes"],
                          "PAYLOAD_TOO_LARGE", "Message exceeds the negotiated bound.")
                if route == "/v2/decide":
                    context = message["payload"]["snapshot"]["context"]
                    match_id = context["match_id"]
                    with self.store.connect() as db:
                        ended = db.execute("SELECT 1 FROM v2_service_ends WHERE match_id=?", (match_id,)).fetchone()
                        binding = db.execute("SELECT * FROM v2_service_bindings WHERE match_id=?", (match_id,)).fetchone()
                    p.require(ended is None, "MATCH_CHANGED", "Match has already ended.")
                    if binding is not None:
                        p.require(context["connection_generation"] > binding["generation"] or
                                  context["connection_generation"] == binding["generation"] and
                                  context["controller_session_id"] == binding["controller"] and
                                  message["decision_seq"] > binding["decision_seq"],
                                  "STATE_STALE", "Old connection or decision sequence is no longer active.")
                    decision_identity = self._decision_identity(message)
                    self._pending_policy_trace = None
                    started = time.perf_counter()
                    self._publish_decision({
                        "status": "thinking",
                        "policy": self.marker,
                        "decision": decision_identity,
                        "generator": None,
                        "response": None,
                    })
                    try:
                        result = wire.validate_response(self.policy(message), message)
                    except Exception as error:
                        self._publish_decision({
                            "status": "error",
                            "policy": self.marker,
                            "decision": decision_identity,
                            "generator": (self._pending_policy_trace or {}).get("metadata"),
                            "response": None,
                            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                            "error": {
                                "type": type(error).__name__,
                                "code": getattr(error, "code", "INTERNAL_ERROR"),
                            },
                        })
                        raise
                    self._publish_decision({
                        "status": "completed",
                        "policy": self.marker,
                        "decision": decision_identity,
                        "generator": (self._pending_policy_trace or {}).get("metadata"),
                        "response": {
                            "status": result["status"],
                            "actions": result["actions"],
                            "wait_ms": result["wait_ms"],
                            "reason": result["reason"],
                        },
                        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                    })
                    with self.store.connect() as db:
                        db.execute("INSERT OR REPLACE INTO v2_service_bindings VALUES(?,?,?,?)", (
                            match_id, context["connection_generation"], context["controller_session_id"], message["decision_seq"]))
                else:
                    payload = message["payload"]
                    execution_id, revision = None, None
                    if "receipt" in payload:
                        execution_id = payload["receipt"]["execution_id"]
                        revision = payload["view"]["revision"]
                        with self.store.connect() as db:
                            old = db.execute("SELECT record_json FROM v2_service_receipts WHERE execution_id=?", (execution_id,)).fetchone()
                            if old is not None:
                                previous_record = json.loads(old[0])
                                p.require(previous_record["receipt"] == payload["receipt"] and all(
                                    left == right for left, right in zip(previous_record["updates"], payload["updates"])),
                                    "REQUEST_ID_CONFLICT", "Execution history contradicts the original service record.")
                                if len(previous_record["updates"]) > len(payload["updates"]):
                                    payload_to_save = previous_record
                                else:
                                    payload_to_save = payload
                            else:
                                payload_to_save = payload
                            db.execute("INSERT OR REPLACE INTO v2_service_receipts VALUES(?,?)",
                                       (execution_id, p.canonical(payload_to_save).decode()))
                    elif "outcome" in payload:
                        with self.store.connect() as db:
                            old = db.execute("SELECT body FROM v2_service_ends WHERE match_id=?", (payload["match_id"],)).fetchone()
                            p.require(old is None or old[0] == p.canonical(payload).decode(),
                                      "REQUEST_ID_CONFLICT", "Conflicting match outcomes.")
                            db.execute("INSERT OR IGNORE INTO v2_service_ends VALUES(?,?)",
                                       (payload["match_id"], p.canonical(payload).decode()))
                    elif "steps" in payload:
                        observe_plan = getattr(self.policy_object, "observe_plan_report", None)
                        if observe_plan is not None:
                            observe_plan(message["contract_id"], payload["request_id"],
                                         confirmed=self._plan_execution_confirmed(message["contract_id"], payload))
                    result = {"schema_version": wire.VERSION, "message_type": "ack",
                        "contract_id": message["contract_id"], "event_id": identity,
                        "payload_sha256": wire.digest(payload), "execution_id": execution_id, "revision": revision}
            wire.validate(result, result["message_type"])
            self.store.save_exchange(route, identity, message, result)
            return result


class PolicyHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def __init__(self, address, state, *, catalog=None):
        p.require(ipaddress.ip_address(address[0]).is_loopback, "strategy_endpoint", "V2 service is loopback-only.")
        self.address_family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
        self.state = state
        self.catalog = catalog
        super().__init__(address, PolicyHTTPHandler)


class PolicyHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.settimeout(3)

    def log_message(self, *_):
        pass

    def reply(self, status, value):
        body = p.canonical(value)
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            self.close_connection = True

    def do_GET(self):
        catalog = self.server.catalog
        if self.path == "/v1/policy-binding":
            state = self.server.state
            self.reply(200, {"records": str(state.store.directory), "marker": state.marker})
            return
        if self.path == "/v1/policies" and catalog is not None:
            self.reply(200, {"policies": [*policy_api.POLICY_NAMES, policy_api.DEFAULT_POLICY_ID],
                             "default": catalog.default_backend})
            return
        selected = re.fullmatch(r"/v1/policies/([a-z][a-z0-9_]{0,63})", self.path)
        if selected is not None and catalog is not None:
            try:
                requested = selected[1]
                policy_id = catalog.default_backend if requested == policy_api.DEFAULT_POLICY_ID else requested
                state = catalog.select(policy_id)
            except p.DecisionError as error:
                self.reply(400, {"code": error.code, "message": str(error)})
                return
            self.reply(200, {"policy_id": policy_id, "endpoint_path": f"/v1/policies/{policy_id}",
                             "records": str(state.store.directory), "marker": state.marker})
            return
        if self.path == "/v2/latest-decision":
            value = (catalog.latest_decision(self.server.state) if catalog is not None
                     else self.server.state.latest_decision())
            tag = (wire.digest({k: v for k, v in value.items() if k != "age_ms"})
                   if catalog is not None else value["revision"])
            etag = f'"latest-decision-{tag}"'
            if self.headers.get("If-None-Match") == etag:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = p.canonical(value)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("ETag", etag)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True
            return
        self.reply(405, {"schema_version": wire.VERSION, "code": "INVALID_REQUEST", "message": "Use POST."})

    def do_POST(self):
        try:
            length = self.headers.get("Content-Length")
            p.require(self.headers.get("Transfer-Encoding") is None and length is not None and length.isdecimal(),
                      "INVALID_REQUEST", "Explicit bounded Content-Length is required.")
            p.require(int(length) <= wire.REQUEST_BYTES, "PAYLOAD_TOO_LARGE", "Request exceeds its byte limit.")
            p.require(self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() == "application/json",
                      "INVALID_REQUEST", "Expected application/json.")
            raw = self.rfile.read(int(length))
            p.require(len(raw) == int(length), "INVALID_REQUEST", "Truncated JSON request.")
            state, route = self.server.state, self.path
            if route == "/v1/resume-policy":
                value = p.loads(raw, wire.REQUEST_BYTES)
                p.require(self.server.catalog is not None and isinstance(value, dict)
                          and isinstance(value.get("records"), str) and isinstance(value.get("marker"), dict),
                          "INVALID_REQUEST", "Exact original policy journal and marker are required.")
                key, recovered = self.server.catalog.reopen(Path(value["records"]), value["marker"])
                self.reply(200, {"endpoint_path": "/v1/policies/" + key,
                                 "records": str(recovered.store.directory), "marker": recovered.marker})
                return
            scoped = re.fullmatch(r"/v1/policies/([a-z][a-z0-9_]{0,63})(/v2/[^/]+)", route)
            if scoped is not None:
                p.require(self.server.catalog is not None and scoped[2] in wire.ROUTES,
                          "INVALID_REQUEST", "Unknown scoped policy endpoint.")
                state, route = self.server.catalog.select(scoped[1]), scoped[2]
            self.reply(200, state.handle(route, p.loads(raw, wire.REQUEST_BYTES)))
        except p.DecisionError as error:
            self.reply(409 if error.code == "REQUEST_ID_CONFLICT" else 413 if error.code == "PAYLOAD_TOO_LARGE" else 400,
                       {"schema_version": wire.VERSION, "code": error.code, "message": str(error)[:512]})
        except Exception as error:
            from mono_probe.probe import describe_error
            describe_error(error, "policy_service")
            self.reply(500, {"schema_version": wire.VERSION, "code": "INTERNAL_ERROR", "message": "See private diagnostics."})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--default-policy", "--policy", dest="policy", choices=policy_api.POLICY_NAMES,
                        default=policy_api.DEFAULT_POLICY_BACKEND,
                        help="Backend selected by default for new and unbound matches.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Optional integer RNG seed for Beam fallback or --policy=random.")
    parser.add_argument("--llm-endpoint", default=None,
                        help="Loopback Responses API URL for LLM policies.")
    parser.add_argument("--llm-model", default=None,
                        help="Responses API model for LLM policies.")
    parser.add_argument(
        "--llm-reasoning-effort",
        choices=policy_api.LLM_REASONING_EFFORTS,
        help="Responses API reasoning effort (orthogonal to max_output_tokens).",
    )
    parser.add_argument(
        "--llm-max-output-tokens",
        type=int,
        default=None,
        help="Responses API max_output_tokens cap (orthogonal to reasoning_effort).",
    )
    parser.add_argument("--llm-timeout-ms", type=int, default=None,
                        help="LLM timeout; dual LLM uses one shared deadline.")
    policy_api.add_dual_model_args(parser)
    parser.add_argument("--records", default=str(p.ROOT / "local/policy-service" / wire.new_id("run")))
    parser.add_argument("--catalog-records", type=Path, help=argparse.SUPPRESS)
    lab_logging.add_log_level_arg(parser)
    args = parser.parse_args(argv)
    roles = policy_api.dual_model_overrides(args)
    if roles and args.policy not in policy_api.DUAL_CAPABLE_POLICIES:
        parser.error(f"Dual model options require --default-policy in {policy_api.DUAL_CAPABLE_POLICIES}.")
    effective_level = lab_logging.configure_runtime(level=args.log_level, skip_jsonschema=True)
    config = dict(
        seed=args.seed,
        llm_endpoint=args.llm_endpoint,
        llm_model=args.llm_model,
        llm_max_output_tokens=args.llm_max_output_tokens,
        llm_timeout_ms=args.llm_timeout_ms,
        llm_dual=policy_api.DualModelConfig(**roles) if roles else None,
    )
    if args.llm_reasoning_effort is not None:
        config["llm_reasoning_effort"] = args.llm_reasoning_effort
    default_config = {**config}
    if args.policy == policy_api.DEFAULT_POLICY_BACKEND:
        default_config["llm_reasoning_effort"] = "none"
        default_config["llm_max_output_tokens"] = None
    state = PolicyServiceState(args.records, policy=args.policy, **default_config)
    server = PolicyHTTPServer((args.host, args.port), state,
                              catalog=PolicyCatalog(args.catalog_records or args.records,
                                                    default_backend=args.policy, **config))
    info = {
        "status": "listening",
        "protocol": wire.VERSION,
        "port": server.server_port,
        "latest_decision_url": f"http://{args.host}:{server.server_port}/v2/latest-decision",
        "schema_sha256": wire.fingerprint(),
        "policy": state.policy_object.descriptor().name if state.policy_object else "custom",
        "backend_kind": state.policy_object.descriptor().backend_kind if state.policy_object else "custom",
        "policy_marker": state.marker,
        "log_level": effective_level,
        "runtime_jsonschema": False,
        "game_input_sent": False,
    }
    if hasattr(state.policy_object, "actual_seed"):
        info["actual_seed"] = state.policy_object.actual_seed
    try:
        print(json.dumps(info), flush=True)
        server.serve_forever(poll_interval=.1)
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
