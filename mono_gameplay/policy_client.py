"""Strict loopback policy client; messages only, never direct game input."""

from copy import deepcopy
import re
from http.client import HTTPConnection, HTTPException
from pathlib import Path
import time
from urllib.parse import urlsplit

from . import lab_logging, loopback_http_client as http, decision_protocol_v1 as p, decision_protocol_v2 as wire
from . import policy_api, private_store


def read_policy_binding(url: str) -> dict:
    host, port = http.endpoint(url)
    path = urlsplit(url).path.rstrip("/") or "/v1/policy-binding"
    connection = HTTPConnection(host, port, timeout=2)
    try:
        connection.request("GET", path)
        with connection.getresponse() as response:
            p.require(response.status == 200, "POLICY_UNAVAILABLE", "Original policy route did not report its records.")
            value = p.loads(response.read(wire.ACK_BYTES + 1), wire.ACK_BYTES)
            p.require(isinstance(value, dict), "INVALID_RESPONSE", "Invalid policy binding.")
            return value
    except (OSError, HTTPException) as error:
        raise p.DecisionError("POLICY_UNAVAILABLE", "Original Policy Service binding is unavailable.") from error
    finally:
        connection.close()


def reopen_original_policy(url: str, records: Path, marker: dict) -> str:
    http.endpoint(url)
    p.require(urlsplit(url).path in ("", "/"), "POLICY_UNAVAILABLE", "Need the current Policy Service base URL.")
    try:
        result = http.post_json(url, "/v1/resume-policy", {"records": str(records), "marker": marker}, 3000, wire.ACK_BYTES)
    except p.DecisionError as err:
        raise p.DecisionError("POLICY_UNAVAILABLE", f"Cannot reopen the original policy journal: {err}") from err
    path = result.get("endpoint_path") if isinstance(result, dict) else None
    p.require(isinstance(path, str) and re.fullmatch(r"/v1/policies/resume_[a-f0-9]{32}", path)
              and result.get("records") == str(records) and result.get("marker") == marker,
              "POLICY_UNAVAILABLE", "Recovered endpoint does not serve the original records.")
    return url.rstrip("/") + path


def select_registered_policy(url: str, policy_id: str, *, root: Path = p.ROOT) -> tuple[str, Path, dict]:
    host, port = http.endpoint(url)
    p.require(urlsplit(url).path in ("", "/"), "strategy_endpoint", "Policy discovery needs the base service URL.")
    p.require(policy_id in (*policy_api.POLICY_NAMES, policy_api.DEFAULT_POLICY_ID),
              "INVALID_REQUEST", f"Unknown policy: {policy_id}")
    connection = HTTPConnection(host, port, timeout=5)
    try:
        connection.request("GET", f"/v1/policies/{policy_id}")
        with connection.getresponse() as response:
            raw = response.read(wire.ACK_BYTES + 1)
            selected = p.loads(raw, wire.ACK_BYTES)
            reason = selected.get("message") if isinstance(selected, dict) else None
            p.require(response.status == 200, "POLICY_UNAVAILABLE",
                      f"Cannot select policy {policy_id} (HTTP {response.status}): {reason or 'no reason supplied'}")
    except (OSError, HTTPException) as error:
        raise p.DecisionError("POLICY_UNAVAILABLE", f"Policy Service lookup failed for {policy_id}: {error}") from error
    finally:
        connection.close()
    p.require(isinstance(selected, dict), "INVALID_RESPONSE", "Invalid Policy Service selection.")
    concrete = selected.get("policy_id")
    scope = selected.get("endpoint_path")
    raw_records = selected.get("records")
    p.require(concrete in policy_api.POLICY_NAMES and policy_id in (concrete, policy_api.DEFAULT_POLICY_ID)
              and scope == f"/v1/policies/{concrete}" and isinstance(raw_records, str),
              "INVALID_RESPONSE", "Policy Service did not return the expected concrete binding.")
    records = Path(raw_records)
    marker_path = records / "v2-policy.json"
    p.require(records.is_absolute() and records.resolve() == records and records.is_relative_to(root / "local")
              and marker_path.is_file() and not marker_path.is_symlink(), "VERSION_UNSUPPORTED",
              "Selected policy records are missing or are not canonical private local records.")
    marker = private_store.read(marker_path)
    p.require(isinstance(marker, dict) and marker == selected.get("marker"),
              "VERSION_UNSUPPORTED", "Selected policy disagrees with its private records.")
    return url.rstrip("/") + scope, records, marker


class PolicyClient:
    def __init__(self, url, store, *, transport_url=None):
        http.endpoint(url)
        self.url, self.store, self.contract = url, store, None
        self.transport_url = transport_url or url

    def handshake(self):
        marker = self.store.directory / "v2-http-contract.json"
        previous = private_store.read(marker) if marker.exists() else None
        if previous is not None:
            p.require(previous["url"] == self.url and previous["hello"]["schema_sha256"] == wire.fingerprint(),
                      "VERSION_UNSUPPORTED", "Journal belongs to another endpoint or schema; preserve pending events.")
            hello = previous["hello"]
        else:
            hello = {"schema_version": wire.VERSION, "message_type": "hello", "request_id": wire.new_id("hello"),
                "versions": [wire.VERSION], "features": list(wire.FEATURES), "schema_sha256": wire.fingerprint(),
                "max_message_bytes": wire.REQUEST_BYTES}
        response = http.post_json(self.transport_url, "/v2/handshake", hello, 2000, wire.ACK_BYTES)
        wire.validate(response, "welcome")
        p.require(response["request_id"] == hello["request_id"] and response["schema_sha256"] == wire.fingerprint() and
                  set(response["features"]) == set(hello["features"]) and response["max_message_bytes"] <= hello["max_message_bytes"],
                  "VERSION_UNSUPPORTED", "Invalid v2 negotiation; no fallback is allowed.")
        self.contract = deepcopy(response)
        if previous is not None:
            p.require(response == previous["welcome"], "VERSION_UNSUPPORTED", "Server lost the original contract; no silent renegotiation.")
        else:
            self.store.artifact(marker.name, {"url": self.url, "hello": hello, "welcome": response})
        return deepcopy(response)

    def decide(self, request):
        wire.validate(request, "decision_request")
        p.require(self.contract is not None and request["contract_id"] == self.contract["contract_id"],
                  "VERSION_UNSUPPORTED", "No matching negotiated contract.")
        self.store.require_resolved()
        write_loose = lab_logging.should_write_loose_wire_files()
        if write_loose:
            self.store.artifact(request["request_id"] + ".request.json", request)
        response = http.post_json(self.transport_url, "/v2/decide", request, request["decision_budget_ms"], wire.RESPONSE_BYTES,
            evidence=(lambda value: self.store.artifact(request["request_id"] + ".wire.json", value)) if write_loose else None)
        try:
            wire.validate_response(response, request)
        except Exception as err:
            lab_logging.dump_error_json("client.decide_response", response, err, schema_kind="decision_response", request_id=request.get("request_id"))
            if isinstance(err, p.DecisionError):
                raise
            raise p.DecisionError("INVALID_RESPONSE", f"Malformed decision_response: {err}") from err
        if write_loose:
            self.store.artifact(request["request_id"] + ".response.json", response)
        return response

    def notify(self, event):
        wire.validate(event, "event")
        p.require(self.contract is not None and event["contract_id"] == self.contract["contract_id"],
                  "VERSION_UNSUPPORTED", "Event belongs to another negotiated contract.")
        if self.store.queue_message("/v2/events", event) == "acked":
            return
        last_error = None
        for delay in (0, .1, .25):
            if delay:
                time.sleep(delay)
            try:
                ack = http.post_json(self.transport_url, "/v2/events", event, 2000, wire.ACK_BYTES)
                wire.validate(ack, "ack")
                payload = event["payload"]
                expected_id = payload["receipt"]["execution_id"] if "receipt" in payload else None
                expected_revision = payload["view"]["revision"] if "receipt" in payload else None
                p.require(ack["event_id"] == event["event_id"] and ack["contract_id"] == event["contract_id"] and
                          ack["payload_sha256"] == wire.digest(payload) and ack["execution_id"] == expected_id and
                          ack["revision"] == expected_revision, "INVALID_RESPONSE", "ACK refers to another payload or execution revision.")
                self.store.ack_message(event["event_id"], ack)
                return
            except (KeyError, TypeError, ValueError, IndexError, AttributeError) as err:
                lab_logging.dump_error_json("client.notify_ack", event, err, schema_kind="event")
                raise p.DecisionError("INVALID_RESPONSE", f"Malformed event/ack structure: {err}") from err
            except p.DecisionError as error:
                from mono_probe.probe import describe_error
                describe_error(error, "v2_event_notification")
                last_error = error
                if error.code not in ("MODEL_TIMEOUT", "MODEL_ERROR"):
                    lab_logging.warning("policy_client", "event notification rejected", event_id=event.get("event_id"), code=error.code)
                    break
                lab_logging.debug("policy_client", "retrying transient event notification", event_id=event.get("event_id"), code=error.code)
        raise p.DecisionError("strategy_notification_pending", "V2 event remains pending; no next input.") from last_error

    def flush(self):
        for _, event in self.store.pending_messages():
            self.notify(event)
