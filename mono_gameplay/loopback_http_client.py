"""Bounded loopback JSON HTTP transport."""

import http.client
import ipaddress
import re
import secrets
import socket
import threading
import time
from urllib.parse import urlsplit

from . import decision_protocol_v1 as protocol, job_progress as progress
from .decision_protocol_v1 import DecisionError, require

ROUTES = {"/v1/decide", "/v1/execution-reports", "/v1/match-ends",
          "/v1/resume-policy",
          "/v2/handshake", "/v2/decide", "/v2/events"}
POLICY_SCOPE = re.compile(r"/v1/policies/[a-z][a-z0-9_]{0,63}")


def endpoint(url):
    try:
        parsed = urlsplit(url)
        address = ipaddress.ip_address(parsed.hostname or "")
        port = parsed.port or 8765
    except (ValueError, TypeError) as error:
        raise DecisionError("strategy_endpoint", "Use an explicit numeric loopback strategy endpoint.") from error
    require(parsed.scheme == "http" and address.is_loopback and parsed.username is None and parsed.password is None and
            not parsed.query and not parsed.fragment
            and (parsed.path in ("", "/") or POLICY_SCOPE.fullmatch(parsed.path)) and 1 <= port <= 65535,
            "strategy_endpoint", "This implementation only sends player-view data to numeric loopback HTTP; remote transport is not enabled.")
    return str(address), port


def check_available(url):
    host, port = endpoint(url)
    try:
        with socket.create_connection((host, port), timeout=1):
            return
    except OSError as error:
        raise DecisionError("MODEL_ERROR", "Configured loopback strategy service is not reachable; no game started.") from error


def post_json(url, route, message, budget_ms, response_limit, *, evidence=None):
    require(route in ROUTES, "strategy_route", "Unknown strategy route.")
    require(type(budget_ms) is int and 1 <= budget_ms <= 60000, "strategy_deadline", "A finite bounded HTTP budget is required.")
    host, port = endpoint(url)
    prefix = urlsplit(url).path.rstrip("/")
    require(not prefix or route.startswith("/v2/"), "strategy_route", "Scoped policies require the v2 protocol.")
    body = protocol.canonical(message)
    require(len(body) <= protocol.REQUEST_BYTES, "PAYLOAD_TOO_LARGE", "Strategy request body is too large.")
    deadline = time.monotonic() + budget_ms / 1000
    connection = http.client.HTTPConnection(host, port, timeout=min(1, budget_ms / 1000))
    timed_out = threading.Event()
    active_socket = [None]
    reply = None
    chunks = []
    complete = False

    def abort():
        timed_out.set()
        sock = active_socket[0]
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

    timer = threading.Timer(budget_ms / 1000, abort)
    timer.daemon = True
    timer.start()
    try:
        connection.connect()
        require(connection.sock is not None, "MODEL_ERROR", "Strategy connection was not established.")
        active_socket[0] = connection.sock
        connection.sock.settimeout(max(.001, deadline - time.monotonic()))
        connection.request("POST", prefix + route, body, {"Content-Type": "application/json; charset=utf-8",
            "Accept": "application/json", "Connection": "close"})
        reply = connection.getresponse()
        if not 200 <= reply.status < 300:
            code = {400: "INVALID_REQUEST", 401: "LOCAL_SAFETY_STOP", 403: "LOCAL_SAFETY_STOP",
                    409: "REQUEST_ID_CONFLICT", 413: "PAYLOAD_TOO_LARGE", 429: "RATE_LIMITED"}.get(
                        reply.status, "MODEL_ERROR" if reply.status >= 500 else "INVALID_RESPONSE")
            raise DecisionError(code, f"Strategy service returned HTTP {reply.status}; no executable decision.")
        require(reply.getheader("Content-Type", "").split(";", 1)[0].strip().lower() == "application/json",
                "INVALID_RESPONSE", "Strategy response is not JSON.")
        length = reply.getheader("Content-Length")
        if length is not None:
            require(length.isdecimal(), "INVALID_RESPONSE", "Invalid response length.")
            require(int(length) <= response_limit, "PAYLOAD_TOO_LARGE", "Strategy response exceeded its byte limit.")
        size = 0
        while True:
            if reply.isclosed():
                break
            remaining = deadline - time.monotonic()
            require(remaining > 0 and not timed_out.is_set(), "MODEL_TIMEOUT", "Strategy request exceeded its total deadline.")
            if active_socket[0] is not None:
                active_socket[0].settimeout(remaining)
            chunk = reply.read1(min(8192, response_limit + 1 - size))
            if not chunk:
                break
            size += len(chunk)
            require(size <= response_limit, "PAYLOAD_TOO_LARGE", "Strategy response exceeded its byte limit.")
            chunks.append(chunk)
        require(time.monotonic() < deadline and not timed_out.is_set(), "MODEL_TIMEOUT", "Strategy response arrived after its deadline.")
        if length is not None:
            require(size == int(length), "INVALID_RESPONSE", "Strategy response was truncated.")
        complete = True
        return protocol.loads(b"".join(chunks), response_limit)
    except (TimeoutError, socket.timeout) as error:
        raise DecisionError("MODEL_TIMEOUT", "Strategy request exceeded its deadline.") from error
    except (OSError, http.client.HTTPException) as error:
        code = "MODEL_TIMEOUT" if timed_out.is_set() else "MODEL_ERROR"
        raise DecisionError(code, "Strategy HTTP connection failed; no game action was authorized.") from error
    finally:
        timer.cancel()
        connection.close()
        timer.join(timeout=.1)
        if reply is not None:
            reply.close()
        if evidence is not None:
            evidence({"http_status": reply.status if reply is not None else None,
                      "body_hex": b"".join(chunks).hex(), "body_complete": complete,
                      "timed_out": timed_out.is_set()})


class Client:
    def __init__(self, url, store):
        endpoint(url)
        self.url, self.store = url, store

    def decide(self, request):
        protocol.validate_request(request)
        self.store.claim_request(request)
        try:
            started = time.monotonic()
            progress.emit("model_request", decision_seq=request["decision_seq"], request_id=request["request_id"],
                          budget_ms=request["decision_budget_ms"])
            response = post_json(self.url, "/v1/decide", request, request["decision_budget_ms"], protocol.RESPONSE_BYTES,
                evidence=lambda value: self.store.artifact(request["request_id"] + ".wire.json", value))
            protocol.validate_response(response, request)
            self.store.record_response(request, response)
            progress.emit("model_response", request_id=request["request_id"], status=response["status"],
                          execution_mode=response["execution_mode"], actions=len(response["actions"]),
                          duration_ms=round((time.monotonic() - started) * 1000))
            return response
        except DecisionError as error:
            from mono_probe.probe import describe_error
            describe_error(error, "strategy_http_decision")
            self.store.fail_request(request["request_id"], error.code)
            progress.emit("model_failed", request_id=request["request_id"], code=error.code, message=str(error))
            raise

    def notify(self, message):
        route = {"execution_report": "/v1/execution-reports", "match_end": "/v1/match-ends"}.get(message.get("message_type"))
        require(route is not None, "strategy_notification", "Unknown strategy notification type.")
        (protocol.validate_report if route == "/v1/execution-reports" else protocol.validate_end)(message)
        if self.store.queue_event(route, message) == "acked":
            return
        last_error = None
        for attempt, delay in enumerate((0, .25, 1), 1):
            if delay:
                time.sleep(delay)
            try:
                progress.emit("notify_start" if attempt == 1 else "notify_retry",
                              notification=message["message_type"], event_id=message["event_id"], attempt=attempt)
                ack = post_json(self.url, route, message, 2000, protocol.ACK_BYTES,
                    evidence=lambda value: self.store.artifact(message["event_id"] + "." + secrets.token_hex(8) + ".wire.json", value))
                protocol.validate(ack, "ack")
                require(ack["event_id"] == message["event_id"], "INVALID_RESPONSE", "Acknowledgment belongs to another event.")
                self.store.ack_event(message["event_id"], ack)
                progress.emit("notify_ack", notification=message["message_type"], event_id=message["event_id"],
                              status=ack["status"])
                return
            except DecisionError as error:
                from mono_probe.probe import describe_error
                describe_error(error, "strategy_notification_attempt")
                last_error = error
                progress.emit("notify_failed", notification=message["message_type"], event_id=message["event_id"],
                              attempt=attempt, code=error.code)
                if error.code in ("LOCAL_SAFETY_STOP", "INVALID_REQUEST", "REQUEST_ID_CONFLICT", "PAYLOAD_TOO_LARGE", "RATE_LIMITED"):
                    break
        raise DecisionError("strategy_notification_pending", "Notification remains in the private outbox; no next model action.") from last_error

    def flush(self):
        for _, event in self.store.pending_events():
            self.notify(event)
