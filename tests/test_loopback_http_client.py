from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from tests import v1_policy_server as mock
from mono_gameplay import loopback_http_client, private_store, decision_protocol_v1 as p
from tests.test_decision_protocol_v1 import example


@contextmanager
def server(directory, scenario="single", delay=.3):
    service = mock.Server(("127.0.0.1", 0), mock.MockState(directory, scenario, delay))
    thread = threading.Thread(target=service.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    thread.start()
    try:
        yield service, f"http://127.0.0.1:{service.server_port}"
    finally:
        service.shutdown()
        service.server_close()
        thread.join(timeout=3)
        assert not thread.is_alive()


@contextmanager
def wire_server(*, status=200, slow=None):
    stopped = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = b'{"ok":true}'
            headers = (f"HTTP/1.1 {status} Test\r\nContent-Type: application/json\r\n"
                       f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode()
            try:
                for part, label in ((headers, "header"), (body, "body")):
                    if slow == label:
                        for byte in part:
                            self.wfile.write(bytes([byte]))
                            self.wfile.flush()
                            if stopped.wait(.025):
                                return
                    else:
                        self.wfile.write(part)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

    service = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=service.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{service.server_port}"
    finally:
        stopped.set()
        service.shutdown()
        service.server_close()
        thread.join(timeout=3)


class StrategyHTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = private_store.Store(self.root / "client")

    def test_real_loopback_decide_report_ack_and_duplicates(self):
        request = example("decision-request")
        with server(self.root / "server", "sequence") as (service, url):
            client = loopback_http_client.Client(url, self.store)
            response = client.decide(request)
            p.validate_response(response, request)
            duplicate = loopback_http_client.post_json(url, "/v1/decide", request, 1000, p.RESPONSE_BYTES)
            self.assertEqual(response, duplicate)
            report = example("execution-report")
            report["decision_id"] = response["decision_id"]
            self.store.finish_request(request["request_id"])
            client.notify(report)
            client.notify(report)
            self.store.require_resolved()
            self.assertEqual(self.store.pending_events(), [])
            ack = loopback_http_client.post_json(url, "/v1/execution-reports", report, 1000, p.ACK_BYTES)
            self.assertEqual(ack["status"], "duplicate")
            changed = deepcopy(request)
            changed["decision_seq"] += 1
            with self.assertRaises(p.DecisionError):
                loopback_http_client.post_json(url, "/v1/decide", changed, 1000, p.RESPONSE_BYTES)

    def test_invalid_stale_duplicate_step_oversize_and_wrong_actions_do_not_produce_plan(self):
        for scenario in ("invalid_json", "stale", "duplicate_step", "unsupported_action", "oversized"):
            store = private_store.Store(self.root / ("client-" + scenario))
            with self.subTest(scenario=scenario), server(self.root / ("server-" + scenario), scenario) as (_, url):
                client = loopback_http_client.Client(url, store)
                with self.assertRaises(p.DecisionError):
                    client.decide(example("decision-request"))
                with store.connect() as db:
                    self.assertEqual(db.execute("SELECT state FROM requests").fetchone()[0], "failed")
                    self.assertEqual(db.execute("SELECT COUNT(*) FROM steps").fetchone()[0], 0)
                with self.assertRaises(p.DecisionError):
                    client.decide(example("decision-request"))

    def test_total_timeout_returns_before_delayed_mock_and_cannot_reuse_request(self):
        with server(self.root / "server", "timeout", .5) as (_, url):
            request = example("decision-request")
            request["decision_budget_ms"] = 100
            start = time.monotonic()
            with self.assertRaises(p.DecisionError) as error:
                loopback_http_client.Client(url, self.store).decide(request)
            self.assertEqual(error.exception.code, "MODEL_TIMEOUT")
            self.assertLess(time.monotonic() - start, .4)

    def test_total_deadline_bounds_trickling_headers_and_connection_close_body(self):
        for slow in ("header", "body"):
            with self.subTest(slow=slow), wire_server(slow=slow) as url:
                start = time.monotonic()
                with self.assertRaises(p.DecisionError) as error:
                    loopback_http_client.post_json(url, "/v1/decide", {"synthetic": True}, 100, p.RESPONSE_BYTES)
                self.assertEqual(error.exception.code, "MODEL_TIMEOUT")
                self.assertLess(time.monotonic() - start, .4)

    def test_http_status_is_classified_without_retrying_credentials_or_rate_limit(self):
        for status, code in ((400, "INVALID_REQUEST"), (401, "LOCAL_SAFETY_STOP"), (403, "LOCAL_SAFETY_STOP"),
                             (409, "REQUEST_ID_CONFLICT"), (413, "PAYLOAD_TOO_LARGE"), (429, "RATE_LIMITED"), (503, "MODEL_ERROR")):
            with self.subTest(status=status), wire_server(status=status) as url:
                with self.assertRaises(p.DecisionError) as error:
                    loopback_http_client.post_json(url, "/v1/decide", {"synthetic": True}, 1000, p.RESPONSE_BYTES)
                self.assertEqual(error.exception.code, code)

    def test_invalid_wire_response_is_preserved_privately_before_parsing(self):
        with server(self.root / "server", "invalid_json") as (_, url):
            request = example("decision-request")
            with self.assertRaises(p.DecisionError):
                loopback_http_client.Client(url, self.store).decide(request)
            path = self.store.directory / (request["request_id"] + ".wire.json")
            evidence = private_store.read(path)
            self.assertTrue(evidence["body_complete"])
            self.assertTrue(bytes.fromhex(evidence["body_hex"]))
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_pending_event_blocks_next_decision_and_flush_only_replays_notification(self):
        with server(self.root / "server", "drop_ack") as (service, url):
            client = loopback_http_client.Client(url, self.store)
            with patch.object(loopback_http_client.time, "sleep"), self.assertRaises(p.DecisionError):
                client.notify(example("execution-report"))
            self.assertEqual(len(self.store.pending_events()), 1)
            with self.assertRaises(p.DecisionError) as error:
                client.decide(example("decision-request"))
            self.assertEqual(error.exception.code, "strategy_notification_pending")
            service.state.scenario = "single"
            client.flush()
            self.assertEqual(self.store.pending_events(), [])
            with self.store.connect() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM requests").fetchone()[0], 0)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM steps").fetchone()[0], 0)

    def test_remote_urls_credentials_redirects_and_invalid_hosts_are_not_enabled(self):
        for url in ("http://example.com:8765", "http://127.0.0.1@evil.test", "file:///tmp/x",
                    "http://127.0.0.1:8765?secret=x", "http://127.0.0.1:8765/api", "https://127.0.0.1"):
            with self.subTest(url=url), self.assertRaises(p.DecisionError):
                loopback_http_client.Client(url, self.store)
        self.assertEqual(loopback_http_client.endpoint("http://[::1]:8765"), ("::1", 8765))

    def test_step_unknown_is_durable_and_not_authorized_by_new_request(self):
        request = example("decision-request")
        response = example("decision-single")
        self.store.claim_request(request)
        self.store.record_response(request, response)
        step = response["actions"][0]
        identity = self.store.claim_step(request, response, step)
        with self.assertRaises(p.DecisionError):
            self.store.claim_step(request, response, step)
        result = {**step, "outcome": "effect_unknown", "code": "EFFECT_UNKNOWN",
                  "before_observation_id": request["observation"]["observation_id"], "after_observation_id": None}
        self.store.finish_step(identity, result)
        self.store.finish_request(request["request_id"])
        reopened = private_store.Store(self.store.directory)
        with self.assertRaises(p.DecisionError) as error:
            reopened.require_resolved()
        self.assertEqual(error.exception.code, "EFFECT_UNKNOWN")

    def test_private_artifacts_are_immutable_and_links_are_refused(self):
        path = self.store.artifact("private.json", {"synthetic": True})
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            self.store.artifact("private.json", {"synthetic": False})
        linked = self.root / "linked"
        linked.symlink_to(self.store.directory, target_is_directory=True)
        with self.assertRaises(p.DecisionError):
            private_store.Store(linked)
