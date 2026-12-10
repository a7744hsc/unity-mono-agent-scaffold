from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import shutil
import threading
import unittest
from uuid import uuid4

from mono_gameplay import decision_protocol_v1 as p, decision_contract_v2 as contract
from mono_gameplay.decision_store import IDENTITY_FIELDS, DecisionStore


def receipt(**changes):
    value = json.loads((p.ROOT / "fixtures/strategy-v2-contract.synthetic.json").read_bytes())["receipt"]
    value.update(changes)
    return value


def intent(value):
    return {**{field: value[field] for field in IDENTITY_FIELDS},
            "action": {"kind": "end_turn"},
            "context": {"observation_id": "synthetic-before", "turn": 4}}


def update(value, revision=1, **facts):
    return {"event_id": "synthetic-update-" + str(revision), "execution_id": value["execution_id"],
            "match_id": value["match_id"], "receipt_sha256": contract.receipt_digest(value),
            "revision": revision, "facts": {**value["facts"], "submission": "confirmed",
                                          "progress": "awaiting_input", **facts},
            "evidence_refs": ["synthetic-submission-" + str(revision)],
            "observation_refs": ["synthetic-after-" + str(revision)]}


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.root = p.ROOT / "local" / ("strategy-v2-store-test-" + uuid4().hex)
        self.root.mkdir(mode=0o700)
        self.addCleanup(shutil.rmtree, self.root)
        self.store = DecisionStore(self.root / "records")
        self.receipt = receipt()
        self.intent = intent(self.receipt)

    def assert_code(self, code, operation, *args):
        with self.assertRaises(p.DecisionError) as raised:
            operation(*args)
        self.assertEqual(raised.exception.code, code)

    def finish(self, value=None):
        value = self.receipt if value is None else value
        self.assertTrue(self.store.claim_execution(intent(value)))
        self.store.finish_execution(value["execution_id"], value)

    def test_claim_survives_reopen_and_never_implicitly_finishes(self):
        self.assertTrue(self.store.claim_execution(self.intent))
        reopened = DecisionStore(self.store.directory)
        self.assertFalse(reopened.claim_execution(deepcopy(self.intent)))
        self.assertEqual(reopened.execution(self.receipt["execution_id"]),
                         {"intent": self.intent, "receipt": None, "updates": [], "view": None})
        self.assert_code("EFFECT_UNKNOWN", reopened.require_resolved)

    def test_find_execution_returns_none_only_for_an_absent_valid_identity(self):
        self.assertIsNone(self.store.find_execution(self.receipt["execution_id"]))
        self.assert_code("REQUEST_ID_CONFLICT", self.store.execution, self.receipt["execution_id"])
        for invalid in ("../not-an-id", None, True, 1):
            with self.subTest(invalid=invalid):
                self.assert_code("INVALID_V2_CONTRACT", self.store.find_execution, invalid)
        self.store.claim_execution(self.intent)
        self.assertEqual(self.store.find_execution(self.receipt["execution_id"]),
                         self.store.execution(self.receipt["execution_id"]))
        self.store.finish_execution(self.receipt["execution_id"], self.receipt)
        self.store.append_update(update(self.receipt))
        reopened = DecisionStore(self.store.directory)
        self.assertEqual(reopened.find_execution(self.receipt["execution_id"]),
                         self.store.execution(self.receipt["execution_id"]))

    def test_competing_controllers_claim_exactly_once(self):
        controllers = [self.store, DecisionStore(self.store.directory)]
        barrier = threading.Barrier(8)

        def claim(index):
            barrier.wait(timeout=5)
            return controllers[index % 2].claim_execution(deepcopy(self.intent))

        with ThreadPoolExecutor(max_workers=8) as workers:
            results = list(workers.map(claim, range(8)))
        self.assertEqual(results.count(True), 1)
        self.assertEqual(results.count(False), 7)
        self.assertFalse(DecisionStore(self.store.directory).claim_execution(self.intent))

    def test_competing_other_execution_claims_atomically_stop_after_first_unresolved_claim(self):
        controllers = [self.store, DecisionStore(self.store.directory)]
        barrier = threading.Barrier(8)

        def claim(index):
            controller = controllers[index % 2]
            controller.require_resolved()
            barrier.wait(timeout=5)
            other = {**self.intent, "execution_id": "execution-" + str(index), "step_id": "step-" + str(index)}
            try:
                return controller.claim_execution(other)
            except p.DecisionError as error:
                return error.code

        with ThreadPoolExecutor(max_workers=8) as workers:
            results = list(workers.map(claim, range(8)))
        self.assertEqual(results.count(True), 1)
        self.assertEqual(results.count("EFFECT_UNKNOWN"), 7)
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM v2_executions").fetchone()[0], 1)

    def test_claim_checks_current_submission_facts_but_does_not_require_an_empty_outbox(self):
        other = {**self.intent, "execution_id": "other-execution", "step_id": "other-step"}
        self.store.claim_execution(self.intent)
        self.assert_code("EFFECT_UNKNOWN", self.store.claim_execution, other)
        self.store.finish_execution(self.receipt["execution_id"], self.receipt)
        self.assert_code("EFFECT_UNKNOWN", DecisionStore(self.store.directory).claim_execution, other)
        self.store.append_update(update(self.receipt))
        self.store.queue_message("/v2/events", {"event_id": "fresh-state-event"})
        self.assertTrue(DecisionStore(self.store.directory).claim_execution(other))
        self.assertFalse(self.store.claim_execution(self.intent))
        self.assertIsNone(self.store.execution(other["execution_id"])["receipt"])
        self.assertEqual(len(self.store.pending_messages()), 1)

    def test_claim_blocks_unknown_dispatch_even_when_submission_is_known(self):
        value = receipt(facts={"dispatch": "unknown", "submission": "not_submitted",
                               "effect": "not_applicable", "progress": "unknown"})
        self.finish(value)
        other = {**self.intent, "execution_id": "other-execution", "step_id": "other-step"}
        self.assert_code("EFFECT_UNKNOWN", self.store.claim_execution, other)
        self.assertIsNone(self.store.find_execution(other["execution_id"]))
        resolved = update(value, dispatch="not_dispatched", submission="not_submitted",
                          effect="not_applicable", progress="stable")
        self.store.append_update(resolved)
        self.assertTrue(self.store.claim_execution(other))

    def test_changed_intent_or_new_execution_for_same_step_is_not_a_retry(self):
        self.store.claim_execution(self.intent)
        for field, value in (("action", {"kind": "concede"}), ("context", {"turn": 5}),
                             ("match_id", "other-match"), ("decision_id", "other-decision"),
                             ("step_id", "other-step"), ("controller_session_id", "new-controller"),
                             ("connection_generation", 2), ("context", None),
                             ("connection_generation", True)):
            with self.subTest(field=field):
                self.assert_code("REQUEST_ID_CONFLICT", self.store.claim_execution, {**self.intent, field: value})
        self.assert_code("REQUEST_ID_CONFLICT", self.store.claim_execution,
                         {key: value for key, value in self.intent.items() if key != "action"})
        retry = {**self.intent, "execution_id": "another-execution", "controller_session_id": "new-controller",
                 "connection_generation": 2}
        self.assert_code("REQUEST_ID_CONFLICT", self.store.claim_execution, retry)
        self.assertEqual(self.store.execution(self.receipt["execution_id"])["intent"], self.intent)

    def test_invalid_claims_leave_no_records(self):
        for value in ([], {}, {**self.intent, "execution_id": "../not-an-id"},
                      {**self.intent, "connection_generation": True},
                      {**self.intent, "connection_generation": 0}, {**self.intent, "action": None},
                      {**self.intent, "context": []}, {**self.intent, "context": {"nan": float("nan")}}):
            with self.subTest(value=value), self.assertRaises(p.DecisionError):
                self.store.claim_execution(value)
        self.store.require_resolved()
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM v2_executions").fetchone()[0], 0)

    def test_receipt_requires_a_claim_and_all_original_identity_fields(self):
        self.assert_code("REQUEST_ID_CONFLICT", self.store.finish_execution,
                         self.receipt["execution_id"], self.receipt)
        self.store.claim_execution(self.intent)
        for field in IDENTITY_FIELDS:
            value = 2 if field == "connection_generation" else "other-identity"
            with self.subTest(field=field):
                self.assert_code("REQUEST_ID_CONFLICT", self.store.finish_execution,
                                 self.receipt["execution_id"], {**self.receipt, field: value})
        invalid = deepcopy(self.receipt)
        invalid["facts"]["effect"] = "confirmed"
        self.assert_code("INVALID_V2_CONTRACT", self.store.finish_execution,
                         self.receipt["execution_id"], invalid)
        self.assertIsNone(self.store.execution(self.receipt["execution_id"])["receipt"])
        DecisionStore(self.store.directory).finish_execution(self.receipt["execution_id"], self.receipt)
        self.assertEqual(self.store.execution(self.receipt["execution_id"])["receipt"], self.receipt)

    def test_original_receipt_is_immutable_even_after_appended_resolution(self):
        self.finish()
        first = update(self.receipt)
        second = update(self.receipt, 2, effect="confirmed", progress="stable")
        self.store.append_update(first)
        reopened = DecisionStore(self.store.directory)
        reopened.append_update(second)
        reopened.append_update(deepcopy(first))
        reopened.finish_execution(self.receipt["execution_id"], deepcopy(self.receipt))
        stored = reopened.execution(self.receipt["execution_id"])
        self.assertEqual(stored["receipt"], self.receipt)
        self.assertEqual(stored["receipt"]["facts"]["submission"], "unknown")
        self.assertEqual(stored["updates"], [first, second])
        self.assertEqual(stored["view"], contract.execution_view(self.receipt, [first, second]))
        changed = deepcopy(self.receipt)
        changed["facts"]["submission"] = "confirmed"
        self.assert_code("REQUEST_ID_CONFLICT", reopened.finish_execution, self.receipt["execution_id"], changed)
        stored["receipt"]["facts"]["submission"] = "confirmed"
        stored["updates"].clear()
        stored["view"]["facts"]["effect"] = "unknown"
        self.assertEqual(reopened.execution(self.receipt["execution_id"])["receipt"], self.receipt)
        self.assertEqual(reopened.execution(self.receipt["execution_id"])["updates"], [first, second])

    def test_updates_require_a_receipt_and_full_contiguous_uncontradicted_stream(self):
        self.store.claim_execution(self.intent)
        self.assert_code("INVALID_V2_CONTRACT", self.store.append_update, update(self.receipt))
        self.store.finish_execution(self.receipt["execution_id"], self.receipt)
        self.assert_code("INVALID_V2_CONTRACT", self.store.append_update, update(self.receipt, 2))
        first = update(self.receipt)
        self.store.append_update(first)
        for bad in ({**update(self.receipt, 2), "receipt_sha256": "0" * 64},
                    {**update(self.receipt, 2), "match_id": "another-match"},
                    {**update(self.receipt, 2), "revision": 1},
                    update(self.receipt, 2, submission="unknown"),
                    update(self.receipt, 2, dispatch="unknown"),
                    update(self.receipt, 2, progress="unknown")):
            with self.subTest(bad=bad):
                self.assert_code("INVALID_V2_CONTRACT", self.store.append_update, bad)
        conflict = deepcopy(first)
        conflict["facts"]["progress"] = "stable"
        self.assert_code("REQUEST_ID_CONFLICT", self.store.append_update, conflict)
        self.assertEqual(self.store.execution(self.receipt["execution_id"])["updates"], [first])

    def test_event_ids_are_unique_across_executions_not_only_each_revision_stream(self):
        self.finish()
        first = update(self.receipt)
        self.store.append_update(first)
        other = receipt(execution_id="other-execution", step_id="other-step",
                        controller_session_id="other-controller", connection_generation=2)
        self.finish(other)
        collision = update(other)
        self.assert_code("REQUEST_ID_CONFLICT", self.store.append_update, collision)
        collision["event_id"] = "other-update"
        self.store.append_update(collision)
        reopened = DecisionStore(self.store.directory)
        self.assertEqual(reopened.execution(self.receipt["execution_id"])["updates"], [first])
        self.assertEqual(reopened.execution(other["execution_id"])["updates"], [collision])

    def test_unknown_dispatch_or_submission_blocks_but_unknown_effect_does_not(self):
        self.finish()
        self.assert_code("EFFECT_UNKNOWN", self.store.require_resolved)
        terminal = update(self.receipt, submission="unknown", progress="terminal")
        self.store.append_update(terminal)
        self.assert_code("EFFECT_UNKNOWN", DecisionStore(self.store.directory).require_resolved)
        resolved = update(self.receipt, 2, progress="terminal")
        self.store.append_update(resolved)
        self.store.require_resolved()
        self.assertEqual(self.store.execution(self.receipt["execution_id"])["view"]["facts"]["effect"], "unknown")
        dispatch_unknown = receipt(execution_id="dispatch-unknown", step_id="dispatch-unknown-step",
                                   facts={"dispatch": "unknown", "submission": "not_submitted",
                                          "effect": "not_applicable", "progress": "unknown"})
        self.finish(dispatch_unknown)
        self.assert_code("EFFECT_UNKNOWN", self.store.require_resolved)
        self.store.append_update({**update(dispatch_unknown, dispatch="not_dispatched",
                                          submission="not_submitted", effect="not_applicable"),
                                  "event_id": "dispatch-resolved"})
        self.store.require_resolved()

    def test_superseded_unknown_preserves_receipt_without_blocking(self):
        self.finish()
        self.assert_code("EFFECT_UNKNOWN", self.store.require_resolved)
        self.store.append_update(update(self.receipt, submission="unknown", progress="superseded"))
        reopened = DecisionStore(self.store.directory)
        reopened.require_resolved()
        view = reopened.execution(self.receipt["execution_id"])["view"]
        self.assertEqual(view["facts"]["submission"], "unknown")
        self.assertEqual(view["facts"]["progress"], "superseded")

    def test_no_dispatch_receipt_is_resolved_without_faking_an_effect(self):
        value = receipt(facts={"dispatch": "not_dispatched", "submission": "not_submitted",
                               "effect": "not_applicable", "progress": "unknown"})
        self.finish(value)
        DecisionStore(self.store.directory).require_resolved()

    def test_outbox_reopens_preserves_queued_bytes_and_requires_exact_ack_identity(self):
        message = {"event_id": "outbox-event", "execution_id": self.receipt["execution_id"],
                   "revision": 1, "message_type": "execution-update", "payload": {"synthetic": True}}
        original = deepcopy(message)
        self.assertEqual(self.store.queue_message("/v2/updates", message), "pending")
        message["payload"]["synthetic"] = False
        reopened = DecisionStore(self.store.directory)
        self.assertEqual(reopened.pending_messages(), [("/v2/updates", original)])
        self.assertEqual(reopened.queue_message("/v2/updates", deepcopy(original)), "pending")
        self.assert_code("strategy_notification_pending", reopened.require_resolved)
        ack = {"event_id": original["event_id"], "execution_id": original["execution_id"],
               "revision": original["revision"], "status": "accepted"}
        for wrong in ({**ack, "event_id": "other-event"}, {**ack, "execution_id": "other-execution"},
                      {**ack, "revision": 2}, {**ack, "revision": True},
                      {key: value for key, value in ack.items() if key != "execution_id"},
                      {key: value for key, value in ack.items() if key != "revision"}):
            with self.subTest(wrong=wrong):
                self.assert_code("REQUEST_ID_CONFLICT", reopened.ack_message, original["event_id"], wrong)
        self.assertEqual(reopened.pending_messages(), [("/v2/updates", original)])
        reopened.ack_message(original["event_id"], ack)
        reopened.ack_message(original["event_id"], deepcopy(ack))
        final = DecisionStore(self.store.directory)
        self.assertEqual(final.pending_messages(), [])
        self.assertEqual(final.queue_message("/v2/updates", original), "acked")
        final.require_resolved()
        self.assert_code("REQUEST_ID_CONFLICT", final.ack_message, original["event_id"], {**ack, "status": "duplicate"})
        self.assert_code("REQUEST_ID_CONFLICT", final.queue_message, "/v2/updates", message)
        self.assert_code("REQUEST_ID_CONFLICT", final.queue_message, "/v2/other", original)
        with final.connect() as db:
            row = db.execute("SELECT message_json FROM v2_outbox WHERE event_id=?", (original["event_id"],)).fetchone()
            self.assertEqual(row["message_json"].encode(), p.canonical(original))

    def test_outbox_order_optional_identity_and_unknown_ack(self):
        first, second = {"event_id": "first"}, {"event_id": "second", "revision": 0}
        self.assert_code("REQUEST_ID_CONFLICT", self.store.ack_message, "missing", {"event_id": "missing"})
        self.store.queue_message("/v2/first", first)
        self.store.queue_message("/v2/second", second)
        self.assertEqual(self.store.pending_messages(), [("/v2/first", first), ("/v2/second", second)])
        self.store.ack_message("first", {"event_id": "first"})
        self.assert_code("REQUEST_ID_CONFLICT", self.store.ack_message, "second", {"event_id": "second"})
        self.store.ack_message("second", {"event_id": "second", "revision": 0})
        self.store.require_resolved()

    def test_nested_v2_execution_ack_binds_contract_payload_execution_and_current_revision(self):
        changes = [update(self.receipt)]
        payload = {"receipt": self.receipt, "updates": changes,
                   "view": contract.execution_view(self.receipt, changes)}
        message = {"schema_version": "2.0", "message_type": "event", "contract_id": "synthetic-contract",
                   "event_id": "nested-execution-event", "sequence": 1, "payload": payload}
        ack = {"schema_version": "2.0", "message_type": "ack", "contract_id": message["contract_id"],
               "event_id": message["event_id"], "payload_sha256": hashlib.sha256(p.canonical(payload)).hexdigest(),
               "execution_id": self.receipt["execution_id"], "revision": 1}
        self.store.queue_message("/v2/events", message)
        reopened = DecisionStore(self.store.directory)
        for field, wrong in (("contract_id", "another-contract"), ("payload_sha256", "0" * 64),
                             ("execution_id", "another-execution"), ("revision", 0), ("revision", True)):
            with self.subTest(field=field, wrong=wrong):
                self.assert_code("REQUEST_ID_CONFLICT", reopened.ack_message,
                                 message["event_id"], {**ack, field: wrong})
        for field in ("contract_id", "payload_sha256", "execution_id", "revision"):
            with self.subTest(missing=field):
                self.assert_code("REQUEST_ID_CONFLICT", reopened.ack_message, message["event_id"],
                                 {key: value for key, value in ack.items() if key != field})
        self.assertEqual(reopened.pending_messages(), [("/v2/events", message)])
        reopened.ack_message(message["event_id"], ack)
        final = DecisionStore(self.store.directory)
        final.ack_message(message["event_id"], deepcopy(ack))
        self.assertEqual(final.pending_messages(), [])
        self.assertEqual(final.queue_message("/v2/events", deepcopy(message)), "acked")
        with final.connect() as db:
            row = db.execute("SELECT message_json,ack_json FROM v2_outbox WHERE event_id=?",
                             (message["event_id"],)).fetchone()
            self.assertEqual(row["message_json"].encode(), p.canonical(message))
            self.assertEqual(row["ack_json"].encode(), p.canonical(ack))

    def test_nested_execution_ack_rejects_an_inconsistent_view_even_with_a_matching_payload_hash(self):
        payload = {"receipt": self.receipt, "updates": [], "view": contract.execution_view(self.receipt, [])}
        payload["view"]["revision"] = 1
        message = {"schema_version": "2.0", "message_type": "event", "contract_id": "synthetic-contract",
                   "event_id": "inconsistent-view-event", "sequence": 1, "payload": payload}
        ack = {"event_id": message["event_id"], "contract_id": message["contract_id"],
               "payload_sha256": hashlib.sha256(p.canonical(payload)).hexdigest(),
               "execution_id": self.receipt["execution_id"], "revision": 1}
        self.store.queue_message("/v2/events", message)
        self.assert_code("INVALID_V2_CONTRACT", self.store.ack_message, message["event_id"], ack)
        self.assertEqual(len(self.store.pending_messages()), 1)

    def test_non_execution_v2_event_ack_still_binds_contract_and_payload_hash(self):
        payload = {"match_id": "synthetic-match", "outcome": "win", "observation_ref": "synthetic-terminal"}
        message = {"schema_version": "2.0", "message_type": "event", "contract_id": "synthetic-contract",
                   "event_id": "terminal-event", "sequence": 1, "payload": payload}
        ack = {"event_id": message["event_id"], "contract_id": message["contract_id"],
               "payload_sha256": hashlib.sha256(p.canonical(payload)).hexdigest(),
               "execution_id": None, "revision": None}
        self.store.queue_message("/v2/events", message)
        self.assert_code("REQUEST_ID_CONFLICT", self.store.ack_message, message["event_id"],
                         {**ack, "payload_sha256": "0" * 64})
        self.assert_code("REQUEST_ID_CONFLICT", self.store.ack_message, message["event_id"],
                         {**ack, "execution_id": "synthetic-execution", "revision": 0})
        self.store.ack_message(message["event_id"], ack)
        self.store.ack_message(message["event_id"], deepcopy(ack))
        self.assertEqual(self.store.pending_messages(), [])

    def test_exchange_cache_is_durable_body_bound_route_scoped_and_immutable(self):
        body = {"request_id": "synthetic-request", "context": {"turn": 4}}
        identity = {"request_id": "synthetic-request"}
        response = {"decision_id": "synthetic-decision", "steps": [{"kind": "end_turn"}]}
        self.assertIsNone(self.store.lookup_exchange("/v2/decide", identity, body))
        self.store.save_exchange("/v2/decide", identity, body, response)
        self.store.save_exchange("/v2/decide", identity, deepcopy(body), deepcopy(response))
        reopened = DecisionStore(self.store.directory)
        self.assertEqual(reopened.lookup_exchange("/v2/decide", identity, body), response)
        result = reopened.lookup_exchange("/v2/decide", identity, body)
        result["steps"].clear()
        self.assertEqual(reopened.lookup_exchange("/v2/decide", identity, body), response)
        self.assert_code("REQUEST_ID_CONFLICT", reopened.lookup_exchange, "/v2/decide", identity, {**body, "context": {}})
        self.assert_code("REQUEST_ID_CONFLICT", reopened.save_exchange, "/v2/decide", identity, {}, response)
        self.assert_code("REQUEST_ID_CONFLICT", reopened.save_exchange, "/v2/decide", identity, body, {})
        self.assertIsNone(reopened.lookup_exchange("/v2/other", identity, body))
        reopened.save_exchange("/v2/other", identity, body, {})
        self.assertEqual(reopened.lookup_exchange("/v2/other", identity, body), {})
        reopened.require_resolved()

    def test_exchange_raw_bytes_are_not_reparsed_or_normalized(self):
        body = b'{ "request_id": "raw" }\n'
        self.store.save_exchange("/v2/decide", "raw", body, {"ok": True})
        reopened = DecisionStore(self.store.directory)
        self.assertEqual(reopened.lookup_exchange("/v2/decide", "raw", body), {"ok": True})
        self.assert_code("REQUEST_ID_CONFLICT", reopened.lookup_exchange,
                         "/v2/decide", "raw", b'{"request_id":"raw"}')

    def test_v1_tables_are_untouched_and_database_remains_private(self):
        with self.store.connect() as db:
            db.execute("INSERT INTO events VALUES(?,?,?,?,?,?)",
                       ("legacy-event", "legacy-controller", "legacy-match", "digest", "/v1/events", "pending"))
            before = list(map(tuple, db.execute("SELECT * FROM events")))
        self.finish()
        self.store.append_update(update(self.receipt))
        DecisionStore(self.store.directory).require_resolved()
        with self.store.connect() as db:
            self.assertEqual(list(map(tuple, db.execute("SELECT * FROM events"))), before)
            self.assertEqual(db.execute("PRAGMA temp_store").fetchone()[0], 2)
            self.assertEqual(db.execute("PRAGMA synchronous").fetchone()[0], 2)
            for table in ("requests", "steps"):
                self.assertEqual(db.execute("SELECT COUNT(*) FROM " + table).fetchone()[0], 0)
        self.assertEqual(self.store.directory.stat().st_mode & 0o777, 0o700)
        self.assertEqual(self.store.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual({path.name for path in self.store.directory.iterdir()}, {"strategy.sqlite"})

    def test_unsafe_database_or_directory_is_rejected_without_writing(self):
        public = self.root / "public"
        public.mkdir(mode=0o755)
        public.chmod(0o755)
        # Normal 0o755 owned directories are allowed on single-user macOS
        self.assertIsNotNone(DecisionStore(public))
        linked = self.root / "linked"
        linked.mkdir(mode=0o700)
        (linked / "strategy.sqlite").symlink_to(self.store.path)
        self.assert_code("private_store_privacy", DecisionStore, linked)
        directory_link = self.root / "directory-link"
        directory_link.symlink_to(self.store.directory, target_is_directory=True)
        self.assert_code("private_store_privacy", DecisionStore, directory_link)


if __name__ == "__main__":
    unittest.main()
