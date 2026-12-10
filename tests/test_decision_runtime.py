from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from mono_gameplay import action_execution, policy_api as sp, decision_protocol_v1 as p
from mono_gameplay import game_adapter as adapters, policy_client as clients
from mono_gameplay import decision_contract_v2 as parts, decision_loop as loop
from mono_gameplay import decision_protocol_v2 as wire, policy_service as service, decision_store as stores


@contextmanager
def running_service(directory, policy=service.decide, *, catalog=None):
    state = service.PolicyServiceState(directory, policy)
    server = service.PolicyHTTPServer(("127.0.0.1", 0), state, catalog=catalog)
    worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
    worker.start()
    try:
        yield state, "http://127.0.0.1:" + str(server.server_port)
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=3)
        if worker.is_alive():
            raise RuntimeError("Owned v2 HTTP service did not stop.")


def fixture(directory, driver=None, *, observation_sink=None):
    journal = stores.DecisionStore(directory)
    adapter = adapters.GameAdapter(
        driver or loop.SyntheticDriver(),
        journal,
        loop.synthetic_binding(),
        observation_sink=observation_sink,
    )
    return journal, adapter


def ack_all(journal):
    for _, event in journal.pending_messages():
        payload = event["payload"]
        journal.ack_message(event["event_id"], {
            "schema_version": wire.VERSION, "message_type": "ack", "contract_id": event["contract_id"],
            "event_id": event["event_id"], "payload_sha256": wire.digest(payload),
            "execution_id": payload["receipt"]["execution_id"] if "receipt" in payload else None,
            "revision": payload["view"]["revision"] if "receipt" in payload else None})


class DecisionRuntimeTests(unittest.TestCase):
    def test_fire_turn_fact_uses_same_execution_spell_count_and_clears_on_turn_change(self):
        for school, delta, expected in ((1, 1, 1), (0, 1, 0), (None, 1, None), (1, 0, 0), (1, 2, None)):
            with self.subTest(school=school, delta=delta), tempfile.TemporaryDirectory() as tmp:
                driver = loop.SyntheticDriver()
                before = driver.frame.observation
                before["self"]["counters"].update(cards_played_this_turn=0, spells_played_this_game=4)
                spell = next(e for e in before["entities"] if e["entity_id"] == 42)
                spell.update(card_type="spell", counters={"is_fire_spell": school})
                spell["attributes"].update(attack=None, health=None, max_health=None, attacks_remaining=None)
                card = next(c for c in driver.frame.catalog["cards"] if c["card_id"] == spell["card_id"])
                card.update(card_type="spell", base_attack=None, base_health=None)
                cast = {"kind": "cast_spell", "source_entity_id": 42, "target_entity_id": None}
                end = {"kind": "end_turn"}
                driver.frame = replace(driver.frame, candidates=[cast, end])

                def dispatch(_action, _frame):
                    spell.update(zone="graveyard", visibility="public", position=0)
                    spell["attributes"].update(cost=None, cost_currency=None)
                    before["self"].update(hand_entity_ids=[], graveyard_entity_ids=[42])
                    before["self"]["counters"].update(cards_played_this_turn=1, spells_played_this_game=4 + delta)
                    driver.frame = replace(driver.frame, candidates=[end])
                    return action_execution.ActionResult("client_send_path_confirmed", "OK", {})

                journal, adapter = fixture(Path(tmp), driver)
                adapter.bind_contract("contract-fire")

                def result_flag(snapshot):
                    return snapshot["state"]["observation"]["self"]["counters"].get("fire_spell_played_this_turn")

                snapshot = adapter.observe()["snapshot"]
                self.assertEqual(result_flag(snapshot), 0)
                ack_all(journal)
                ref = next(c["candidate_id"] for c in snapshot["legal_actions"] if c["action"] == cast)
                with patch.object(driver, "dispatch", dispatch):
                    receipt = adapter.execute(ref, snapshot["context"], "execution-fire",
                                              decision_id="decision-fire", step_id="step-1")
                self.assertEqual(receipt["receipt"]["facts"]["submission"], "confirmed")
                after = adapter.observe()
                self.assertEqual(result_flag(after["snapshot"]), expected)
                self.assertEqual(adapter.observe_execution("execution-fire", after)["view"]["facts"]["progress"], "stable")
                self.assertEqual(result_flag(adapter.observe()["snapshot"]), expected)
                before["turn"] += 2
                before["self"]["counters"]["cards_played_this_turn"] = 0
                self.assertEqual(result_flag(adapter.observe()["snapshot"]), 0)

    def test_resume_policy_reopens_exact_journal_without_replacing_new_default(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir="local") as directory:
            root = Path(directory).resolve()
            controller = stores.DecisionStore(root / "controller")
            with running_service(root / "original", policy="random") as (original, old_url):
                welcome = clients.PolicyClient(old_url, controller).handshake()
            catalog = service.PolicyCatalog(root / "new", default_backend="warrior", seed=91)
            key, resumed = catalog.reopen(original.store.directory, original.marker)
            self.assertIs(catalog.select(key), resumed)
            self.assertEqual(resumed.store.path, original.store.path)
            self.assertEqual(resumed.marker, original.marker)
            self.assertNotEqual(catalog.select("warrior").store.path, resumed.store.path)
            with running_service(root / "new-default", policy="warrior", catalog=catalog) as (default, new_url):
                transport = clients.reopen_original_policy(new_url, original.store.directory, original.marker)
                self.assertEqual(clients.PolicyClient(old_url, controller, transport_url=transport).handshake(), welcome)
                self.assertEqual(clients.read_policy_binding(new_url)["records"], str(default.store.directory))
            with self.assertRaises(p.DecisionError):
                catalog.reopen(original.store.directory, {**original.marker, "policy_sha256": "0" * 64})

    def test_scoped_policy_catalog_keeps_contracts_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            catalog = service.PolicyCatalog(root / "local/catalog", seed=42)
            with running_service(root / "default", catalog=catalog) as (_, url):
                with urlopen(url + "/v1/policies", timeout=2) as response:
                    self.assertEqual(json.load(response)["default"], "random")
                scoped_url, _, marker = clients.select_registered_policy(url, "default", root=root)
                self.assertEqual(scoped_url, url + "/v1/policies/random")
                self.assertEqual(marker["name"], "random_policy")
                journal = stores.DecisionStore(root / "controller")
                contract = clients.PolicyClient(scoped_url, journal).handshake()
                self.assertEqual(clients.PolicyClient(scoped_url, journal).handshake(), contract)
                with self.assertRaisesRegex(p.DecisionError, "another endpoint"):
                    clients.PolicyClient(url + "/v1/policies/warrior", journal).handshake()

    def test_changing_default_does_not_rebind_a_previously_selected_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            catalog = service.PolicyCatalog(root / "local/catalog", default_backend="warrior", seed=42)
            with running_service(root / "legacy", catalog=catalog) as (_, url):
                previous, _, _ = clients.select_registered_policy(url, "default", root=root)
                journal = stores.DecisionStore(root / "controller")
                original = clients.PolicyClient(previous, journal).handshake()
                catalog.default_backend = "random"
                next_url, _, _ = clients.select_registered_policy(url, "default", root=root)
                self.assertEqual(next_url, url + "/v1/policies/random")
                self.assertEqual(clients.PolicyClient(previous, journal).handshake(), original)
    def test_expired_decision_is_not_recomputed_until_the_state_changes(self):
        class CountingPolicy(sp.PolicyBackend):
            def __init__(self):
                self.calls = 0

            def descriptor(self):
                return sp.PolicyDescriptor(
                    name="counting_expiry_policy",
                    version="counting-expiry-v1",
                    backend_kind="custom",
                    artifact_sha256="e" * 64,
                )

            def decide(self, policy_input):
                self.calls += 1
                return sp.PolicyDecision.act(
                    policy_input.legal_actions[0]["candidate_id"],
                    reason="synthetic expiry choice",
                )

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            driver = loop.SyntheticDriver()
            observation = deepcopy(driver.frame.observation)
            observation["remaining_time_ms"] = 0
            observation["self"]["counters"].update(rope_active=1, rope_remaining_ms=0)
            observation["state_hash"] = p.state_hash(observation)
            driver.frame = replace(driver.frame, observation=observation)
            journal, adapter = fixture(path / "controller", driver=driver)
            policy = CountingPolicy()
            switched = False
            sleeps = []

            def advance_after_expiry(delay):
                nonlocal switched
                sleeps.append(delay)
                if switched:
                    return
                switched = True
                terminal = deepcopy(driver.frame.observation)
                terminal.update(phase="terminal", active_side=None, remaining_time_ms=None)
                terminal["self"]["counters"].update(rope_active=0, rope_remaining_ms=None)
                terminal["state_hash"] = p.state_hash(terminal)
                driver.frame = replace(driver.frame, observation=terminal, candidates=[], outcome="loss")

            with running_service(path / "service", policy) as (_, url):
                session = loop.DecisionSession(
                    clients.PolicyClient(url, journal),
                    adapter,
                    sleep=advance_after_expiry,
                )
                summary = session.run(max_decisions=20, max_seconds=20)

            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["outcome"], "loss")
            self.assertEqual(summary["decisions"], 0)
            self.assertEqual(policy.calls, 0)
            self.assertEqual(driver.dispatches, 0)
            self.assertEqual(sleeps, [.25])

    def test_partial_state_preserves_exact_missing_reasons(self):
        pending = loop.observations.PendingObservation(
            {"client_build": "synthetic"},
            {
                "turn": 7,
                "local_current_tag": 1,
                "opponent_current_tag": 0,
                "model_state": {"name": "RUNNING"},
                "local_playstate": {"name": "PLAYING"},
                "opponent_playstate": {"name": "PLAYING"},
                "input_permitted": True,
                "choices": None,
                "turn_timer": {
                    "present": True,
                    "countdown_active": True,
                    "rope_active": True,
                    "remaining_ms": 900,
                },
            },
            "WAIT_SELF_ACTION",
            {"containers": {}},
            ["rich:strategy_visible_entity_unready"],
            "local/synthetic-partial.json",
        )
        state = adapters.GameAdapter._state(pending)
        required = next(
            row for row in state["facts"]["containers"]
            if row["name"] == "required_fields"
        )
        self.assertEqual(required["reasons"], ["rich:strategy_visible_entity_unready"])

    def test_latest_decision_reports_thinking_then_structured_generator(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingPolicy(sp.PolicyBackend):
            def descriptor(self):
                return sp.PolicyDescriptor(
                    name="blocking_debug_policy",
                    version="blocking-debug-v1",
                    backend_kind="custom",
                    artifact_sha256="0" * 64,
                )

            def decide(self, policy_input):
                started.set()
                self.assert_released = release.wait(timeout=3)
                return sp.PolicyDecision.act(
                    policy_input.legal_actions[0]["candidate_id"],
                    reason="synthetic blocking decision",
                    metadata={"generator_kind": "deterministic_rule", "route": "blocking_test"},
                )

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            journal, adapter = fixture(path / "controller")
            with running_service(path / "service", BlockingPolicy()) as (_, url):
                client = clients.PolicyClient(url, journal)
                session = loop.DecisionSession(client, adapter, sleep=lambda _: None)
                session.open()
                observed = adapter.observe()
                errors = []

                def decide():
                    try:
                        session.decide_once(observed)
                    except Exception as error:
                        errors.append(error)

                worker = threading.Thread(target=decide)
                worker.start()
                self.assertTrue(started.wait(timeout=2))
                with urlopen(url + "/v2/latest-decision", timeout=2) as response:
                    thinking = json.load(response)
                self.assertEqual(thinking["status"], "thinking")
                self.assertEqual(thinking["decision"]["snapshot_id"], observed["snapshot"]["context"]["snapshot_id"])
                self.assertIsNone(thinking["generator"])

                release.set()
                worker.join(timeout=3)
                self.assertFalse(worker.is_alive())
                self.assertEqual(errors, [])
                with urlopen(url + "/v2/latest-decision", timeout=2) as response:
                    completed = json.load(response)
                self.assertEqual(completed["status"], "completed")
                self.assertEqual(completed["generator"]["generator_kind"], "deterministic_rule")
                self.assertEqual(completed["generator"]["route"], "blocking_test")

    def test_adapter_publishes_each_existing_observation_without_an_extra_capture(self):
        published = []
        with tempfile.TemporaryDirectory() as root:
            driver = loop.SyntheticDriver()
            _, adapter = fixture(Path(root) / "controller", driver, observation_sink=published.append)
            adapter.bind_contract("contract-latest-state")
            result = adapter.observe()
        self.assertEqual(len(published), 1)
        self.assertEqual(published[0], result)
        self.assertEqual(driver.backend.captures, 3)

    def test_schema_has_no_dangling_local_references(self):
        definitions = wire.schema()["$defs"]

        def walk(value):
            if isinstance(value, dict):
                if "$ref" in value:
                    reference = value["$ref"]
                    self.assertTrue(reference.startswith("#/$defs/"))
                    self.assertIn(reference.removeprefix("#/$defs/"), definitions)
                for child in value.values():
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)
        walk(wire.schema())

    def test_real_http_handshake_decide_execute_feedback_terminal_and_identical_payload(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            journal, adapter = fixture(path / "controller")
            with running_service(path / "service") as (state, url):
                client = clients.PolicyClient(url, journal)
                session = loop.DecisionSession(client, adapter, sleep=lambda _: None)
                session.open()
                observed = adapter.observe()
                self.assertEqual(observed["result"], "decision")
                original = deepcopy(observed)
                outcome = session.decide_once(observed)
                self.assertEqual(observed, original)
                self.assertEqual(outcome["status"], "executed")
                self.assertEqual(adapter.driver.dispatches, 1)
                with urlopen(url + "/v2/latest-decision") as response:
                    latest = json.load(response)
                    etag = response.headers["ETag"]
                self.assertEqual(latest["status"], "completed")
                self.assertEqual(latest["decision"]["snapshot_id"], original["snapshot"]["context"]["snapshot_id"])
                self.assertEqual(latest["generator"]["generator_kind"], "deterministic_rule")
                self.assertEqual(latest["policy"]["name"], "warrior_rules")
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(Request(url + "/v2/latest-decision", headers={"If-None-Match": etag}))
                self.assertEqual(ctx.exception.code, 304)
                request = next(path for path in journal.directory.glob("*.request.json"))
                request_body = json.loads(request.read_bytes())
                with state.store.connect() as db:
                    row = db.execute("SELECT body FROM v2_exchanges WHERE route='/v2/decide'").fetchone()
                remote = json.loads(row[0])
                self.assertEqual(remote["payload"], original)
                self.assertEqual(request_body["payload"], original)
                summary = session.run(max_decisions=20, max_seconds=20)
                self.assertEqual(summary["status"], "completed")
                self.assertTrue(summary["game_completed"])
                self.assertEqual(journal.pending_messages(), [])
                events = adapter.read_events()["events"]
                self.assertTrue(any("receipt" in event["payload"] for event in events))
                self.assertTrue(any("outcome" in event["payload"] for event in events))
                journal.require_resolved()

    def test_contract_mismatch_no_policy_call_no_game_input(self):
        with tempfile.TemporaryDirectory() as root:
            state = service.PolicyServiceState(Path(root) / "service")
            hello = {"schema_version": wire.VERSION, "message_type": "hello", "request_id": "hello",
                     "versions": ["1.0"], "features": wire.FEATURES, "schema_sha256": wire.fingerprint(),
                     "max_message_bytes": wire.REQUEST_BYTES}
            with self.assertRaises(p.DecisionError):
                state.handle("/v2/handshake", hello)
            hello["versions"] = [wire.VERSION]
            hello["features"] = wire.FEATURES[:-1]
            with self.assertRaises(p.DecisionError):
                state.handle("/v2/handshake", hello)
            hello["features"] = wire.FEATURES
            hello["schema_sha256"] = "0" * 64
            with self.assertRaises(p.DecisionError):
                state.handle("/v2/handshake", hello)
            with self.assertRaises(p.DecisionError):
                state.handle("/v1/decide", {})

    def test_pending_ack_and_contract_survive_client_restart_without_new_game_input(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            journal, adapter = fixture(path / "controller")
            with running_service(path / "service") as (_, url):
                client = clients.PolicyClient(url, journal)
                welcome = client.handshake()
                adapter.bind_contract(welcome["contract_id"])
                adapter.observe()
                self.assertEqual(len(journal.pending_messages()), 1)
                restarted = clients.PolicyClient(url, stores.DecisionStore(path / "controller"))
                self.assertEqual(restarted.handshake(), welcome)
                restarted.flush()
                self.assertEqual(journal.pending_messages(), [])
                self.assertEqual(adapter.driver.dispatches, 0)

    def test_wrong_ack_revision_blocks_the_outbox(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            journal, adapter = fixture(path / "controller")
            with running_service(path / "service") as (_, url):
                client = clients.PolicyClient(url, journal)
                welcome = client.handshake()
                adapter.bind_contract(welcome["contract_id"])
                snapshot = adapter.observe()["snapshot"]
                client.flush()
                step = snapshot["legal_actions"][0]
                adapter.execute(step["candidate_id"], snapshot["context"], "execution",
                                decision_id="decision", step_id="step")
                # First flush the fresh observation, then deliberately corrupt the receipt ACK.
                pending = journal.pending_messages()
                client.notify(pending[0][1])
                event = journal.pending_messages()[0][1]
                wrong = {"schema_version": wire.VERSION, "message_type": "ack",
                         "contract_id": welcome["contract_id"], "event_id": event["event_id"],
                         "payload_sha256": wire.digest(event["payload"]), "execution_id": "execution", "revision": 99}
                with patch.object(clients.http, "post_json", return_value=wrong), self.assertRaises(p.DecisionError):
                    client.notify(event)
                self.assertTrue(journal.pending_messages())
                client.flush()

    def test_ordered_intents_get_fresh_candidates_instead_of_future_ids(self):
        def two_steps(request):
            response = service.decide(request)
            candidates = request["payload"]["snapshot"]["legal_actions"]
            minion = next(row for row in candidates if row["action"]["kind"] == "play_minion")
            end = next(row["action"] for row in candidates if row["action"]["kind"] == "end_turn")
            response.update(status="act", actions=[{"step_id": "first", **minion},
                {"step_id": "second", "candidate_id": None, "action": end}])
            return response
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            journal, adapter = fixture(path / "controller")
            with running_service(path / "service", two_steps) as (_, url):
                session = loop.DecisionSession(clients.PolicyClient(url, journal), adapter)
                session.open()
                result = adapter.observe()
                with patch.object(adapter, "bind_intent", wraps=adapter.bind_intent) as bind:
                    outcome = session.decide_once(result)
                self.assertEqual(outcome["status"], "executed")
                self.assertEqual(len(outcome["records"]), 2)
                self.assertEqual(adapter.driver.dispatches, 2)
                bind.assert_called_once()
                reports = [event["payload"] for event in adapter.read_events()["events"] if "steps" in event["payload"]]
                self.assertEqual(reports[-1]["status"], "executed")
                self.assertEqual([step["outcome"] for step in reports[-1]["steps"]], ["executed", "executed"])

    def test_transient_zero_dispatch_rebinds_current_intent_without_another_policy_call(self):
        decisions = []

        def two_steps(request):
            response = service.decide(request)
            candidates = request["payload"]["snapshot"]["legal_actions"]
            minion = next(row for row in candidates if row["action"]["kind"] == "play_minion")
            end = next(row["action"] for row in candidates if row["action"]["kind"] == "end_turn")
            response.update(status="act", actions=[{"step_id": "first", **minion},
                {"step_id": "second", "candidate_id": None, "action": end}])
            decisions.append((request, response))
            return response

        for scenario in ("unchanged", "preview_later", "changed", "persistent", "expired", "unknown"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as root:
                path = Path(root)
                journal, adapter = fixture(path / "controller")
                driver = adapter.driver
                native_dispatch = driver.dispatch
                attempts = []
                preview_suppressed = []

                def dispatch_execution(driver, action, frame, execution_id, *, deadline=None,
                                       suppress_mouse_preview=False):
                    preview_suppressed.append(suppress_mouse_preview)
                    return driver.dispatch(action, frame)

                def dispatch(action, frame):
                    attempts.append(action)
                    if scenario == "unknown":
                        return action_execution.ActionResult("effect_unknown", "EFFECT_UNKNOWN",
                             {"dispatch_attempt_count": 1})
                    if len(attempts) <= 2 or scenario == "persistent":
                        if scenario == "changed":
                            driver.frame = replace(driver.frame, candidates=driver.frame.candidates[:-1])
                        if scenario == "expired":
                            observation = deepcopy(driver.frame.observation)
                            observation["remaining_time_ms"] = 0
                            driver.frame = replace(driver.frame, observation=observation)
                        evidence = {"dispatch_attempt_count": 0, "transient_refusal": True}
                        if ((scenario == "unchanged" and len(attempts) == 1) or
                                (scenario == "preview_later" and len(attempts) == 2)):
                            evidence["mouse_subphase"] = {"latest": {"samples": 24}}
                        return action_execution.ActionResult("not_dispatched", "ACTION_NO_LONGER_LEGAL", evidence)
                    return native_dispatch(action, frame)

                with running_service(path / "service", two_steps) as (_, url):
                    session = loop.DecisionSession(clients.PolicyClient(url, journal), adapter, sleep=lambda _: None)
                    session.open()
                    result = adapter.observe()
                    before = len(decisions)
                    with patch.object(driver, "dispatch", side_effect=dispatch), \
                         patch.object(type(driver), "dispatch_execution", dispatch_execution, create=True), \
                         patch.object(adapter, "execute", wraps=adapter.execute) as execute:
                        if scenario in ("persistent", "unknown"):
                            with self.assertRaises(p.DecisionError) as stopped:
                                session.run() if scenario == "persistent" else session.decide_once(result)
                            self.assertEqual(stopped.exception.code,
                                             "LOCAL_SAFETY_STOP" if scenario == "persistent" else "EFFECT_UNKNOWN")
                        else:
                            outcome = session.decide_once(result)
                    self.assertEqual(len(decisions), before + 1)
                    reports = [e["payload"] for e in adapter.read_events()["events"] if "steps" in e["payload"]]
                    if scenario in ("unchanged", "preview_later"):
                        self.assertEqual(outcome["status"], "executed")
                        self.assertEqual(driver.dispatches, 2)
                        self.assertEqual(preview_suppressed, [False, scenario == "unchanged", True, False])
                        self.assertEqual(attempts[:3], [attempts[0]] * 3)
                        self.assertEqual(len({call.args[0] for call in execute.call_args_list[:3]}), 3)
                        self.assertEqual([s["outcome"] for s in reports[-1]["steps"]], ["executed", "executed"])
                        self.assertEqual(reports[-1]["steps"][0]["execution_id"],
                                         outcome["records"][2]["receipt"]["execution_id"])
                        with adapter.store.connect() as db:
                            raw = db.execute("SELECT event_json FROM game_adapter_events ORDER BY sequence").fetchall()
                        from mono_gameplay import training_dataset
                        events = [json.loads(row[0]) for row in raw]
                        receipts = {r["receipt"]["execution_id"]: r for r in reversed(outcome["records"])}
                        row, = training_dataset._decision_rows("episode-test", decisions[-1:], receipts, events, "win")
                        self.assertEqual(row["execution_records"][0]["receipt"]["execution_id"],
                                         outcome["records"][2]["receipt"]["execution_id"])
                    else:
                        self.assertEqual(driver.dispatches, 0)
                        self.assertEqual(len(attempts), 3 if scenario == "persistent" else 1)

    def test_native_input_wait_uses_fresh_signals_without_creating_execution_retries(self):
        requests = []

        def choose(request):
            requests.append(request)
            response = service.decide(request)
            candidate = next(row for row in request["payload"]["snapshot"]["legal_actions"]
                             if row["action"]["kind"] == "play_minion")
            return {**response, "status": "act", "actions": [{"step_id": "first", **candidate}]}

        class ReadinessDriver(loop.SyntheticDriver):
            def __init__(self, scenario):
                super().__init__()
                self.scenario = scenario
                self.reads = 0

            def probe_input_readiness(self, action, frame, *, timeout_s):
                self.reads += 1
                if self.scenario == "packet_changed":
                    if self.reads == 1:
                        self.frame = replace(self.frame, actor_bindings={**self.frame.actor_bindings, "options_id": 24})
                        return {"status": "changed", "reason": "options_packet_changed"}
                    self.test_packet = frame.actor_bindings["options_id"]
                    return {"status": "ready", "reason": "none"}
                if self.scenario == "native_failure":
                    return {"status": "refused", "reason": "unmapped_native_guard"}
                if self.scenario == "reconnected":
                    if self.reads == 1:
                        return {"status": "recovering", "reason": "gameplay_connection_unready"}
                    return {"status": "ready", "reason": "none"}
                if self.scenario == "candidate_gone":
                    self.frame = replace(self.frame, candidates=[
                        candidate for candidate in self.frame.candidates if candidate["kind"] != "play_minion"
                    ])
                    return {"status": "invalidated", "reason": "option_source_mismatch"}
                if self.scenario == "ready" and self.reads == 57:
                    return {"status": "ready", "reason": "none"}
                if self.scenario == "ready_after_plan" and self.reads == 125:
                    return {"status": "ready", "reason": "none"}
                if self.scenario == "stale_zero":
                    if self.reads == 2:
                        return {"status": "ready", "reason": "none", "own_main_action": True}
                    observation = {**self.frame.observation, "remaining_time_ms": 15000}
                    observation["state_hash"] = p.state_hash(observation)
                    self.frame = replace(self.frame, observation=observation)
                    return {"status": "waiting", "reason": "step_transition_pending", "own_main_action": False}
                if self.scenario in ("turn_changed", "rope_expired"):
                    observation = deepcopy(self.frame.observation)
                    if self.scenario == "turn_changed":
                        observation.update(phase="opponent_turn", active_side="opponent")
                    else:
                        observation["remaining_time_ms"] = 0
                    observation["state_hash"] = p.state_hash(observation)
                    self.frame = replace(self.frame, observation=observation,
                                         candidates=[] if self.scenario == "turn_changed" else self.frame.candidates)
                return {"status": "waiting", "reason": "response_packet_blocked", "own_main_action": True}

        for scenario in ("ready", "packet_changed", "turn_changed", "rope_expired", "stale_zero", "ready_after_plan",
                         "candidate_gone", "reconnected", "native_failure", "unresolved"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as root:
                path = Path(root)
                journal = stores.DecisionStore(path / "controller")
                driver = ReadinessDriver(scenario)
                if scenario == "stale_zero":
                    observation = {**driver.frame.observation, "remaining_time_ms": 0}
                    observation["state_hash"] = p.state_hash(observation)
                    driver.frame = replace(driver.frame, observation=observation)
                now = [0.0]
                adapter = adapters.GameAdapter(driver, journal, loop.synthetic_binding(), clock=lambda: now[0])
                with running_service(path / "service", choose) as (_, url):
                    session = loop.DecisionSession(clients.PolicyClient(url, journal), adapter,
                                                   clock=lambda: now[0],
                                                   sleep=lambda dt: now.__setitem__(0, now[0] + dt))
                    session.open()
                    result = adapter.observe()
                    prior_requests = len(requests)
                    with patch.object(adapter, "execute", wraps=adapter.execute) as execute:
                        if scenario == "unresolved":
                            with self.assertRaisesRegex(p.DecisionError, "readiness remained unresolved"):
                                session.decide_once(result)
                        elif scenario == "native_failure":
                            with self.assertRaisesRegex(p.DecisionError, "unmapped_native_guard"):
                                session.decide_once(result)
                        else:
                            outcome = session.decide_once(result)
                self.assertEqual(len(requests), prior_requests + 1)
                if scenario in ("ready", "packet_changed", "stale_zero"):
                    execute.assert_called_once()
                    self.assertEqual((outcome["status"], driver.reads, driver.dispatches),
                                     ("executed", 57 if scenario == "ready" else 2, 1))
                    if scenario == "packet_changed":
                        self.assertEqual(driver.test_packet, 24)
                    self.assertNotEqual(execute.call_args.args[1]["snapshot_id"],
                                        result["snapshot"]["context"]["snapshot_id"])
                else:
                    execute.assert_not_called()
                    self.assertEqual(driver.dispatches, 0)
                    if scenario in ("turn_changed", "rope_expired"):
                        self.assertEqual(outcome["code"], "PHASE_INTERRUPTED" if scenario == "turn_changed" else "EXPIRED")
                        self.assertLess(now[0], 1)
                    if scenario == "ready_after_plan":
                        self.assertEqual(outcome["code"], "PLAN_TIME_BUDGET")
                        self.assertGreater(now[0], 30)
                    if scenario in ("candidate_gone", "reconnected"):
                        self.assertEqual(outcome["code"], "STATE_STALE")
                        self.assertLess(now[0], 1)

    def test_interrupted_plan_reports_skipped_tail_without_dispatching_it(self):
        def two_steps(request):
            response = service.decide(request)
            candidates = request["payload"]["snapshot"]["legal_actions"]
            minion = next(row for row in candidates if row["action"]["kind"] == "play_minion")
            end = next(row["action"] for row in candidates if row["action"]["kind"] == "end_turn")
            response.update(status="act", actions=[{"step_id": "first", **minion},
                {"step_id": "second", "candidate_id": None, "action": end}])
            return response
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            journal, adapter = fixture(path / "controller")
            with running_service(path / "service", two_steps) as (_, url):
                session = loop.DecisionSession(clients.PolicyClient(url, journal), adapter)
                session.open()
                result = adapter.observe()
                with patch.object(adapter, "continuation_code", return_value="NEW_INFORMATION"):
                    outcome = session.decide_once(result)
                self.assertEqual(outcome["status"], "interrupted")
                self.assertEqual(adapter.driver.dispatches, 1)
                report = next(event["payload"] for event in adapter.read_events()["events"] if "steps" in event["payload"])
                self.assertEqual(report["code"], "NEW_INFORMATION")
                self.assertEqual(report["steps"][1]["outcome"], "skipped")
                self.assertIsNone(report["steps"][1]["execution_id"])

    def test_technical_failure_is_an_explicit_observation_result_not_empty_legal_actions_success(self):
        with tempfile.TemporaryDirectory() as root:
            journal, adapter = fixture(Path(root) / "controller")
            adapter.bind_contract("test-contract")
            with patch.object(adapter.driver, "capture", side_effect=p.DecisionError("synthetic_read_failed", "Synthetic read failure")):
                result = adapter.observe()
            self.assertEqual(result["result"], "technical_failure")
            self.assertEqual(result["error_code"], "synthetic_read_failed")
            self.assertEqual(result["snapshot"]["quality"]["legal_actions"], "unknown")
            self.assertEqual(result["snapshot"]["quality"]["adapter"], "blocked")
            self.assertEqual(adapter.driver.dispatches, 0)

    def test_partial_choice_preserves_known_playstates_and_constraints(self):
        from mono_gameplay.game_observation import PendingObservation
        from types import SimpleNamespace
        partial = PendingObservation({"client_build": "synthetic"}, {
            "turn": 12, "model_state": {"name": "RUNNING"}, "local_playstate": {"name": "PLAYING"},
            "opponent_playstate": {"name": "LOSING"}, "local_current_tag": 1, "opponent_current_tag": 0,
            "input_permitted": True, "choices": {"choice_id": 3, "choice_type_name": "GENERAL",
                "source_entity_id": 105, "count_min": 1, "count_max": 1, "candidate_entity_ids": [106, 107, 108]}},
            "WAIT_SELF_CHOICE", {}, ["rich:strategy_choice_dark_gift_unready"], "synthetic-read")
        with tempfile.TemporaryDirectory() as root:
            driver = SimpleNamespace(scope="synthetic", capture=lambda: partial)
            journal, adapter = fixture(Path(root) / "controller", driver)
            adapter.bind_contract("test-contract")
            result = adapter.observe()
            self.assertEqual(result["result"], "incomplete")
            self.assertIn({"dimension": "state", "code": "choice_dark_gift_unavailable",
                           "path": "/state", "blocks_decision": True}, result["snapshot"]["quality"]["gaps"])
            facts = result["snapshot"]["state"]["facts"]
            self.assertEqual(facts["opponent_playstate"], "LOSING")
            self.assertEqual(facts["model_state"], "RUNNING")
            self.assertEqual(facts["choice"]["candidate_entity_ids"], [106, 107, 108])
            self.assertIsNone(result["snapshot"]["state"]["outcome"])

    def test_live_boundary_calls_the_existing_actor_and_does_not_invent_complete_coverage(self):
        from types import SimpleNamespace
        frame = loop.SyntheticDriver().capture()
        main = {"readable": True, "entity_id": 91, "cached_error": {"cached_valid": True},
                "targets": {"source_count": 1, "processed": 1, "truncated": False, "rows": [
                    {"readable": True, "entity_id": 92, "cached_error": {"cached_valid": True}}]}}
        packet = {"options": {"source_count": 1, "processed": 1, "truncated": False,
            "rows": [{"option_index": 1, "type_name": "POWER", "main": main}]}}
        raw = {"status": "captured", "cleanup_confirmed": True, "main_thread_read": {"source": "synthetic"},
               "observed": {"bridge": {"snapshot": {"components": {"legal_options": {"data": {"packet": packet}}}}}}}
        native = SimpleNamespace(scope="live_normal_practice", build="synthetic", capture=lambda: frame,
            failure_recorder=SimpleNamespace(recent=["synthetic-result"]))
        native.dispatch = lambda action, current: action_execution.ActionResult("commit_confirmed", "OK", {"synthetic": True})
        backend = adapters.LiveDriver(native)
        with patch("mono_gameplay.private_store.read", return_value=raw):
            self.assertIs(backend.capture(), frame)
        bound = replace(frame, actor_bindings={"options": {}})
        self.assertIn({"code": "legal_option_unmapped"}, backend.coverage_gaps(bound))
        self.assertIn({"code": "legal_target_unmapped"}, backend.coverage_gaps(bound))
        self.assertEqual(backend.dispatch({"kind": "end_turn"}, frame).outcome, "commit_confirmed")

    def test_unbound_option_metadata_only_excludes_explicitly_invalid_options(self):
        from types import SimpleNamespace
        frame = loop.SyntheticDriver().capture()
        empty = {"source_count": 0, "processed": 0, "truncated": False, "rows": []}
        for validity in (False, True, None, "false", 0):
            unknown_source = {"readable": False, "reason": "not_in_visible_frame"}
            if validity is not None:
                unknown_source["cached_error"] = {"cached_valid": validity}
            packet = {"options": {"source_count": 1, "processed": 1, "truncated": False, "rows": [{
                "type_name": "POWER", "option_index": 7, "main": unknown_source, "subs": deepcopy(empty)}]}}
            backend = adapters.LiveDriver(SimpleNamespace(scope="synthetic", build="synthetic"))
            backend.raw = {"observed": {"bridge": {"snapshot": {"components": {
                "legal_options": {"data": {"packet": packet}}}}}}}
            bound = replace(frame, actor_bindings={"options": {}})
            before = deepcopy(backend.raw)
            gaps = backend.coverage_gaps(bound)
            with self.subTest(validity=validity):
                self.assertEqual("option_read_incomplete" in {row["code"] for row in gaps}, validity is not False)
                self.assertEqual(backend.raw, before)
            if validity is False:
                packet["options"]["rows"][0]["subs"]["rows"] = [{"readable": True, "cached_error": {"cached_valid": True}}]
                packet["options"]["rows"][0]["subs"].update(source_count=1, processed=1)
                self.assertIn({"code": "sub_options_not_supported"}, backend.coverage_gaps(bound))

    def test_unbound_target_metadata_does_not_require_hidden_identity_when_explicitly_invalid(self):
        from types import SimpleNamespace
        frame = loop.SyntheticDriver().capture()
        action = {"kind": "cast_spell", "source_entity_id": 91, "target_entity_id": 92}
        for validity in (False, True, None):
            hidden = {"readable": False, "reason": "not_in_visible_frame", "cached_error": {"cached_valid": validity}}
            main = {"readable": True, "entity_id": 91, "cached_error": {"cached_valid": True},
                "targets": {"source_count": 2, "processed": 2, "truncated": False, "rows": [
                    {"readable": True, "entity_id": 92, "cached_error": {"cached_valid": True}}, hidden]}}
            packet = {"options": {"source_count": 1, "processed": 1, "truncated": False, "rows": [{
                "option_index": 1, "type_name": "POWER", "main": main,
                "subs": {"source_count": 0, "processed": 0, "truncated": False, "rows": []}}]}}
            backend = adapters.LiveDriver(SimpleNamespace(scope="synthetic", build="synthetic"))
            backend.raw = {"observed": {"bridge": {"snapshot": {"components": {
                "legal_options": {"data": {"packet": packet}}}}}}}
            bound = replace(frame, candidates=[action], actor_bindings={"options": {p.canonical(action).decode(): 1}})
            with self.subTest(validity=validity):
                gaps = backend.coverage_gaps(bound)
                self.assertEqual("target_legality_unknown" in {row["code"] for row in gaps}, validity is not False)
                self.assertNotIn("entity_id", hidden)
                self.assertNotIn("card_id", hidden)

    def test_candidate_cannot_be_forged_and_changed_action_set_invalidates_even_same_state(self):
        with tempfile.TemporaryDirectory() as root:
            journal, adapter = fixture(Path(root) / "controller")
            adapter.bind_contract("test-contract")
            observed = adapter.observe()
            snapshot = observed["snapshot"]
            original_hash = snapshot["state"]["observation"]["state_hash"]
            forged = deepcopy(observed)
            forged["snapshot"]["legal_actions"][0]["candidate_id"] = "invented-id"
            with self.assertRaises(p.DecisionError):
                wire.validate(forged, "ObservationResult")
            ack_all(journal)
            adapter.driver.backend.frame = replace(adapter.driver.backend.frame,
                candidates=adapter.driver.backend.frame.candidates[:-1])
            candidate = snapshot["legal_actions"][0]
            record = adapter.execute(candidate["candidate_id"], snapshot["context"], "stale-execution",
                                     decision_id="decision", step_id="step")
            self.assertEqual(record["view"]["facts"]["dispatch"], "not_dispatched")
            self.assertEqual(adapter.last_frame.observation["state_hash"], original_hash)
            self.assertEqual(adapter.driver.dispatches, 0)

    def test_v2_receipt_separates_temporary_zero_dispatch_from_legality_and_unknown(self):
        cases = (
            ("not_dispatched", "ACTION_NO_LONGER_LEGAL", "source_card_not_ready", True, 0,
             "CLIENT_INPUT_NOT_READY", "not_dispatched"),
            ("not_dispatched", "ACTION_NO_LONGER_LEGAL", "options_packet_changed", False, 0,
             "ACTION_NO_LONGER_LEGAL", "not_dispatched"),
            ("effect_unknown", "EFFECT_UNKNOWN", "source_card_not_ready", False, 1,
             "EFFECT_UNKNOWN", "dispatched"),
        )
        for outcome, driver_code, reason, transient, sends, code, dispatch in cases:
            with self.subTest(reason=reason, outcome=outcome), tempfile.TemporaryDirectory() as root:
                journal, adapter = fixture(Path(root) / "controller")
                adapter.bind_contract("test-contract")
                snapshot = adapter.observe()["snapshot"]
                candidate = snapshot["legal_actions"][0]
                ack_all(journal)
                evidence = {"dispatch_attempt_count": sends, "reason": reason, "transient_refusal": transient,
                            "actor_attempts": 2, "actor_elapsed_ms": 315}
                if transient:
                    evidence["request_id"] = "0123456789abcdef0000000000000001"
                    evidence["inspect"] = {"bridge": {"latest": {"input_readiness": {
                        "failed_check": "source_card_transitioning_zones", "step_raw": 10,
                        "power_tasks_pending": False, "source_entity_id": 12,
                    }}}}
                result = action_execution.ActionResult(outcome, driver_code, evidence)
                with patch.object(adapter.driver, "dispatch", return_value=result) as dispatch_action, \
                     patch.object(adapters.lab_logging, "warning") as warn:
                    record = adapter.execute(candidate["candidate_id"], snapshot["context"], "guarded-execution",
                                             decision_id="decision", step_id="step")
                dispatch_action.assert_called_once()
                self.assertEqual(record["receipt"]["code"], code)
                self.assertEqual(record["view"]["facts"]["dispatch"], dispatch)
                self.assertEqual(record["view"]["facts"]["submission"], "not_submitted" if not sends else "unknown")
                if not sends:
                    warn.assert_called_once()
                    self.assertEqual(warn.call_args.kwargs["native_reason"], reason)
                    self.assertEqual(warn.call_args.kwargs["actor_elapsed_ms"], 315)
                    if transient:
                        self.assertEqual(warn.call_args.kwargs["native_request_id"], evidence["request_id"])
                        self.assertEqual(warn.call_args.kwargs["input_readiness_stage"], "inspect")
                        self.assertEqual(warn.call_args.kwargs["input_readiness"],
                                         evidence["inspect"]["bridge"]["latest"]["input_readiness"])
                else:
                    warn.assert_not_called()

    def test_execution_retransmission_returns_original_without_fresh_input_after_restart(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "controller"
            journal, adapter = fixture(path)
            adapter.bind_contract("test-contract")
            snapshot = adapter.observe()["snapshot"]
            candidate = snapshot["legal_actions"][0]
            ack_all(journal)
            original = adapter.execute(candidate["candidate_id"], snapshot["context"], "single-execution",
                                       decision_id="decision", step_id="step")
            duplicate = adapter.execute(candidate["candidate_id"], snapshot["context"], "single-execution",
                                        decision_id="decision", step_id="step")
            self.assertEqual(original, duplicate)
            self.assertEqual(adapter.driver.dispatches, 1)
            resumed = adapters.GameAdapter(adapter.driver, stores.DecisionStore(path), adapter.control)
            self.assertEqual(resumed.execute(candidate["candidate_id"], snapshot["context"], "single-execution",
                             decision_id="decision", step_id="step"), original)
            self.assertEqual(adapter.driver.dispatches, 1)
            with self.assertRaises(p.DecisionError):
                resumed.execute(candidate["candidate_id"], snapshot["context"], "single-execution",
                                decision_id="other-decision", step_id="step")

    def test_native_exception_remains_unknown_and_blocks_new_execution(self):
        with tempfile.TemporaryDirectory() as root:
            journal, adapter = fixture(Path(root) / "controller")
            adapter.bind_contract("test-contract")
            snapshot = adapter.observe()["snapshot"]
            candidate = snapshot["legal_actions"][0]
            ack_all(journal)
            with patch.object(adapter.driver, "dispatch", side_effect=RuntimeError("Synthetic lost native return")):
                record = adapter.execute(candidate["candidate_id"], snapshot["context"], "unknown-execution",
                                         decision_id="decision", step_id="step")
            self.assertEqual(record["view"]["facts"]["dispatch"], "unknown")
            ack_all(journal)
            with self.assertRaises(p.DecisionError) as error:
                journal.require_resolved()
            self.assertEqual(error.exception.code, "EFFECT_UNKNOWN")
            self.assertEqual(adapter.execute(candidate["candidate_id"], snapshot["context"], "unknown-execution",
                             decision_id="decision", step_id="step"), record)
            observation = adapter.observe()
            self.assertEqual(observation["snapshot"]["quality"]["adapter"], "blocked")
            self.assertIn("unknown-execution", observation["snapshot"]["control"]["unresolved_execution_ids"])

    def test_superseded_unknown_allows_reconnect_and_remains_visible_as_quarantined(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "controller"
            journal, adapter = fixture(path)
            adapter.bind_contract("test-contract")
            snapshot = adapter.observe()["snapshot"]
            candidate = snapshot["legal_actions"][0]
            ack_all(journal)
            with patch.object(adapter.driver, "dispatch", side_effect=RuntimeError("Synthetic lost native return")):
                record = adapter.execute(
                    candidate["candidate_id"],
                    snapshot["context"],
                    "superseded-execution",
                    decision_id="decision",
                    step_id="step",
                )
            journal.append_update({
                "event_id": "superseded-update",
                "execution_id": record["receipt"]["execution_id"],
                "match_id": record["receipt"]["match_id"],
                "receipt_sha256": record["view"]["receipt_sha256"],
                "revision": 1,
                "facts": {**record["view"]["facts"], "progress": "superseded"},
                "evidence_refs": ["later-turn-read"],
                "observation_refs": list(record["receipt"]["observation_refs"]),
            })
            ack_all(journal)
            journal.require_resolved()
            rebound = adapters.GameAdapter(
                adapter.driver,
                journal,
                adapter.control,
                controller_session_id="new-controller",
                connection_generation=2,
            )
            rebound.bind_contract("test-contract")
            observation = rebound.observe()
            self.assertEqual(observation["snapshot"]["quality"]["adapter"], "ready")
            self.assertEqual(
                observation["snapshot"]["control"]["quarantined_execution_ids"],
                ["superseded-execution"],
            )
            self.assertEqual(observation["snapshot"]["control"]["unresolved_execution_ids"], [])

    def test_same_journal_reconnect_revokes_old_candidates_without_adding_a_match(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "controller"
            journal, adapter = fixture(path)
            adapter.bind_contract("test-contract")
            before = adapter.observe()
            ack_all(journal)
            rebound = adapters.GameAdapter(adapter.driver, stores.DecisionStore(path), adapter.control,
                                       controller_session_id="new-controller", connection_generation=2)
            rebound.bind_contract("test-contract")
            after = rebound.observe()
            self.assertEqual(after["snapshot"]["context"]["match_id"], before["snapshot"]["context"]["match_id"])
            self.assertEqual(after["snapshot"]["context"]["connection_generation"], 2)
            self.assertEqual(adapter.observe()["result"], "technical_failure")
            old_candidate = before["snapshot"]["legal_actions"][0]
            with self.assertRaises(p.DecisionError):
                adapter.execute(old_candidate["candidate_id"], before["snapshot"]["context"], "old-connection",
                                decision_id="decision", step_id="step")

    def test_updates_are_sent_and_acknowledged_with_current_revision_without_rewriting_receipt(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            journal, adapter = fixture(path / "controller")
            with running_service(path / "service") as (_, url):
                client = clients.PolicyClient(url, journal)
                welcome = client.handshake()
                adapter.bind_contract(welcome["contract_id"])
                snapshot = adapter.observe()["snapshot"]
                client.flush()
                candidate = snapshot["legal_actions"][0]
                record = adapter.execute(candidate["candidate_id"], snapshot["context"], "one-execution",
                                         decision_id="decision", step_id="step")
                client.flush()
                original = deepcopy(record["receipt"])
                update = {"event_id": "independent-update", "execution_id": "one-execution", "match_id": original["match_id"],
                    "receipt_sha256": parts.receipt_digest(original), "revision": 1,
                    "facts": {**original["facts"], "progress": "stable"}, "evidence_refs": ["fresh-observation"],
                    "observation_refs": ["fresh-snapshot"]}
                updated = adapter.record_update(update)
                client.flush()
                self.assertEqual(updated["receipt"], original)
                self.assertEqual(updated["view"]["revision"], 1)
                with journal.connect() as db:
                    acks = [json.loads(row[0]) for row in db.execute("SELECT ack_json FROM v2_outbox WHERE ack_json IS NOT NULL")]
                self.assertTrue(any(ack["execution_id"] == "one-execution" and ack["revision"] == 1 for ack in acks))

    def test_unknown_coverage_stops_instead_of_filtering_legal_actions(self):
        with tempfile.TemporaryDirectory() as root:
            journal, adapter = fixture(Path(root) / "controller")
            frame = adapter.driver.backend.frame
            adapter.driver.backend.frame = replace(frame, actor_bindings={"unsupported_options": [
                {"code": "sub_options_not_supported", "entity_id": 91}]})
            adapter.bind_contract("test-contract")
            result = adapter.observe()
            self.assertEqual(result["result"], "incomplete")
            self.assertEqual(len(result["snapshot"]["legal_actions"]), len(frame.candidates))
            self.assertEqual(result["snapshot"]["quality"]["legal_actions"], "incomplete")
            self.assertIsNone(result["snapshot"]["context"]["decision_context_id"])
            self.assertEqual(adapter.driver.dispatches, 0)

    def test_event_cursor_survives_restart_and_refuses_future_cursor(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "controller"
            journal, adapter = fixture(path)
            adapter.bind_contract("test-contract")
            adapter.observe()
            first = adapter.read_events()
            resumed = adapters.GameAdapter(adapter.driver, stores.DecisionStore(path), adapter.control)
            resumed.bind_contract("test-contract")
            self.assertEqual(resumed.read_events(), first)
            resumed.observe()
            self.assertEqual(resumed.read_events(first["cursor"])["events"][0]["sequence"], first["cursor"] + 1)
            with self.assertRaises(p.DecisionError):
                resumed.read_events(9999)

    def test_cross_connection_context_invalid_and_identity_remains_one_match(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            journal, adapter = fixture(path / "original")
            adapter.bind_contract("test-contract")
            before = adapter.observe()
            resumed = adapters.GameAdapter(adapter.driver, stores.DecisionStore(path / "new"), adapter.control,
                                       controller_session_id="new-controller", connection_generation=2)
            resumed.bind_contract("test-contract")
            after = resumed.observe()
            self.assertEqual(before["snapshot"]["context"]["match_id"], after["snapshot"]["context"]["match_id"])
            self.assertNotEqual(before["snapshot"]["context"]["decision_fingerprint"], after["snapshot"]["context"]["decision_fingerprint"])
            ack_all(resumed.store)
            with self.assertRaises(p.DecisionError):
                resumed.execute(before["snapshot"]["legal_actions"][0]["candidate_id"], before["snapshot"]["context"],
                                "cross-connection", decision_id="decision", step_id="step")

    def test_extended_mechanisms_are_expressible_but_not_accepted_as_arbitrary_native_handlers(self):
        for kind in ("select_target", "select_option", "trade", "forge", "buy", "pass_card", "activate_ability"):
            wire.validate({"kind": kind, "interaction_id": "interaction", "source_entity_id": 91,
                "target_entity_id": None, "option_id": "option", "quantity": 1}, "GameAction")
        with self.assertRaises(p.DecisionError):
            wire.validate({"kind": "execute_script", "script": "synthetic"}, "GameAction")
        wire.validate({"kind": "play_minion", "source_entity_id": 91, "target_entity_id": 92,
            "placement": {"mode": "rightmost", "side": "opponent"}, "branch_id": "verified-branch",
            "payment": [{"currency": "corpses", "amount": 2}]}, "GameAction")
        wire.validate({"kind": "choose", "choice_id": 3, "entity_ids": [91, 92], "ordered": True}, "GameAction")

    def test_mode_states_express_shop_resources_and_ordered_interactions_without_fake_defaults(self):
        state = {"kind": "mode", "client_state": "online", "phase": "recruit", "round": 1,
                 "players": [{"player_id": 1, "team_id": None, "relation": "self",
                    "resources": [{"currency": "gold", "amount": None, "status": "unknown"},
                                  {"currency": "tavern_tier", "amount": 1, "status": "known"}],
                    "zones": [{"zone": "shop", "visibility": "public", "count": 0, "entity_ids": []},
                              {"zone": "deck", "visibility": "hidden", "count": None, "entity_ids": []}]}],
                 "entities": [], "interaction": None}
        wire.validate(state, "GameState")
        bad = deepcopy(state)
        bad["players"][0]["resources"][0]["amount"] = 0
        with self.assertRaises(p.DecisionError):
            wire.validate(bad, "GameState")
        bad = deepcopy(state)
        bad["players"][0]["zones"][1]["entity_ids"] = [91]
        with self.assertRaises(p.DecisionError):
            wire.validate(bad, "GameState")

    def test_session_waits_boundedly_for_transient_option_read_incomplete_and_fails_fast_on_unmapped(self):
        class GapScheduleDriver(loop.SyntheticDriver):
            def __init__(self, gap_batches):
                super().__init__()
                self.gap_batches = list(gap_batches)

            def coverage_gaps(self, frame):
                return list(self.gap_batches.pop(0)) if self.gap_batches else []

        # 1) Transient option_read_incomplete clears on next observe -> completes match.
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            slept = []
            drv = GapScheduleDriver([[{"code": "option_read_incomplete"}]])
            journal, adapter = fixture(path / "controller-ok", driver=drv)
            with running_service(path / "service-ok") as (_, url):
                session = loop.DecisionSession(clients.PolicyClient(url, journal), adapter, sleep=slept.append)
                summary = session.run(max_decisions=20, max_seconds=20)
                self.assertEqual(summary["status"], "completed")
                self.assertEqual(len(slept), 1)

        # 2) Persistent option_read_incomplete past bounded window still fails closed with UNSUPPORTED_ACTION.
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            slept = []
            drv = GapScheduleDriver([[{"code": "option_read_incomplete"}]] * (loop.MAX_TRANSIENT_GAP_WAITS + 5))
            journal, adapter = fixture(path / "controller-timeout", driver=drv)
            with running_service(path / "service-timeout") as (_, url):
                session = loop.DecisionSession(clients.PolicyClient(url, journal), adapter, sleep=slept.append)
                with self.assertRaises(p.DecisionError) as ctx:
                    session.run(max_decisions=20, max_seconds=20)
                self.assertEqual(ctx.exception.code, "UNSUPPORTED_ACTION")
                self.assertEqual(len(slept), loop.MAX_TRANSIENT_GAP_WAITS)

        # 3) Permanent unmapped action fails immediately with zero waits.
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            slept = []
            drv = GapScheduleDriver([[{"code": "legal_option_unmapped"}]])
            journal, adapter = fixture(path / "controller-unmapped", driver=drv)
            with running_service(path / "service-unmapped") as (_, url):
                session = loop.DecisionSession(clients.PolicyClient(url, journal), adapter, sleep=slept.append)
                with self.assertRaises(p.DecisionError) as ctx:
                    session.run(max_decisions=20, max_seconds=20)
                self.assertEqual(ctx.exception.code, "UNSUPPORTED_ACTION")
                self.assertEqual(len(slept), 0)

    def test_fast_coherent_double_read_and_fast_pre_execute_check_mint_distinct_receipt_snapshot_id(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            drv = loop.SyntheticDriver()
            drv.fast_coherent_double_read = True
            drv.fast_pre_execute_check = True
            drv.reuse_post_execution_observation = True
            journal, adapter = fixture(path / "controller-fast", driver=drv)
            with running_service(path / "service-fast") as (_, url):
                session = loop.DecisionSession(clients.PolicyClient(url, journal), adapter, sleep=lambda _: None)
                summary = session.run(max_decisions=20, max_seconds=20)
                self.assertEqual(summary["status"], "completed")
                self.assertGreater(summary["decisions"], 0)

            # Also verify STATE_STALE during fast_pre_execute_check deduplicates observation_refs cleanly
            drv2 = loop.SyntheticDriver()
            drv2.fast_coherent_double_read = True
            drv2.fast_pre_execute_check = True
            journal2, adapter2 = fixture(path / "controller-stale", driver=drv2)
            adapter2.bind_contract("test-contract")
            obs = adapter2.observe()
            ack_all(adapter2.store)
            cand = obs["snapshot"]["legal_actions"][0]
            # Mutate next frame turn so _guard differs before snapshot is replaced
            orig_cap = drv2.capture
            def shifted_cap():
                f = deepcopy(orig_cap())
                f.observation["turn"] += 1
                return f
            drv2.capture = shifted_cap
            rec = adapter2.execute(
                cand["candidate_id"], obs["snapshot"]["context"],
                "exec-stale-1", decision_id="dec-1", step_id="step-1",
            )
            self.assertEqual(rec["receipt"]["code"], "STATE_STALE")
            self.assertEqual(rec["receipt"]["facts"]["dispatch"], "not_dispatched")
            self.assertEqual(rec["receipt"]["observation_refs"], [obs["snapshot"]["context"]["snapshot_id"]])

    def test_td003_post_action_freshness_waits_for_logical_progress_before_next_policy_call_and_stops_on_timeout(self):
        base = loop.SyntheticDriver().capture()

        def make_frame(*, options_id: int, falric_hp: int, ghoul_attacks: int, ghoul_alive: bool = True,
                       mana_available: int = 1, include_coin: bool = False, include_cannoneer_option: bool = False):
            f = deepcopy(base)
            # Build hero (1), friendly ghoul (31), friendly duck (32), opponent hero (2), opponent falric (41)
            entities = []
            for eid, cid, ctype, ctrl, zone, pos, atk, hp, max_hp, cost, attacks in (
                (1, "HERO_01", "hero", "self", "hero", None, 0, 30, 30, None, 0),
                (2, "HERO_08", "hero", "opponent", "hero", None, 0, 30, 30, None, 0),
                (11, "HERO_01bp", "hero_power", "self", "hero_power", None, None, None, None, 2, 0),
                (21, "HERO_08bp", "hero_power", "opponent", "hero_power", None, None, None, None, 2, 0),
                (32, "VAC_Duck", "minion", "self", "play", 1 if ghoul_alive else 0, 1, 1, 1, 1, 0),
                (41, "RLK_Falric", "minion", "opponent", "play", 0, 2, falric_hp, 4, 2, 0),
            ):
                entities.append({
                    "entity_id": eid, "card_id": cid, "card_type": ctype, "controller": ctrl,
                    "visibility": "public", "zone": zone, "position": pos,
                    "attributes": {
                        "attack": atk, "health": hp, "max_health": max_hp,
                        "armor": 0 if ctype == "hero" else None,
                        "cost": cost, "cost_currency": "mana" if cost is not None else None,
                        "durability": None,
                        "attacks_remaining": (1 - attacks) if ctype == "minion" and ctrl == "self" else (0 if ctype in ("hero", "minion") else None),
                        "exhausted": attacks > 0 if ctype == "minion" else False,
                        "silenced": False, "dormant": False, "charges": None,
                    },
                    "keywords": [], "effects": [],
                    "counters": {"attacks_this_turn": attacks} if ctype in ("hero", "minion") else {},
                })
            if ghoul_alive:
                entities.append({
                    "entity_id": 31, "card_id": "CORE_Ghoul", "card_type": "minion", "controller": "self",
                    "visibility": "public", "zone": "play", "position": 0,
                    "attributes": {
                        "attack": 3, "health": 3, "max_health": 3, "armor": None,
                        "cost": 3, "cost_currency": "mana", "durability": None,
                        "attacks_remaining": max(0, 1 - ghoul_attacks),
                        "exhausted": ghoul_attacks > 0, "silenced": False, "dormant": False, "charges": None,
                    },
                    "keywords": [], "effects": [], "counters": {"attacks_this_turn": ghoul_attacks},
                })
            hand_ids = []
            if include_coin:
                entities.append({
                    "entity_id": 30, "card_id": "GAME_005", "card_type": "spell", "controller": "self",
                    "visibility": "self", "zone": "hand", "position": 0,
                    "attributes": {
                        "attack": None, "health": None, "max_health": None, "armor": None,
                        "cost": 0, "cost_currency": "mana", "durability": None,
                        "attacks_remaining": None, "exhausted": False, "silenced": False, "dormant": False, "charges": None,
                    },
                    "keywords": [], "effects": [], "counters": {},
                })
                hand_ids.append(30)
            entities.append({
                "entity_id": 33, "card_id": "DED_Cannoneer", "card_type": "minion", "controller": "self",
                "visibility": "self", "zone": "hand", "position": len(hand_ids),
                "attributes": {
                    "attack": 2, "health": 2, "max_health": 2, "armor": None,
                    "cost": 1, "cost_currency": "mana", "durability": None,
                    "attacks_remaining": None, "exhausted": False, "silenced": False, "dormant": False, "charges": None,
                },
                "keywords": [], "effects": [], "counters": {},
            })
            hand_ids.append(33)
            entities.sort(key=lambda r: r["entity_id"])
            obs = f.observation
            obs["entities"] = entities
            obs["self"].update(
                hero_entity_id=1, hero_power_entity_ids=[11], weapon_entity_id=None,
                board_entity_ids=[31, 32] if ghoul_alive else [32],
                hand_entity_ids=hand_ids, secret_entity_ids=[], graveyard_entity_ids=[],
            )
            obs["self"]["resources"].update(mana_available=mana_available, mana_max=3, mana_used=3 - mana_available, temporary_mana=0)
            obs["opponent"].update(
                hero_entity_id=2, hero_power_entity_ids=[21], weapon_entity_id=None,
                board_entity_ids=[41], secret_entity_ids=[], graveyard_entity_ids=[],
            )
            obs["state_hash"] = p.state_hash(obs)
            cands = [{"kind": "end_turn"}]
            if ghoul_alive and ghoul_attacks == 0:
                cands.append({"kind": "attack", "source_entity_id": 31, "target_entity_id": 41})
            cands.append({"kind": "attack", "source_entity_id": 32, "target_entity_id": 41})
            if include_coin:
                cands.append({"kind": "cast_spell", "source_entity_id": 30})
            if include_cannoneer_option:
                cands.append({"kind": "play_minion", "source_entity_id": 33, "placement": {"mode": "rightmost"}})
            catalog_cards = [
                {"card_id": e["card_id"], "name": e["card_id"], "card_type": e["card_type"], "classes": ["warrior"],
                 "tribes": [], "base_cost": e["attributes"]["cost"] or 0, "base_attack": e["attributes"]["attack"],
                 "base_health": e["attributes"]["max_health"], "base_durability": None, "keywords": [], "text": ""}
                for e in entities
            ]
            seen_cids = set()
            dedup_cards = []
            for c in catalog_cards:
                if c["card_id"] not in seen_cids:
                    seen_cids.add(c["card_id"])
                    dedup_cards.append(c)
            return loop.observations.Frame(
                observation=obs,
                catalog={"version": "synthetic", "locale": "zhCN", "cards": dedup_cards},
                candidates=cands,
                capabilities=f.capabilities,
                binding=f.binding,
                actor_bindings={"options_id": options_id},
            )

        pre_atk = make_frame(options_id=12, falric_hp=4, ghoul_attacks=0)
        stale_post_atk = make_frame(options_id=13, falric_hp=4, ghoul_attacks=0)
        # remove ghoul from candidates in stale_post_atk just like live seq13!
        stale_post_atk.candidates[:] = [c for c in stale_post_atk.candidates if c.get("source_entity_id") != 31]
        fresh_post_atk = make_frame(options_id=13, falric_hp=1, ghoul_attacks=1)
        terminal = loop.observations.PendingObservation(
            pre_atk.binding,
            {"turn": pre_atk.observation["turn"], "model_state": {"name": "COMPLETE"},
             "local_playstate": {"name": "WON"}, "opponent_playstate": {"name": "LOST"}},
            "TERMINAL_OBSERVED", {}, [], "synthetic-terminal", "win",
        )

        class ScheduledLiveDriver:
            scope = "unified_v2_constructed"
            fast_coherent_double_read = True
            fast_pre_execute_check = True
            skip_python_pre_execute_recapture = True
            reuse_post_execution_observation = True

            def __init__(self, frames):
                self.frames = list(frames)
                self.dispatched = []

            def capture(self):
                return deepcopy(self.frames.pop(0) if len(self.frames) > 1 else self.frames[0])

            def coverage_gaps(self, frame):
                return []

            def dispatch(self, action, frame):
                self.dispatched.append(action)
                return action_execution.ActionResult("client_send_path_confirmed", "OK", {"dispatch_attempt_count": 1})

        seen_falric_hps = []

        def policy_fn(request):
            obs = request["payload"]["snapshot"]["state"]["observation"]
            falric = next(e for e in obs["entities"] if e["entity_id"] == 41)
            seen_falric_hps.append(falric["attributes"]["health"])
            cands = request["payload"]["snapshot"]["legal_actions"]
            if falric["attributes"]["health"] == 4:
                pick = next(
                    (c for c in cands if c["action"] == {"kind": "attack", "source_entity_id": 31, "target_entity_id": 41}),
                    next(c for c in cands if c["action"]["kind"] == "end_turn"),
                )
            else:
                pick = next(c for c in cands if c["action"] == {"kind": "attack", "source_entity_id": 32, "target_entity_id": 41})
            return {
                "schema_version": wire.VERSION, "message_type": "decision_response",
                "request_id": request["request_id"], "contract_id": request["contract_id"],
                "decision_context_id": request["payload"]["snapshot"]["context"]["decision_context_id"],
                "decision_id": "decision-" + wire.digest(request)[:48],
                "status": "act",
                "actions": [{"step_id": "step-1", "candidate_id": pick["candidate_id"], "action": pick["action"]}],
                "wait_ms": 0, "reason": "test",
            }

        # Case 1: Stale 4-HP post-attack snapshot (even with advanced options_id=13 and double-read coherent!)
        # MUST NOT be sent to Policy; loop waits until 1-HP post-attack snapshot arrives!
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            drv = ScheduledLiveDriver([
                pre_atk, pre_atk,                 # initial observe -> decision 1 (4 HP)
                pre_atk,                          # fast_pre_execute_check
                stale_post_atk, stale_post_atk,   # first post-action observe: STALE 4 HP, ghoul attacks=0!
                fresh_post_atk, fresh_post_atk,   # re-poll observe: FRESH 1 HP, ghoul attacks=1!
                fresh_post_atk,                   # fast_pre_execute_check for Duck attack
                terminal, terminal,               # terminal win
            ])
            journal = stores.DecisionStore(path / "controller")
            adapter = adapters.GameAdapter(drv, journal, loop.synthetic_binding())
            with running_service(path / "service", policy_fn) as (_, url):
                session = loop.DecisionSession(clients.PolicyClient(url, journal), adapter, sleep=lambda _: None)
                summary = session.run(max_decisions=5, max_seconds=20)
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(seen_falric_hps, [4, 1])
            self.assertEqual(len(drv.dispatched), 2)

        # Case 2: Coin played -> options_id=13 offers 1-cost Cannoneer while mana_available is still 0 -> must wait for mana=1;
        # and if progress never arrives before deadline, must stop cleanly WITHOUT calling Policy on stale state or re-sending!
        pre_coin = make_frame(options_id=12, falric_hp=4, ghoul_attacks=1, mana_available=0, include_coin=True, include_cannoneer_option=False)
        stale_post_coin = make_frame(options_id=13, falric_hp=4, ghoul_attacks=1, mana_available=0, include_coin=False, include_cannoneer_option=True)
        policy_calls = []

        def coin_policy(request):
            obs = request["payload"]["snapshot"]["state"]["observation"]
            policy_calls.append(obs["self"]["resources"]["mana_available"])
            cands = request["payload"]["snapshot"]["legal_actions"]
            pick = next(c for c in cands if c["action"] == {"kind": "cast_spell", "source_entity_id": 30})
            return {
                "schema_version": wire.VERSION, "message_type": "decision_response",
                "request_id": request["request_id"], "contract_id": request["contract_id"],
                "decision_context_id": request["payload"]["snapshot"]["context"]["decision_context_id"],
                "decision_id": "decision-" + wire.digest(request)[:48],
                "status": "act",
                "actions": [{"step_id": "step-1", "candidate_id": pick["candidate_id"], "action": pick["action"]}],
                "wait_ms": 0, "reason": "coin",
            }

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            now = [100.0]

            def advance_clock(dt):
                now[0] += max(dt, 0.5)

            drv_timeout = ScheduledLiveDriver([
                pre_coin, pre_coin,
                pre_coin,
                stale_post_coin,  # stays stale forever until budget expires
            ])
            journal = stores.DecisionStore(path / "controller-coin")
            adapter = adapters.GameAdapter(drv_timeout, journal, loop.synthetic_binding(), clock=lambda: now[0])
            with running_service(path / "service-coin", coin_policy) as (_, url):
                session = loop.DecisionSession(
                    clients.PolicyClient(url, journal), adapter,
                    clock=lambda: now[0], sleep=advance_clock,
                )
                with self.assertRaises(p.DecisionError):
                    session.run(max_decisions=5, max_seconds=3.0)
            # Policy was ONLY called once (for pre_coin), NEVER on stale_post_coin, and Coin was ONLY dispatched once!
            self.assertEqual(policy_calls, [0])
            self.assertEqual(len(drv_timeout.dispatched), 1)

        # Case 3: Long WAIT_MULLIGAN_PROGRESS / WAIT_RESOLUTION ("wait", >10s) after client_send_path_confirmed
        # MUST NOT trigger 5s STATE_STALE — outer loop waits peacefully until opponent finishes!
        waiting_frame = adapters.observations.PendingObservation(
            binding=dict(pre_atk.binding),
            phase={"phase": "resolving", "turn": 1, "active_side": "self"},
            state_code="WAIT_MULLIGAN_PROGRESS",
            field_quality={"phase": "known"},
            missing=[],
            source="local/synthetic-wait.json",
        )
        seen_case3 = []

        def case3_policy(request):
            obs = request["payload"]["snapshot"]["state"]["observation"]
            falric = next(e for e in obs["entities"] if e["entity_id"] == 41)
            seen_case3.append(falric["attributes"]["health"])
            cands = request["payload"]["snapshot"]["legal_actions"]
            pick = next(c for c in cands if c["action"]["kind"] == "attack")
            return {
                "schema_version": wire.VERSION, "message_type": "decision_response",
                "request_id": request["request_id"], "contract_id": request["contract_id"],
                "decision_context_id": request["payload"]["snapshot"]["context"]["decision_context_id"],
                "decision_id": "decision-" + wire.digest(request)[:48],
                "status": "act",
                "actions": [{"step_id": "step-1", "candidate_id": pick["candidate_id"], "action": pick["action"]}],
                "wait_ms": 0, "reason": "wait-test",
            }

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            now3 = [200.0]

            def advance_clock3(dt):
                now3[0] += max(dt, 2.0)

            drv_wait = ScheduledLiveDriver([
                pre_atk, pre_atk,
                pre_atk,
                *([waiting_frame] * 10),  # 10 * 2.0s = 20.0s in WAIT (> 5s!)
                fresh_post_atk, fresh_post_atk,
                fresh_post_atk,
                terminal, terminal,
            ])
            journal3 = stores.DecisionStore(path / "controller-wait")
            adapter3 = adapters.GameAdapter(drv_wait, journal3, loop.synthetic_binding(), clock=lambda: now3[0])
            with running_service(path / "service-wait", case3_policy) as (_, url):
                session3 = loop.DecisionSession(
                    clients.PolicyClient(url, journal3), adapter3,
                    clock=lambda: now3[0], sleep=advance_clock3,
                )
                summary3 = session3.run(max_decisions=5, max_seconds=120.0)
            self.assertEqual(summary3["status"], "completed")
            self.assertEqual(seen_case3, [4, 1])

    def test_decision_session_caps_continuous_loading_and_probes_midmatch_disconnect_during_waits(self):
        from mono_gameplay import game_observation as observations

        base = loop.SyntheticDriver().capture()

        loading_frame = observations.PendingObservation(
            base.binding, {"phase": "loading"}, "CLIENT_LOADING",
            {"turn_and_phase": "incomplete"}, ["phase"], "synthetic:loading",
        )
        opponent_wait_frame = deepcopy(base)
        opponent_wait_frame.observation["phase"] = "opponent_turn"
        opponent_wait_frame.observation["state_hash"] = p.state_hash(opponent_wait_frame.observation)
        opponent_wait_frame = replace(opponent_wait_frame, candidates=[])

        class LoadingSpinDriver(loop.SyntheticDriver):
            fast_coherent_double_read = True
            fast_pre_execute_check = True
            reuse_post_execution_observation = True

            def capture(self):
                return loading_frame

        # 1) Continuous CLIENT_LOADING fails boundedly with PHASE_INTERRUPTED instead of spinning for 1500s.
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            now = [10.0]
            slept = []

            def advance(dt):
                slept.append(dt)
                now[0] += dt

            journal = stores.DecisionStore(path / "controller-loading-cap")
            adapter = adapters.GameAdapter(LoadingSpinDriver(), journal, loop.synthetic_binding(), clock=lambda: now[0])
            with running_service(path / "service-loading-cap") as (_, url):
                session = loop.DecisionSession(
                    clients.PolicyClient(url, journal), adapter, clock=lambda: now[0], sleep=advance,
                )
                with self.assertRaises(p.DecisionError) as ctx:
                    session.run(max_decisions=20, max_seconds=30.0)
            self.assertEqual(ctx.exception.code, "PHASE_INTERRUPTED")
            self.assertEqual(len(slept), loop.MAX_LOADING_WAITS)

        # 2) Mid-match opponent_turn disconnect surfaces CLIENT_RESTART_REQUIRED via probe_disconnect_status.
        class DisconnectingWaitDriver(LoadingSpinDriver):
            def __init__(self):
                self.probes = 0

            def capture(self):
                return opponent_wait_frame

            def probe_disconnect_status(self, *, force: bool = False):
                self.probes += 1
                if self.probes >= 2:
                    raise p.DecisionError("CLIENT_RESTART_REQUIRED", "Game server disconnected with modal dialog.")

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            slept2 = []
            drv2 = DisconnectingWaitDriver()
            journal2 = stores.DecisionStore(path / "controller-disconnect")
            adapter2 = adapters.GameAdapter(drv2, journal2, loop.synthetic_binding())
            with running_service(path / "service-disconnect") as (_, url):
                session2 = loop.DecisionSession(
                    clients.PolicyClient(url, journal2), adapter2, sleep=slept2.append,
                )
                with self.assertRaises(p.DecisionError) as ctx2:
                    session2.run(max_decisions=20, max_seconds=30.0)
            self.assertEqual(ctx2.exception.code, "CLIENT_RESTART_REQUIRED")
            self.assertGreaterEqual(drv2.probes, 2)
            self.assertLess(len(slept2), 10)

    def test_expired_fingerprint_wait_clears_when_turn_timer_resets_but_still_guards_true_expiry(self):
        from dataclasses import replace

        base = loop.SyntheticDriver().capture()
        stale_zero = deepcopy(base)
        stale_zero.observation["remaining_time_ms"] = 0
        stale_zero.observation["state_hash"] = p.state_hash(stale_zero.observation)

        recovered_none = deepcopy(base)
        recovered_none.observation["remaining_time_ms"] = None
        recovered_none.observation["state_hash"] = p.state_hash(recovered_none.observation)

        recovered_fresh_ms = deepcopy(base)
        recovered_fresh_ms.observation["remaining_time_ms"] = 15000
        recovered_fresh_ms.observation["state_hash"] = p.state_hash(recovered_fresh_ms.observation)

        terminal = deepcopy(base)
        terminal.observation.update(phase="terminal", active_side=None, remaining_time_ms=None)
        terminal.observation["state_hash"] = p.state_hash(terminal.observation)
        terminal = replace(terminal, candidates=[], outcome="win")

        class SequencedDriver(loop.SyntheticDriver):
            fast_coherent_double_read = True
            fast_pre_execute_check = True
            reuse_post_execution_observation = True

            def __init__(self, pre_frames, post_frame=None):
                self.pre_frames = list(pre_frames)
                self.post_frame = post_frame
                self.idx = 0
                self.dispatched = []

            def capture(self):
                if self.dispatched and self.post_frame is not None:
                    return deepcopy(self.post_frame)
                frame = self.pre_frames[min(self.idx, len(self.pre_frames) - 1)]
                self.idx += 1
                return deepcopy(frame)

            def dispatch(self, action, frame):
                self.dispatched.append(deepcopy(action))
                return action_execution.ActionResult("effect_confirmed", "OK", {"synthetic": True})

        # 1) Stale turn-start remaining_time_ms=0 latches expired_fingerprint, then timer resets to None or >1100ms
        #    with the SAME fingerprint: session MUST clear the latch and execute normally!
        for label, recovered in (("reset_to_none", recovered_none), ("reset_to_15000ms", recovered_fresh_ms)):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as root:
                path = Path(root)
                drv = SequencedDriver([stale_zero, stale_zero, recovered], post_frame=terminal)
                journal = stores.DecisionStore(path / "controller")
                adapter = adapters.GameAdapter(drv, journal, loop.synthetic_binding())
                with running_service(path / "service") as (_, url):
                    session = loop.DecisionSession(clients.PolicyClient(url, journal), adapter, sleep=lambda _: None)
                    summary = session.run(max_decisions=5, max_seconds=30.0)
                self.assertEqual(summary["status"], "completed")
                self.assertEqual(len(drv.dispatched), 1)

        # 2) Truly stuck remaining_time_ms=0 MUST NOT call policy or dispatch, and MUST trip LOCAL_SAFETY_STOP.
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            drv_stuck = SequencedDriver([stale_zero])
            journal = stores.DecisionStore(path / "controller-stuck")
            adapter = adapters.GameAdapter(drv_stuck, journal, loop.synthetic_binding())
            with running_service(path / "service-stuck") as (_, url):
                session = loop.DecisionSession(clients.PolicyClient(url, journal), adapter, sleep=lambda _: None)
                with self.assertRaises(p.DecisionError) as ctx:
                    session.run(max_decisions=5, max_seconds=30.0)
            self.assertEqual(ctx.exception.code, "LOCAL_SAFETY_STOP")
            self.assertEqual(drv_stuck.dispatched, [])


if __name__ == "__main__":
    unittest.main()
