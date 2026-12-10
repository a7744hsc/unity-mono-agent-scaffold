from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from mono_gameplay import (
    action_execution,
    lab_logging,
    decision_protocol_v1 as p,
    game_adapter as adapters,
    policy_client as clients,
    decision_contract_v2 as contract,
    decision_loop as loop,
    decision_protocol_v2 as wire,
    policy_service as service,
    decision_store as stores,
)


class LabLoggingAndRuntimeFastPathTests(unittest.TestCase):
    def test_rope_countdown_ticks_do_not_invalidate_state_hash_semantic_guard_or_snapshot_fingerprint(self):
        drv = loop.SyntheticDriver()
        frame1 = drv.capture()
        frame2 = deepcopy(frame1)

        # Before rope vs active ticking rope (19850ms -> 19710ms -> 0ms)
        frame1.observation["remaining_time_ms"] = None
        frame1.observation["self"]["counters"].update(rope_active=0, rope_remaining_ms=None)
        frame1.observation["state_hash"] = lab_logging.v2_state_hash(frame1.observation)

        frame2.observation["remaining_time_ms"] = 19710
        frame2.observation["self"]["counters"].update(rope_active=1, rope_remaining_ms=19710)
        frame2.observation["state_hash"] = lab_logging.v2_state_hash(frame2.observation)

        self.assertEqual(frame1.observation["state_hash"], frame2.observation["state_hash"])

        with tempfile.TemporaryDirectory() as tmp:
            st = stores.DecisionStore(Path(tmp) / "ctrl")
            adp = adapters.GameAdapter(drv, st, loop.synthetic_binding())
            adp.bind_contract("contract-rope")
            g1 = adp._guard(frame1)
            g2 = adp._guard(frame2)
            self.assertEqual(g1, g2)
            cons = contract.compare_guards(g1, g2, sample_guards=[g1], observation_refs=["obs-1", "obs-2"])
            self.assertEqual(cons["status"], "coherent")

            obs1 = adp.observe()
            obs2 = deepcopy(obs1)
            obs2["snapshot"]["state"]["observation"]["remaining_time_ms"] = 14200
            obs2["snapshot"]["state"]["observation"]["self"]["counters"].update(rope_active=1, rope_remaining_ms=14200)
            self.assertEqual(wire.snapshot_fingerprint(obs1["snapshot"]), wire.snapshot_fingerprint(obs2["snapshot"]))

    def test_runtime_loop_and_service_never_invoke_jsonschema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            journal = stores.DecisionStore(root / "controller")
            drv = loop.SyntheticDriver()
            drv.fast_coherent_double_read = True
            drv.fast_pre_execute_check = True
            drv.reuse_post_execution_observation = True

            with lab_logging.runtime_mode(level="info", skip_jsonschema=True), \
                 patch.object(wire, "_kind_validator", side_effect=AssertionError("wire._kind_validator must not be called at runtime")), \
                 patch.object(wire, "_envelope_validator", side_effect=AssertionError("wire._envelope_validator must not be called at runtime")), \
                 patch.object(contract, "_kind_validator", side_effect=AssertionError("contract._kind_validator must not be called at runtime")):
                adapter = adapters.GameAdapter(drv, journal, loop.synthetic_binding())
                state = service.PolicyServiceState(root / "service")
                srv = service.PolicyHTTPServer(("127.0.0.1", 0), state)
                worker = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01})
                worker.start()
                try:
                    url = f"http://127.0.0.1:{srv.server_port}"
                    session = loop.DecisionSession(clients.PolicyClient(url, journal), adapter, sleep=lambda _: None)
                    summary = session.run(max_decisions=20, max_seconds=20)
                    self.assertEqual(summary["status"], "completed")
                    self.assertGreater(summary["decisions"], 0)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    worker.join(timeout=3)

    def test_runtime_schema_mismatch_is_caught_dumped_to_json_with_warning_and_analyzable_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            dump_dir = Path(tmp) / "dumps"
            buf = io.StringIO()
            broken_payload = {"unexpected_schema_version": 999, "payload": None}

            with lab_logging.runtime_mode(level="info", skip_jsonschema=True), \
                 patch.object(lab_logging, "DUMP_DIR", dump_dir), \
                 patch("sys.stderr", buf):
                state = service.PolicyServiceState(Path(tmp) / "svc")
                with self.assertRaises(p.DecisionError):
                    state.handle("/v2/decide", broken_payload)

            files = list(dump_dir.glob("*.json"))
            self.assertEqual(len(files), 1)
            dumped = json.loads(files[0].read_text())
            self.assertEqual(dumped["payload"], broken_payload)
            self.assertEqual(dumped["schema_kind"], "decision_request")
            self.assertIn("WARNING", buf.getvalue())
            self.assertIn(files[0].name, buf.getvalue())

            analysis = lab_logging.analyze_dump(files[0])
            self.assertTrue(len(analysis["schema_findings"]) > 0)

    def test_three_log_levels_filter_debug_info_and_warning_strictly(self):
        for lvl, expected_present, expected_absent in (
            ("debug", ("DEBUG", "INFO", "WARNING"), ()),
            ("info", ("INFO", "WARNING"), ("DEBUG",)),
            ("warning", ("WARNING",), ("DEBUG", "INFO")),
        ):
            buf = io.StringIO()
            with lab_logging.level_scope(lvl):
                lab_logging.emit_log("debug", "s", "d_msg", stream=buf)
                lab_logging.emit_log("info", "s", "i_msg", stream=buf)
                lab_logging.emit_log("warning", "s", "w_msg", stream=buf)
            out = buf.getvalue()
            for tag in expected_present:
                self.assertIn(tag, out)
            for tag in expected_absent:
                self.assertNotIn(tag, out)

    def test_volcano_debug_readback_compares_only_isolated_confirmed_activation(self):
        for level, flag, secrets, comparison in (
            ("debug", 1, 0, "agrees_with_hint"),
            ("debug", 0, 0, "differs_from_hint"),
            ("debug", None, 0, "unknown_marker"),
            ("debug", 1, 1, "not_comparable"),
            ("info", 1, 0, None),
        ):
            with self.subTest(level=level, flag=flag, secrets=secrets), tempfile.TemporaryDirectory() as tmp:
                driver = loop.SyntheticDriver()
                before = driver.frame.observation
                before["opponent"]["secret_count"] = secrets
                volcano = next(e for e in before["entities"] if e["entity_id"] == 31)
                volcano.update(card_id="CATA_584", card_type="location", counters={"powered_up": flag})
                volcano["attributes"].update(attack=None, health=None, max_health=None, attacks_remaining=None, durability=2)
                card = next(c for c in driver.frame.catalog["cards"] if c["card_id"] == "SYN_READY_MINION")
                card.update(card_id="CATA_584", card_type="location", base_attack=None, base_health=None, base_durability=3)
                enemy = next(e for e in before["entities"] if e["entity_id"] == 2)
                enemy["attributes"]["armor"] = 2
                activation = {"kind": "activate_location", "source_entity_id": 31, "target_entity_id": None}
                driver.frame.capabilities["action_kinds"].append("activate_location")
                driver.frame = replace(driver.frame, candidates=[activation, {"kind": "end_turn"}])

                def dispatch(_action, _frame):
                    volcano["attributes"]["durability"] -= 1
                    enemy["attributes"].update(armor=0, health=enemy["attributes"]["health"] - 4)
                    return action_execution.ActionResult("client_send_path_confirmed", "OK", {})

                adapter = adapters.GameAdapter(driver, stores.DecisionStore(Path(tmp) / "controller"), loop.synthetic_binding())
                boundary = adapters.GameplaySessionBoundary(adapter)
                buf = io.StringIO()
                with lab_logging.level_scope(level), patch("sys.stderr", buf), patch.object(driver, "dispatch", dispatch):
                    snapshot = boundary.observe()["snapshot"]
                    candidate = next(c for c in snapshot["legal_actions"] if c["action"] == activation)
                    result = boundary.execute(candidate["candidate_id"], snapshot["context"])
                self.assertEqual(result["view"]["facts"]["progress"], "stable")
                if comparison is None:
                    self.assertNotIn("gameplay.volcano", buf.getvalue())
                else:
                    self.assertIn("native condition observed", buf.getvalue())
                    self.assertIn(f"comparison={comparison}", buf.getvalue())
                    if secrets:
                        self.assertIn("witness=other_enemy_targets_or_secrets", buf.getvalue())
                        self.assertNotIn("observed_hero_loss=", buf.getvalue())
                    else:
                        self.assertIn("observed_hero_loss=6", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
