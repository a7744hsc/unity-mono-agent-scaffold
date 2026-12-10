from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mono_gameplay import private_store
from mono_probe import error_log
from mono_probe.probe import describe_error
from mono_probe.process import ProbeError


def _write_and_record(path: Path, value: dict) -> None:
    private_store.write(path, value)
    error_log.record_result(path, value)


class ProbeErrorLogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        mock = patch.object(error_log, "LOCAL", self.root / "probe-errors")
        mock.start()
        self.addCleanup(mock.stop)
        self.token = error_log.CONTEXT.set({})
        self.addCleanup(error_log.CONTEXT.reset, self.token)

    def events(self):
        return [json.loads(path.read_text()) for path in sorted(error_log.LOCAL.glob("*/*.json"))]

    def test_shared_exception_description_keeps_traceback_and_original_error(self):
        try:
            raise ProbeError("synthetic_field_mismatch", "synthetic field failure")
        except ProbeError as error:
            description = describe_error(error, "snapshot_capture")
        event = self.events()[0]
        self.assertEqual(description["code"], "synthetic_field_mismatch")
        self.assertIn("raise ProbeError", event["exception"]["traceback"])
        self.assertEqual(event["stage"], "snapshot_capture")
        self.assertFalse(event["fresh_probe_performed"])

    def test_shared_writer_preserves_unknowns_original_result_hash_and_cleanup(self):
        value = {"target": {"pid": 7}, "expected_epoch": "a" * 64, "status": "visible_subset_captured",
                 "snapshot": {"hero": {"armor": None}, "unknown": ["local_armor_tag_missing"]},
                 "cleanup": {"agent_unload": "unconfirmed", "errors": [{"code": "unload_timeout"}]}}
        original = deepcopy(value)
        path = self.root / "result.json"
        _write_and_record(path, value)
        self.assertEqual(value, original)
        self.assertEqual(json.loads(path.read_text()), original)
        event = self.events()[0]
        self.assertEqual(event["evidence"]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(event["context"]["expected_epoch"], "a" * 64)
        self.assertEqual(event["context"]["target"], {"pid": 7})
        self.assertTrue(any(f["category"] == "data_gap" for f in event["findings"]))
        self.assertTrue(any(f["category"] == "cleanup_error" for f in event["findings"]))
        self.assertIsNone(value["snapshot"]["hero"]["armor"])
        for file in error_log.LOCAL.glob("*/*.json"):
            self.assertEqual(file.stat().st_mode & 0o777, 0o600)
            self.assertEqual(file.parent.stat().st_mode & 0o777, 0o700)

    def test_hidden_and_inapplicable_nulls_are_not_fabricated_probe_errors(self):
        value = {"opponent_hand": None, "weapon": None, "current_choice": None}
        self.assertEqual(error_log.findings(value), [])
        self.assertEqual(error_log.findings({"state": "captured", "snapshot": value}), [])

    def test_readable_board_missing_stats_are_logged_without_guessing_zero(self):
        card = {"readable": True, "entity_id": 42, "card_id": "SYNTHETIC_01",
                "card_type_raw": 4, "stats_definition_consistent": True, "attack_tag": None,
                "health_tag": 3, "damage_tag": None, "armor_tag": None}
        issues = {f["code"]: f for f in error_log.findings(card)}
        self.assertEqual(issues["attack_tag_unavailable"]["category"], "data_gap")
        self.assertEqual(issues["damage_tag_absent_semantics_unverified"]["category"], "raw_tag_absent")
        self.assertIsNone(card["attack_tag"])
        self.assertIsNone(card["damage_tag"])
        location = {**card, "card_type_raw": 39}
        self.assertFalse(any(f["code"] == "attack_tag_unavailable" for f in error_log.findings(location)))

    def test_non_gameplay_absence_and_known_profile_gaps_remain_distinct(self):
        value = {"scene": {"current_raw": 3}, "active_model": None,
                 "reason": "not_loaded_gameplay", "unknown": ["local_hand_unavailable",
                     "input_permission_not_checked", "card_id_unavailable"]}
        findings = {f["code"]: f for f in error_log.findings(value)}
        self.assertEqual(findings["local_hand_unavailable"]["category"], "expected_absence")
        self.assertEqual(findings["input_permission_not_checked"]["category"], "capability_gap")
        self.assertEqual(findings["card_id_unavailable"]["category"], "data_gap")

    def test_unverified_running_state_does_not_make_missing_fields_expected(self):
        issues = error_log.findings({"scene": {"current_raw": 4}, "active_model": None,
                                    "unknown": ["state_tag_not_read_or_missing"]})
        self.assertEqual(issues[0]["category"], "data_gap")

    def test_transient_and_unsupported_rows_are_logged_even_when_result_status_is_success(self):
        value = {"status": "visible_subset_captured", "snapshot": {
            "cards": [{"readable": False, "reason": "card_actor_not_shown_or_ready"},
                      {"readable": False, "reason": "not_in_visible_frame"}],
            "complete_within_hand_zone": False}}
        categories = {f["category"] for f in error_log.findings(value)}
        self.assertTrue({"transient", "capability_gap", "incomplete"} <= categories)

    def test_native_managed_errors_and_safety_refusals_are_not_equivalent(self):
        for value, category in (({"native": {"error": 9}}, "native_error"),
                                ({"bridge": {"state": "unknown", "reason": "post_dispatch_timeout"}}, "managed_failure"),
                                ({"bridge": {"state": "rejected", "reason": "spectator_not_supported"}}, "safety_refusal")):
            with self.subTest(category=category):
                self.assertEqual(error_log.findings(value)[0]["category"], category)

    def test_unknown_action_and_unconfirmed_process_are_logged_without_an_exception(self):
        issues = error_log.findings({"status": "cleanup_or_process_unconfirmed", "original_process_alive": None,
                                    "lease_outcome": "unknown", "error": None})
        self.assertEqual({issue["category"] for issue in issues}, {"lifetime_unconfirmed", "action_unknown"})

    def test_attempt_placeholders_and_normal_empty_results_do_not_log_errors(self):
        _write_and_record(self.root / "attempt.json", {"status": "blocked"})
        _write_and_record(self.root / "result.json", {"status": "captured", "hand": [], "weapon": None})
        self.assertEqual(self.events(), [])

    def test_logging_failure_after_result_write_is_explicit_and_never_undoes_original(self):
        path = self.root / "result.json"
        value = {"error": {"code": "synthetic_error"}}
        with patch.object(error_log, "emit", side_effect=OSError("synthetic disk full")), \
                redirect_stderr(io.StringIO()) as stderr, self.assertRaises(ProbeError) as raised:
            _write_and_record(path, value)
        self.assertEqual(raised.exception.code, "probe_error_log_write_failed")
        self.assertEqual(json.loads(path.read_text()), value)
        self.assertIn("probe_error_log_write_failed", stderr.getvalue())

    def test_logging_failure_does_not_replace_original_exception(self):
        with patch.object(error_log, "emit", side_effect=OSError("synthetic disk full")), redirect_stderr(io.StringIO()):
            description = describe_error(ValueError("original failure"), "capture")
        self.assertEqual(description["type"], "ValueError")
        self.assertEqual(description["message"], "original failure")
        self.assertEqual(description["error_log_failure"]["code"], "probe_error_log_write_failed")

    def test_return_only_legacy_probe_records_cleanup_without_another_attachment(self):
        report = {"status": "blocked", "target": {"pid": 7},
                  "cleanup": {"session_detach": "unconfirmed"}}
        self.assertIsNone(error_log.record_report(report))
        event = self.events()[0]
        self.assertEqual(event["kind"], "probe_report")
        self.assertEqual(event["evidence"]["cleanup"], report["cleanup"])
        self.assertFalse(event["fresh_probe_performed"])

    def test_symlink_or_public_diagnostic_root_is_refused(self):
        external = self.root / "external"
        external.mkdir()
        error_log.LOCAL.symlink_to(external, target_is_directory=True)
        with self.assertRaises(ProbeError):
            error_log.emit("test", findings=[])
        error_log.LOCAL.unlink()
        error_log.LOCAL.mkdir(mode=0o755)
        with self.assertRaises(ProbeError):
            error_log.emit("test", findings=[])
        self.assertEqual(list(external.iterdir()), [])

    def test_concurrent_events_have_distinct_immutable_files(self):
        def write(_):
            return error_log.emit("test", findings=[{"category": "data_gap", "code": "synthetic",
                "path": "$", "severity": "warning"}])
        with ThreadPoolExecutor(max_workers=8) as pool:
            paths = list(pool.map(write, range(16)))
        self.assertEqual(len(set(paths)), 16)
        self.assertEqual(len(self.events()), 16)

    def test_native_error_remains_recorded_when_managed_reason_has_bad_type(self):
        findings = error_log.findings({"native": {"error": 4},
                                      "bridge": {"state": "invalid", "reason": {"invalid": "shape"}}})
        self.assertTrue(any(f["category"] == "native_error" for f in findings))

    def test_diagnostic_envelope_truncates_findings_explicitly(self):
        values = [{"category": "data_gap", "code": str(n), "severity": "warning", "path": "$"}
                  for n in range(error_log.MAX_FINDINGS + 1)]
        error_log.emit("test", findings=values)
        event = self.events()[0]
        self.assertEqual(len(event["findings"]), error_log.MAX_FINDINGS)
        self.assertTrue(event["findings_truncated"])

    def test_postgame_summary_filters_run_and_groups_repair_candidates(self):
        for run in ("current", "different"):
            token = error_log.CONTEXT.set({"run_id": run, "game_id": "game-00001"})
            try:
                error_log.emit("test", findings=[
                    {"category": "data_gap", "code": "cost_unknown", "severity": "warning", "path": "$.hand"},
                    {"category": "expected_absence", "code": "not_loaded_gameplay", "severity": "info", "path": "$.scene"}])
            finally:
                error_log.CONTEXT.reset(token)
        summary = error_log.summarize(run_id="current")
        by_code = {row["code"]: row for row in summary["groups"]}
        self.assertEqual(by_code["cost_unknown"]["count"], 1)
        self.assertTrue(by_code["cost_unknown"]["repair_review_required"])
        self.assertFalse(by_code["not_loaded_gameplay"]["repair_review_required"])
        self.assertFalse(summary["automatic_code_repair_performed"])

