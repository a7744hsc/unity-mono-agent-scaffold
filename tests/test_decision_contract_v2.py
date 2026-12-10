from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from mono_gameplay import decision_protocol_v1 as p, decision_contract_v2 as c
from mono_gameplay import decision_contract_replay as replay


def example():
    return json.loads((p.ROOT / "fixtures/strategy-v2-contract.synthetic.json").read_bytes())


def guard():
    return {"match": {"match_id": "synthetic-match", "mode": "expert_practice", "local_player_id": 1},
            "connection": {"controller_session_id": "synthetic-controller", "generation": 1},
            "phase": {"phase": "main_action", "turn": 4, "active_side": "self"},
            "interaction": None, "state": {"mana": 3, "hand": [91], "opponent_board": []},
            "legal_actions": [{"kind": "play_minion", "source_entity_id": 91,
                               "placement": {"mode": "rightmost", "side": "opponent"}}]}


def compare(before, after):
    return c.compare_guards(before, after, sample_guards=[deepcopy(before)],
                            observation_refs=["before", "component", "after"])


def update(receipt, revision=1, **facts):
    return {"event_id": "synthetic-update-" + str(revision), "execution_id": receipt["execution_id"],
            "match_id": receipt["match_id"], "receipt_sha256": c.receipt_digest(receipt), "revision": revision,
            "facts": {**receipt["facts"], "submission": "confirmed", "progress": "awaiting_input", **facts},
            "evidence_refs": ["synthetic-submission-" + str(revision)],
            "observation_refs": ["synthetic-after-" + str(revision)]}


class ContractTests(unittest.TestCase):
    def test_examples_are_strict_shared_types_without_input(self):
        data = example()
        self.assertTrue(data["synthetic"])
        for key, kind in (("quality", "ObservationQuality"), ("consistency", "SnapshotConsistency"),
                          ("binding", "ControlBinding"), ("receipt", "ExecutionReceipt")):
            c.validate(kind, data[key])
            c.validate(kind, p.loads(p.canonical(data[key])))
            wrong = {**data[key], "native_pointer": "synthetic"}
            with self.subTest(kind=kind), self.assertRaises(p.DecisionError):
                c.validate(kind, wrong)
        self.assertEqual(c.decision_blockers(data["quality"], data["consistency"], data["binding"]), [])

    def test_booleans_and_floats_do_not_masquerade_as_revisions_or_generations(self):
        data = example()
        for key, kind, field in (("receipt", "ExecutionReceipt", "revision"),
                                 ("binding", "ControlBinding", "connection_generation")):
            for value in (False, True, 0.0, 1.0, -1):
                wrong = {**data[key], field: value}
                with self.subTest(kind=kind, value=value), self.assertRaises(p.DecisionError):
                    c.validate(kind, wrong)

    def test_four_quality_dimensions_are_independent(self):
        data = example()
        for key, value in (("state", "incomplete"), ("legal_actions", "unknown"),
                           ("adapter", "blocked"), ("decision", "not_required")):
            quality = {**data["quality"], key: value}
            self.assertEqual(c.decision_blockers(quality, data["consistency"], data["binding"]), [key + ":" + value])
        quality = {**data["quality"], "gaps": [
            {"dimension": "state", "code": "optional_counter_unknown", "path": "/state/counter", "blocks_decision": False}]}
        self.assertEqual(c.decision_blockers(quality, data["consistency"], data["binding"]), [])
        quality["gaps"][0]["blocks_decision"] = True
        with self.assertRaises(p.DecisionError):
            c.validate("ObservationQuality", quality)

    def test_not_applicable_actions_cannot_hide_a_required_choice(self):
        quality = {**example()["quality"], "legal_actions": "not_applicable"}
        with self.assertRaises(p.DecisionError):
            c.validate("ObservationQuality", quality)
        quality["decision"] = "not_required"
        c.validate("ObservationQuality", quality)

    def test_non_atomic_capture_can_be_coherent_but_legacy_is_not_retroactively_proved(self):
        before = guard()
        after = deepcopy(before)
        result = compare(before, after)
        self.assertEqual((result["method"], result["status"]), ("guarded", "coherent"))
        legacy = c.legacy_consistency("historical-sample")
        self.assertEqual(legacy["status"], "unknown")
        legacy.update(method="atomic", status="coherent")
        with self.assertRaises(p.DecisionError):
            c.validate("SnapshotConsistency", legacy)

    def test_every_required_dimension_is_checked(self):
        for field in c.GUARD_FIELDS:
            after = guard()
            after[field] = {"synthetic": "changed"}
            result = compare(guard(), after)
            with self.subTest(field=field):
                self.assertEqual(result["status"], "changed")
                self.assertEqual(result["checks"][field], "changed")
            del after[field]
            self.assertEqual(compare(guard(), after)["status"], "unknown")
        after = guard()
        after["state"] = None
        self.assertEqual(compare(guard(), after)["status"], "unknown")

    def test_equal_endpoints_cannot_hide_a_changed_or_unbound_component(self):
        middle = guard()
        middle["phase"]["turn"] += 1
        result = c.compare_guards(guard(), guard(), sample_guards=[middle],
                                 observation_refs=["before", "component", "after"])
        self.assertEqual(result["status"], "changed")
        del middle["phase"]
        result = c.compare_guards(guard(), guard(), sample_guards=[middle],
                                 observation_refs=["before", "component", "after"])
        self.assertEqual(result["status"], "unknown")
        with self.assertRaises(p.DecisionError):
            c.compare_guards(guard(), guard(), sample_guards=[], observation_refs=["before", "after"])

    def test_candidates_and_branch_side_are_not_ignored_by_a_state_only_hash(self):
        for mutation in ("side", "branch", "anchor", "extra"):
            after = guard()
            action = after["legal_actions"][0]
            if mutation == "side":
                action["placement"]["side"] = "self"
            elif mutation == "branch":
                action["branch"] = "synthetic-other-branch"
            elif mutation == "anchor":
                action["placement"].update(mode="before_entity", entity_id=92)
            else:
                after["legal_actions"].append({"kind": "end_turn"})
            with self.subTest(mutation=mutation):
                result = compare(guard(), after)
                self.assertEqual(result["checks"]["state"], "verified")
                self.assertEqual(result["checks"]["legal_actions"], "changed")

    def test_only_sampling_metadata_and_action_set_order_are_ignored(self):
        before = guard()
        before["legal_actions"].append({"kind": "end_turn"})
        before["state"].update(observation_id="observation-1", observed_at_ms=1000, remaining_time_ms=5000)
        after = deepcopy(before)
        after["legal_actions"].reverse()
        after["state"].update(observation_id="observation-2", observed_at_ms=2000, remaining_time_ms=4000)
        self.assertEqual(compare(c.semantic_guard(**before), c.semantic_guard(**after))["status"], "coherent")
        after["state"]["mana"] -= 1
        self.assertEqual(compare(c.semantic_guard(**before), c.semantic_guard(**after))["status"], "changed")
        after["legal_actions"].append({"kind": "end_turn"})
        with self.assertRaises(p.DecisionError):
            c.semantic_guard(**after)

    def test_observed_game_does_not_confirm_owned_control_or_resolve_start(self):
        data = example()
        binding = deepcopy(data["binding"])
        binding.update(status="observed", match_id=None, unresolved_execution_ids=["synthetic-start"])
        binding["checks"]["start"] = "unknown"
        self.assertIn("control:observed", c.decision_blockers(data["quality"], data["consistency"], binding))
        binding["status"] = "confirmed"
        with self.assertRaises(p.DecisionError):
            c.validate("ControlBinding", binding)

    def test_each_control_check_is_mandatory_after_reconnect(self):
        for check in c.BINDING_CHECKS:
            binding = deepcopy(example()["binding"])
            binding["connection_generation"] = 2
            binding["checks"][check] = "unknown"
            with self.subTest(check=check), self.assertRaises(p.DecisionError):
                c.validate("ControlBinding", binding)

    def test_append_only_updates_preserve_original_unknown_and_have_one_current_view(self):
        receipt = example()["receipt"]
        first = update(receipt)
        second = update(receipt, 2, effect="confirmed", progress="stable")
        original = deepcopy([receipt, first, second])
        view = c.execution_view(receipt, [first, deepcopy(first), second])
        self.assertEqual(view["revision"], 2)
        self.assertEqual(view["facts"]["effect"], "confirmed")
        self.assertEqual(receipt["facts"]["submission"], "unknown")
        self.assertEqual([receipt, first, second], original)
        self.assertEqual(c.execution_view(receipt, [first, second]), view)
        view["facts"]["submission"] = "unknown"
        self.assertEqual(second["facts"]["submission"], "confirmed")

    def test_update_identity_revision_and_conflicting_retransmissions_are_rejected(self):
        receipt = example()["receipt"]
        first = update(receipt)
        for key, value in (("execution_id", "another-execution"), ("match_id", "another-match"),
                           ("receipt_sha256", "0" * 64), ("revision", 2)):
            wrong = {**first, key: value}
            with self.subTest(key=key), self.assertRaises(p.DecisionError):
                c.execution_view(receipt, [wrong])
        conflict = deepcopy(first)
        conflict["facts"]["progress"] = "stable"
        with self.assertRaises(p.DecisionError):
            c.execution_view(receipt, [first, conflict])

    def test_confirmed_facts_cannot_be_erased_or_progress_reopened_after_terminal(self):
        receipt = example()["receipt"]
        first = update(receipt, progress="terminal")
        for facts in ({"submission": "unknown"}, {"progress": "awaiting_input"}, {"dispatch": "unknown"}):
            second = update(receipt, 2, progress="terminal", **facts) if "progress" not in facts else update(receipt, 2, **facts)
            with self.subTest(facts=facts), self.assertRaises(p.DecisionError):
                c.execution_view(receipt, [first, second])

    def test_zero_dispatch_and_terminal_do_not_prove_game_effect(self):
        facts = {"dispatch": "not_dispatched", "submission": "not_submitted",
                 "effect": "not_applicable", "progress": "unknown"}
        c.validate("ExecutionFacts", facts)
        for change in ({"submission": "confirmed"}, {"effect": "confirmed"}, {"submission": "unknown"}):
            with self.subTest(change=change), self.assertRaises(p.DecisionError):
                c.validate("ExecutionFacts", {**facts, **change})
        receipt = example()["receipt"]
        terminal = update(receipt, submission="unknown", progress="terminal")
        self.assertEqual(c.execution_view(receipt, [terminal])["facts"]["effect"], "unknown")

    def test_superseded_unknown_is_auditable_but_does_not_block_future_input(self):
        receipt = example()["receipt"]
        superseded = update(receipt, submission="unknown", progress="superseded")
        view = c.execution_view(receipt, [superseded])
        self.assertEqual(view["facts"]["submission"], "unknown")
        self.assertEqual(view["facts"]["progress"], "superseded")
        self.assertFalse(c.execution_blocks_future_input(view))
        with self.assertRaises(p.DecisionError):
            c.validate("ExecutionFacts", {
                "dispatch": "dispatched",
                "submission": "confirmed",
                "effect": "unknown",
                "progress": "superseded",
            })


class HistoricalAuditTests(unittest.TestCase):
    def test_cli_failure_is_reported_without_hiding_the_original_error(self):
        with patch.object(replay.store, "read", side_effect=p.DecisionError("synthetic_error", "Synthetic failure")), \
                patch("mono_probe.error_log.emit") as emit, patch("builtins.print") as output:
            code = replay.main(["--manifest", "local/synthetic-missing.json", "--output", "local/synthetic-output.json"])
        self.assertEqual(code, 1)
        emit.assert_called_once()
        self.assertEqual(json.loads(output.call_args.args[0])["error"]["code"], "synthetic_error")

    def test_exact_close_clears_only_its_blocker_not_the_old_observation(self):
        read = {"status": "captured", "cleanup_confirmed": False, "target": {"pid": 1}}
        close = {"status": "original_visible_helper_closed", "original_sha256": "a" * 64,
                 "target": {"pid": 1}, "closed": {"bridge": {"closed": True}}, "cleanup": {}, "game_input_sent": False}
        with patch.object(replay, "cleanup_confirmed", return_value=True):
            result = replay.audit_cleanup(read, close, "a" * 64)
            self.assertTrue(result["cleanup_blocker_cleared"])
            self.assertEqual(result["adapter_after_close"], "unknown")
            self.assertFalse(result["old_snapshot_reused"])
            for change in ({"original_sha256": "b" * 64}, {"target": {"pid": 2}}, {"game_input_sent": True}):
                with self.subTest(change=change), self.assertRaises(p.DecisionError):
                    replay.audit_cleanup(read, {**close, **change}, "a" * 64)
        with patch.object(replay, "cleanup_confirmed", return_value=False), self.assertRaises(p.DecisionError):
            replay.audit_cleanup(read, close, "a" * 64)

    def test_start_dispatch_and_later_game_state_do_not_confirm_submission(self):
        start = {"status": "blocked", "stage": "start", "lease_outcome": "unknown", "dispatch_attempt_count": 1,
                 "last_observed": {"bridge": {"dispatch_attempts": 1, "guards_passed_at_dispatch": True}},
                 "error": {"code": "command_protocol", "message": "Native limits exceeded."},
                 "cleanup": {}, "target": {"pid": 1}}
        connection = {"status": "connection_fields_captured", "cleanup": {}, "target": {"pid": 1},
                      "observed": {"bridge": {"snapshot": {"game_state_present": True, "match_epoch_sha256": "a" * 64}}}}
        with patch.object(replay, "cleanup_confirmed", return_value=True):
            result = replay.audit_start(start, connection)
            self.assertEqual(result["facts"]["submission"], "unknown")
            self.assertEqual(result["control_status"], "observed")
            for change in ({"target": {"pid": 2}}, {"status": "blocked"}):
                with self.subTest(change=change), self.assertRaises(p.DecisionError):
                    replay.audit_start(start, {**connection, **change})

    def test_recorded_non_atomic_samples_stay_unknown_not_inconsistent_or_actionable(self):
        rows = [{"type": "sample", "sample_sequence": index, "atomic_combined_snapshot": False,
                 "classification": {"state_code": "WAIT_SELF_CHOICE", "input_owner": "self",
                                    "observation_quality": "captured"},
                 "probes": [{"cleanup_confirmed": True, "original_process_alive": True}]}
                for index in (1, 2)]
        result = replay.audit_samples(rows)
        self.assertEqual(result["consistency_unknown"], 2)
        self.assertEqual(result["decision_counts"], {"required": 2})
        self.assertFalse(result["v2_complete_action_coverage_inferred"])
        rows[1]["sample_sequence"] = 3
        with self.assertRaises(p.DecisionError):
            replay.audit_samples(rows)

    def test_missing_sources_do_not_pass_an_empty_audit(self):
        with self.assertRaises(p.DecisionError):
            replay.audit_samples([])
        with self.assertRaises(p.DecisionError):
            replay.run({})
        with self.assertRaises(p.DecisionError):
            replay.local_source("../private-data.json")

    def test_cross_process_resume_is_one_match_not_an_extra_comparable_game(self):
        recovery = {"status": "completed", "same_match_resumed": True, "client_rebound": True,
                    "start_resent": False, "original_json_unchanged": True, "all_acks": True,
                    "eligible_comparable": False}
        self.assertEqual(replay.audit_recovery(recovery)["logical_matches"], 1)
        recovery["start_resent"] = True
        with self.assertRaises(p.DecisionError):
            replay.audit_recovery(recovery)


if __name__ == "__main__":
    unittest.main()
