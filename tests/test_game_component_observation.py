from dataclasses import replace
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from mono_gameplay import action_execution, game_observation as observations
from mono_gameplay import decision_protocol_v1 as p, private_store
from tests.test_capture_repairs import full_components as components, phase
from tests.test_game_observation import native_fixture
from tests.test_decision_protocol_v1 import example


def partial_result():
    native = native_fixture()
    value = components()
    dynamic = native["snapshot"]["visible"]["dynamic"]
    dynamic.update(scene={"current_raw": 4}, local_binding={"local_player_id": 1})
    for name in ("dynamic", "rich"):
        value["components"][name] = {"status": "captured", "reason": None,
            "data": dynamic if name == "dynamic" else native["snapshot"]["strategy"]}
    value["components"]["phase"]["data"].update(local_playstate={"name": "PLAYING"},
        opponent_playstate={"name": "PLAYING"})
    return {"status": "captured", "original_process_alive": True, "cleanup_confirmed": True,
            "cleanup": {}, "target": {"scope": "synthetic-only"},
            "observed": {"bridge": {"snapshot": value}}}


def convert(result):
    with patch("mono_gameplay.bridge.runtime.cleanup_confirmed", return_value=True):
        return observations.from_components(result, client_build="synthetic-build",
                                            source_path="synthetic-only", locale="enUS")


class ComponentObservationTests(unittest.TestCase):
    def test_complete_component_snapshot_preserves_existing_request_gates(self):
        frame = convert(partial_result())
        self.assertIsInstance(frame, observations.Frame)
        observations.require_complete(frame)
        self.assertEqual(frame.candidates, [{"kind": "end_turn"}])

    def test_zone_gap_retains_phase_without_filling_hand_or_requesting_a_decision(self):
        result = partial_result()
        parts = result["observed"]["bridge"]["snapshot"]["components"]
        parts["hand"]["data"].update(local_hand=None, unknown=["local_hand_unavailable"])
        frame = convert(result)
        self.assertIsInstance(frame, observations.PendingObservation)
        self.assertEqual(frame.state_code, "WAIT_SELF_ACTION")
        self.assertEqual(frame.field_quality["containers"]["hand"]["status"], "unavailable")
        with self.assertRaises(p.DecisionError) as raised:
            observations.require_complete(frame)
        self.assertEqual(raised.exception.code, "PHASE_INTERRUPTED")

    def test_none_response_does_not_reuse_a_stale_choice_pointer(self):
        result = partial_result()
        core = result["observed"]["bridge"]["snapshot"]["components"]["phase"]["data"]
        core.update(response={"name": "NONE"}, choices={"choice_type_name": "GENERAL"})
        frame = convert(result)
        self.assertEqual(frame.state_code, "WAIT_INPUT_PROGRESS")
        self.assertIsInstance(frame, observations.PendingObservation)

    def test_opponent_and_turn_start_can_be_observed_without_rich_cards(self):
        for state, changes in (("WAIT_OPPONENT_ACTION", {"local_current_tag": 0, "opponent_current_tag": 1}),
                               ("WAIT_TURN_START", {"step": {"name": "MAIN_START", "raw": 9}})):
            result = partial_result()
            parts = result["observed"]["bridge"]["snapshot"]["components"]
            parts["phase"]["data"].update(changes)
            parts["rich"] = {"status": "unavailable", "reason": "strategy_zone_unready", "data": None}
            with self.subTest(state=state):
                self.assertEqual(convert(result).state_code, state)

    def test_terminal_outcome_survives_missing_rendered_entities(self):
        result = partial_result()
        parts = result["observed"]["bridge"]["snapshot"]["components"]
        parts["phase"]["data"].update(model_state={"name": "COMPLETE", "raw": 3},
            local_playstate={"name": "WON"}, opponent_playstate={"name": "LOST"})
        parts["rich"] = {"status": "unavailable", "reason": "strategy_zone_unready", "data": None}
        frame = convert(result)
        self.assertEqual(frame.state_code, "TERMINAL_OBSERVED")
        self.assertEqual(frame.outcome, "win")
        self.assertFalse(hasattr(frame, "observation"))

    def test_confirmed_terminal_takes_precedence_over_a_leftover_choice(self):
        result = partial_result()
        parts = result["observed"]["bridge"]["snapshot"]["components"]
        parts["phase"]["data"].update(model_state={"name":"COMPLETE","raw":3},
            local_playstate={"name":"WON","raw":4},opponent_playstate={"name":"LOST","raw":5},
            response={"name":"CHOICE","raw":4},
            choices={"player_id":1,"choice_type_name":"GENERAL","choice_id":201})
        frame = convert(result)
        self.assertIsInstance(frame, observations.PendingObservation)
        self.assertEqual(frame.outcome, "win")
        self.assertEqual(frame.state_code, "TERMINAL_OBSERVED")

    def test_verified_choice_during_losing_transition_offers_only_choices(self):
        result = partial_result()
        parts = result["observed"]["bridge"]["snapshot"]["components"]
        rich = parts["rich"]["data"]
        entity_id = rich["self"]["hand_entity_ids"][0]
        rich["choice_entity_ids"] = [entity_id]
        parts["legal_options"]["data"]["choices"] = {"choice_type_name":"GENERAL","choice_id":201,
            "source_entity_id":None,"count_min":1,"count_max":1,"entities":{"source_count":1,
                "processed":1,"truncated":False,"rows":[{"readable":True,"entity_id":entity_id}]}}
        parts["phase"]["data"].update(opponent_playstate={"name":"LOSING","raw":3},
            response={"name":"CHOICE","raw":4},choices={"player_id":1,"choice_type_name":"GENERAL","choice_id":201})
        frame = convert(result)
        observations.require_complete(frame)
        self.assertEqual(frame.candidates,[{"kind":"choose","choice_id":201,"entity_ids":[entity_id]}])
        self.assertEqual(frame.observation["phase"],"choice")

    def test_cleanup_or_cross_match_mismatch_is_not_a_waitable_field_gap(self):
        for kind in ("cleanup", "epoch"):
            result = partial_result()
            if kind == "cleanup":
                result["cleanup_confirmed"] = False
            else:
                result["observed"]["bridge"]["snapshot"]["components"]["dynamic"]["data"]["match_epoch_sha256"] = "b" * 64
            with self.subTest(kind=kind), self.assertRaises(p.DecisionError):
                convert(result)

    def test_unreadable_board_row_never_enters_a_complete_request(self):
        result = partial_result()
        parts = result["observed"]["bridge"]["snapshot"]["components"]
        parts["public_board"]["data"]["boards"]["local"]["cards"][0] = {
            "readable": False, "reason": "card_actor_not_shown_or_ready"}
        self.assertIsInstance(convert(result), observations.PendingObservation)


class PendingExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = private_store.Store(Path(self.temp.name))
        self.request, self.response = example("decision-request"), example("decision-sequence")
        self.frame = observations.from_request(self.request)
        self.pending = observations.PendingObservation(self.frame.binding, phase(), "WAIT_INPUT_PROGRESS", {}, [],
                                                       "synthetic-only")
        self.store.claim_request(self.request)
        self.store.record_response(self.request, self.response)

    def test_pending_preflight_dispatches_nothing_and_does_not_claim_a_step(self):
        driver = Mock(scope="synthetic")
        driver.capture.return_value = replace(self.pending, phase={**phase(), "turn": self.frame.observation["turn"] + 1})
        report = action_execution.Executor(driver, self.store, observations.History()).execute(
            self.request, self.response, self.frame)
        driver.dispatch.assert_not_called()
        self.assertEqual(report["code"], "TURN_CHANGED")
        self.assertEqual(report["step_results"][0]["outcome"], "not_dispatched")
        with self.store.connect() as db:
            self.store.require_resolved_steps(db)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM steps").fetchone()[0], 0)

    def test_pending_after_confirmed_commit_does_not_make_it_unknown_or_replay_it(self):
        driver = Mock(scope="synthetic")
        changed = phase(response="CHOICE", choice={"choice_id": 999, "choice_type_name": "GENERAL"})
        changed["turn"] = self.frame.observation["turn"]
        driver.capture.side_effect = [self.frame, replace(self.pending, phase=changed, state_code="WAIT_SELF_CHOICE")]
        driver.dispatch.return_value = action_execution.ActionResult("commit_confirmed", "OK", {"synthetic": True})
        report = action_execution.Executor(driver, self.store, observations.History()).execute(
            self.request, self.response, self.frame)
        driver.dispatch.assert_called_once()
        self.assertEqual(report["step_results"][0]["outcome"], "commit_confirmed")
        self.assertEqual(report["step_results"][1]["outcome"], "skipped")
        self.assertEqual(report["code"], "PHASE_INTERRUPTED")
        self.assertIsNone(report["last_observation"])
        with self.store.connect() as db:
            self.store.require_resolved_steps(db)
            self.assertEqual(db.execute("SELECT state FROM steps").fetchone()[0], "commit_confirmed")
        p.validate_report(report, self.response)

if __name__ == "__main__":
    unittest.main()
