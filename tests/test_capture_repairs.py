import json
import unittest

from mono_gameplay import capture_analysis as analysis
from tests.test_game_observation import native_fixture

COMPONENT_NAMES = ("phase", "dynamic", "hand", "public_board", "legal_options", "rich")


def phase(step="MAIN_ACTION", response="OPTION", choice=None):
    return {"scene_raw": 4, "match_epoch_sha256": "a" * 64, "turn": 1, "game_type_raw": 1,
            "model_state": {"name": "RUNNING", "raw": 2}, "local_player_id": 1,
            "step": {"name": step, "raw": next((k for k, v in analysis.STEP_NAMES.items() if v == step), None)},
            "response": {"name": response, "raw": None}, "local_current_tag": 1,
            "opponent_current_tag": None, "game_busy": False, "input_permitted": None, "choices": choice,
            "actions_allowed": False}


def partial(core=None):
    components = {name: {"status": "unavailable", "data": None, "reason": "synthetic_incomplete"}
                  for name in COMPONENT_NAMES}
    components["phase"] = {"status": "captured", "data": core or phase(), "reason": None}
    return {"scope": "partial_player_visible_components_v1", "actions_allowed": False, "components": components}


def full_components():
    value = partial()
    visible = native_fixture()["snapshot"]["visible"]
    for name in ("hand", "public_board", "legal_options"):
        value["components"][name] = {"status": "captured", "data": visible[name], "reason": None}
    return value


class ComponentPhaseTests(unittest.TestCase):
    def test_phase_does_not_require_rendered_hand_board_or_rich_strategy(self):
        value = analysis.classify(partial())
        self.assertEqual(value["state_code"], "WAIT_SELF_ACTION")
        self.assertEqual(value["observation_quality"], "partial")
        self.assertFalse(value["game_input_allowed"])
        self.assertFalse(value["input_permission_verified"])

    def test_raw_mulligan_choice_is_classified_before_ui_is_ready(self):
        value = phase(step="BEGIN_MULLIGAN", response="CHOICE",
                      choice={"choice_type_name": "MULLIGAN", "candidate_entity_ids": [1, 2, 3]})
        result = analysis.classify(partial(value))
        self.assertEqual(result["state_code"], "WAIT_SELF_MULLIGAN")
        self.assertIn("rendered_choice_details_unavailable", result["missing"])
        self.assertEqual(result["action_submission"], "not_observed")

    def test_observed_transition_names_cover_start_end_and_terminal_progress(self):
        for step, state in (("BEGIN_MULLIGAN", "WAIT_MULLIGAN_PROGRESS"), ("MAIN_START_TRIGGERS", "WAIT_TURN_START"),
                            ("MAIN_READY", "WAIT_TURN_START"), ("MAIN_END", "WAIT_TURN_END"),
                            ("MAIN_CLEANUP", "WAIT_TURN_END"), ("FINAL_WRAPUP", "WAIT_GAME_END")):
            with self.subTest(step=step):
                self.assertEqual(analysis.classify(partial(phase(step=step)))["state_code"], state)

    def test_no_response_is_input_progress_not_an_inferred_commit(self):
        value = analysis.classify(partial(phase(response="NONE")))
        self.assertEqual(value["state_code"], "WAIT_INPUT_PROGRESS")
        self.assertEqual(value["action_submission"], "not_observed")
        self.assertIn("progress_reason_not_proven_no_submission_inferred", value["missing"])

    def test_opponent_turn_can_have_local_choice_without_exposing_opponent_choices(self):
        core = phase(choice={"choice_type_name": "GENERAL"}, response="CHOICE")
        core.update(local_current_tag=0, opponent_current_tag=1)
        value = analysis.classify(partial(core))
        self.assertEqual(value["turn_owner"], "opponent")
        self.assertEqual(value["input_owner"], "self")
        self.assertEqual(value["state_code"], "WAIT_SELF_CHOICE")
        self.assertNotIn("discover", json.dumps(value).lower())

    def test_coverage_does_not_equate_recording_end_to_game_success(self):
        coverage = analysis.Coverage()
        snapshot = partial(phase(step="BEGIN_MULLIGAN"))
        coverage.observe(analysis.classify(snapshot), 10, snapshot)
        self.assertEqual(coverage.export()["fully_observed_game_lifecycles"], 0)
        snapshot = partial(phase())
        snapshot["components"]["phase"]["data"]["model_state"] = {"name": "COMPLETE", "raw": 3}
        coverage.observe(analysis.classify(snapshot), 30, snapshot)
        self.assertEqual(coverage.export()["fully_observed_game_lifecycles"], 0)
        coverage.menu()
        self.assertEqual(coverage.export()["fully_observed_game_lifecycles"], 1)
        self.assertFalse(coverage.export()["manual_actions_observed"])

    def test_not_permitted_is_waiting_input_readiness_not_an_action_command(self):
        core = phase()
        core["input_permitted"] = False
        value = analysis.classify(partial(core))
        self.assertEqual(value["state_code"], "WAIT_INPUT_READY")
        self.assertFalse(value["game_input_allowed"])

    def test_terminal_dynamic_can_survive_missing_phase_or_player_binding(self):
        value = partial()
        value["components"]["phase"] = {"status": "unavailable", "data": None, "reason": "player_map_missing"}
        value["components"]["dynamic"] = {"status": "captured", "reason": None, "data": {
            "model_state": {"name": "COMPLETE"}, "match_epoch_sha256": "a" * 64}}
        result = analysis.classify(value)
        self.assertEqual(result["state_code"], "TERMINAL_OBSERVED")
        self.assertEqual(result["observation_quality"], "partial")


class FieldQualityTests(unittest.TestCase):
    def test_available_block_with_null_container_remains_a_gap(self):
        value = full_components()
        data = value["components"]["hand"]["data"]
        data.update(local_hand=None, unknown=["hand_layout_updating", "local_hand_unavailable"])
        quality = analysis.component_quality(value)
        self.assertEqual(quality["containers"]["hand"]["status"], "unavailable")
        self.assertIn("hand_layout_updating", quality["containers"]["hand"]["reasons"])

    def test_available_board_with_unreadable_row_is_not_complete(self):
        value = full_components()
        value["components"]["public_board"]["data"]["boards"]["local"]["cards"][0] = {
            "readable": False, "reason": "card_actor_not_shown_or_ready"}
        quality = analysis.component_quality(value)
        self.assertEqual(quality["containers"]["local_board"]["status"], "partial")
        self.assertEqual(quality["containers"]["local_board"]["readable"], 0)

    def test_unbound_button_like_choices_do_not_become_card_candidates(self):
        value = full_components()
        value["components"]["legal_options"]["data"]["choices"] = {
            "choice_type_name": "GENERAL", "entities": {"source_count": 2, "processed": 2, "truncated": False,
                "rows": [{"readable": False, "reason": "not_in_visible_frame"} for _ in range(2)]}}
        coverage = analysis.FieldCoverage()
        quality = coverage.observe(value)
        self.assertEqual(quality["containers"]["choice_candidates"]["status"], "partial")
        self.assertEqual(quality["containers"]["choice_candidates"]["readable"], 0)
        counts = coverage.export()["row_counts"]["choice_candidates"]
        self.assertEqual(counts, {"observed": 2, "readable": 0, "unreadable": 2})
        self.assertNotIn("rewind", str(quality).lower())

    def test_empty_complete_zones_are_not_unknown_or_missing_choices(self):
        value = full_components()
        board = value["components"]["public_board"]["data"]["boards"]["local"]
        board["cards"] = []
        quality = analysis.component_quality(value)
        self.assertEqual(quality["containers"]["local_board"]["status"], "complete")
        self.assertEqual(quality["containers"]["choice_candidates"]["status"], "not_present")

    def test_missing_block_is_distinct_from_captured_empty_container(self):
        quality = analysis.component_quality(partial())
        self.assertEqual(quality["containers"]["hand"]["status"], "not_captured")
        self.assertEqual(quality["containers"]["local_board"]["status"], "not_captured")

    def test_board_gap_reasons_are_not_attributed_to_the_other_side(self):
        value = full_components()
        data = value["components"]["public_board"]["data"]
        data.update(boards={"local": None, "opponent": None},
                    unknown=["local_play_layout_updating", "opponent_play_layout_updating"])
        quality = analysis.component_quality(value)
        self.assertEqual(quality["containers"]["local_board"]["reasons"], ["local_play_layout_updating"])
        self.assertEqual(quality["containers"]["opponent_board"]["reasons"], ["opponent_play_layout_updating"])

