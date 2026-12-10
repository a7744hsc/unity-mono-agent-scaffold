from copy import deepcopy
from dataclasses import replace
import unittest

from mono_gameplay import game_observation as observations, decision_protocol_v1 as p
from tests.test_decision_protocol_v1 import example


def native_fixture():
    request = example("decision-request")
    observation = request["observation"]
    result = {
        "status": "strategy_fields_captured", "original_process_alive": True,
        "cleanup": {}, "target": {"scope": "synthetic_only"},
        "snapshot": {
            "strategy": {"game_type_raw": 1, "mission_id": 3608, "turn": observation["turn"],
                "self": observation["self"], "opponent": observation["opponent"],
                "entities": observation["entities"], "catalog": request["card_catalog"]["cards"],
                "choice_entity_ids": []},
            "visible": {
                "dynamic": {"local_binding": {"synthetic": True}, "match_epoch_sha256": "a" * 64,
                    "model_state": {"name": "RUNNING"}},
                "hand": {"local_hand": {"complete_within_hand_zone": True, "truncated": False}},
                "public_board": {"boards": {
                    "local": {"complete_within_play_zone": True, "truncated": False,
                        "slot_capacity": {"maximum_effective": 7, "remaining_slots": 6}},
                    "opponent": {"complete_within_play_zone": True, "truncated": False,
                        "slot_capacity": {"maximum_effective": 7, "remaining_slots": 7}}}},
                "legal_options": {"truncated": False, "choices": None,
                    "phase": {"local_current_tag": 1, "opponent_current_tag": 0, "game_busy": False, "step_tag": 10,
                        "response": {"name": "OPTION"}},
                    "packet": {"options_id": 101, "options": {"truncated": False,
                        "rows": [{"type_name": "END_TURN", "option_index": 2}]}}}}}}
    visible = result["snapshot"]["visible"]
    for side, zone, table in (("self", "hand", visible["hand"]["local_hand"]),
                             ("self", "play", visible["public_board"]["boards"]["local"]),
                             ("opponent", "play", visible["public_board"]["boards"]["opponent"])):
        table["cards"] = [{"readable": True, "entity_id": row["entity_id"], "card_id": row["card_id"],
                          "ui_position": row["position"] + 1, "stats_definition_consistent": True}
                         for row in observation["entities"] if row["controller"] == side and row["zone"] == zone]
    return result


class StrategyObservationTests(unittest.TestCase):
    def option(self, entity_id, index, *, keyword=0, valid=True, targets=(), subs=0):
        return {"type_name": "POWER", "option_index": index,
                "main": {"readable": True, "entity_id": entity_id, "power_keyword_raw": keyword,
                         "cached_error": {"cached_valid": valid},
                         "targets": {"source_count": len(targets), "truncated": False,
                                     "rows": [{"readable": True, "entity_id": target,
                                               "cached_error": {"cached_valid": True}} for target in targets]}},
                "subs": {"source_count": subs, "truncated": False}}

    def two_card_hand(self):
        value = native_fixture()
        rich = value["snapshot"]["strategy"]
        original = next(row for row in rich["entities"] if row["zone"] == "hand")
        second = deepcopy(original)
        second.update(entity_id=original["entity_id"] + 1000, position=1)
        rich["entities"].append(second)
        rich["self"]["hand_entity_ids"].append(second["entity_id"])
        rows = value["snapshot"]["visible"]["hand"]["local_hand"]["cards"]
        rows.append({**rows[0], "entity_id": second["entity_id"], "ui_position": 2})
        return value

    def test_restored_history_continues_its_original_global_sequence(self):
        frame = observations.from_request(example("decision-request"))
        history = observations.History()
        history.append(frame, "controller_resumed", "system")
        history.events[0]["seq"] = 300
        history.append(frame, "controller_resumed", "system")
        self.assertEqual(history.events[-1]["seq"], 301)
        p.validate_history(history.window())

    def convert(self, value):
        from unittest.mock import patch
        with patch("mono_gameplay.bridge.runtime.cleanup_confirmed", return_value=True):
            return observations.from_native(value, client_build="synthetic-build", source_path="synthetic-only", locale="enUS")

    def test_complete_frame_binds_exact_end_turn_index_without_exposing_native_binding(self):
        frame = self.convert(native_fixture())
        self.assertEqual(frame.candidates, [{"kind": "end_turn"}])
        self.assertEqual(frame.actor_bindings["options"]['{"kind":"end_turn"}'], 2)
        request = observations.request_for(frame, "session", "match", 1, observations.History().window())
        p.validate_request(request)
        self.assertNotIn("actor_bindings", request)
        self.assertNotIn("target", request)

    def test_alternate_hand_placement_is_not_an_ordinary_minion_even_with_a_valid_normal_option(self):
        for keyword in (9999,):
            for reverse in (False, True):
                result = native_fixture()
                options = result["snapshot"]["visible"]["legal_options"]["packet"]["options"]["rows"]
                rows = [self.option(42, 3, keyword=218), self.option(42, 4, keyword=keyword)]
                options.extend(reversed(rows) if reverse else rows)
                frame = self.convert(result)
                self.assertEqual(frame.candidates, [{"kind": "end_turn"}])
                self.assertEqual(frame.actor_bindings["options"], {'{"kind":"end_turn"}': 2})
                rejected = frame.actor_bindings["unsupported_options"]
                self.assertTrue(any(row["code"] == "alternate_hand_placement_not_supported" and
                                    row["power_keyword_raw"] == keyword for row in rejected))
                request = observations.request_for(frame, "session", "match", 1, observations.History().window())
                p.validate_request(request)
                self.assertTrue(any(row["entity_id"] == 42 for row in request["observation"]["entities"]))

    def test_unavailable_alternate_branch_still_marks_entity_outside_ordinary_actor_scope(self):
        result = native_fixture()
        options = result["snapshot"]["visible"]["legal_options"]["packet"]["options"]["rows"]
        options.extend([self.option(42, 3, keyword=218),
                        self.option(42, 4, keyword=9999, valid=False)])
        self.assertEqual(self.convert(result).candidates, [{"kind": "end_turn"}])

    def test_two_sided_minion_keeps_both_real_choices_and_their_exact_indices(self):
        value = native_fixture()
        value["snapshot"]["visible"]["legal_options"]["packet"]["options"]["rows"].extend([
            self.option(42, 3, keyword=218), self.option(42, 4, keyword=4690)])
        frame = self.convert(value)
        own = {"kind": "play_minion", "source_entity_id": 42, "placement": {"mode": "rightmost"}}
        enemy = {"kind": "play_minion", "source_entity_id": 42,
                 "placement": {"mode": "rightmost", "side": "opponent"}}
        self.assertIn(own, frame.candidates)
        self.assertIn(enemy, frame.candidates)
        self.assertEqual(frame.actor_bindings["options"][p.canonical(own).decode()], 3)
        self.assertEqual(frame.actor_bindings["options"][p.canonical(enemy).decode()], 4)
        self.assertEqual(frame.capabilities["placement_sides"], ["self", "opponent"])
        p.check_action(enemy, frame.observation, frame.capabilities)
        request = observations.request_for(frame, "session", "match", 1, observations.History().window())
        p.validate_request(request)

    def test_two_sides_use_separate_capacity_and_invalid_branch_is_not_offered(self):
        for field in ("friendly_full", "opponent_full", "opponent_invalid"):
            value = native_fixture()
            board = value["snapshot"]["visible"]["public_board"]["boards"]
            options = value["snapshot"]["visible"]["legal_options"]["packet"]["options"]["rows"]
            options.extend([self.option(42, 3, keyword=218),
                            self.option(42, 4, keyword=4690, valid=field != "opponent_invalid")])
            if field == "friendly_full":
                board["local"]["slot_capacity"]["remaining_slots"] = 0
            elif field == "opponent_full":
                board["opponent"]["slot_capacity"]["remaining_slots"] = 0
            actions = [row for row in self.convert(value).candidates if row["kind"] == "play_minion"]
            self.assertEqual(any(row["placement"].get("side", "self") == "self" for row in actions),
                             field != "friendly_full")
            self.assertEqual(any(row["placement"].get("side") == "opponent" for row in actions),
                             field == "friendly_full")

    def test_enemy_anchor_cannot_be_substituted_with_a_friendly_anchor(self):
        frame = self.convert(native_fixture())
        enemy = {"kind": "play_minion", "source_entity_id": 42,
                 "placement": {"mode": "before_entity", "side": "opponent", "entity_id": 31}}
        with self.assertRaises(p.DecisionError):
            p.check_action(enemy, frame.observation, frame.capabilities)
        enemy["placement"]["mode"] = "rightmost"
        del enemy["placement"]["entity_id"]
        with self.assertRaises(p.DecisionError):
            p.check_action(enemy, frame.observation, {k:v for k,v in frame.capabilities.items()
                                                   if k != "placement_sides"})

    def test_explicit_enemy_before_entity_uses_its_own_board_and_source_index(self):
        value = native_fixture()
        ally = next(row for row in value["snapshot"]["strategy"]["entities"] if row["entity_id"] == 31)
        other = deepcopy(ally)
        other.update(entity_id=301, controller="opponent", position=0)
        value["snapshot"]["strategy"]["entities"].append(other)
        value["snapshot"]["strategy"]["opponent"]["board_entity_ids"] = [301]
        value["snapshot"]["visible"]["public_board"]["boards"]["opponent"]["cards"] = [
            {"readable": True, "entity_id": 301, "card_id": other["card_id"], "ui_position": 1,
             "stats_definition_consistent": True}]
        value["snapshot"]["visible"]["legal_options"]["packet"]["options"]["rows"].extend([
            self.option(42, 3, keyword=218), self.option(42, 4, keyword=4690)])
        frame = self.convert(value)
        before = {"kind": "play_minion", "source_entity_id": 42,
                  "placement": {"mode": "before_entity", "side": "opponent", "entity_id": 301}}
        self.assertIn(before, frame.candidates)
        self.assertEqual(frame.actor_bindings["options"][p.canonical(before).decode()], 4)
        p.check_action(before, frame.observation, frame.capabilities)
        self.assertFalse(any(row.get("placement", {}).get("side") == "opponent" and
                             row["placement"].get("entity_id") == 31 for row in frame.candidates))

    def test_unsupported_sibling_row_never_overwrites_a_supported_action_index(self):
        for unsupported in (self.option(31, 8, keyword=4690, targets=(2,)),
                            self.option(31, 8, valid=False, targets=(2,)),
                            self.option(31, 8, subs=1, targets=(2,))):
            result = native_fixture()
            options = result["snapshot"]["visible"]["legal_options"]["packet"]["options"]["rows"]
            options.extend([self.option(31, 7, targets=(2,)), unsupported])
            frame = self.convert(result)
            attack = {"kind": "attack", "source_entity_id": 31, "target_entity_id": 2}
            self.assertIn(attack, frame.candidates)
            self.assertEqual(frame.actor_bindings["options"][p.canonical(attack).decode()], 7)

    def test_distinct_targets_keep_their_own_option_binding_in_either_row_order(self):
        result = native_fixture()
        enemy = next(row for row in result["snapshot"]["strategy"]["entities"] if row["entity_id"] == 2)
        ally = next(row for row in result["snapshot"]["strategy"]["entities"] if row["entity_id"] == 31)
        second = deepcopy(enemy)
        second.update(entity_id=3, card_id=ally["card_id"], card_type="minion", zone="play", position=0)
        result["snapshot"]["strategy"]["entities"].append(second)
        result["snapshot"]["strategy"]["opponent"]["board_entity_ids"] = [3]
        result["snapshot"]["visible"]["public_board"]["boards"]["opponent"]["cards"] = [
            {"readable": True, "entity_id": 3, "card_id": ally["card_id"], "ui_position": 1,
             "stats_definition_consistent": True}]
        for reverse in (False, True):
            value = deepcopy(result)
            rows = [self.option(31, 7, targets=(2,)), self.option(31, 8, targets=(3,))]
            value["snapshot"]["visible"]["legal_options"]["packet"]["options"]["rows"].extend(
                reversed(rows) if reverse else rows)
            frame = self.convert(value)
            for target, index in ((2, 7), (3, 8)):
                action = {"kind": "attack", "source_entity_id": 31, "target_entity_id": target}
                self.assertEqual(frame.actor_bindings["options"][p.canonical(action).decode()], index)

    def test_same_action_from_multiple_supported_options_is_explicitly_unoffered(self):
        result = native_fixture()
        rows = result["snapshot"]["visible"]["legal_options"]["packet"]["options"]["rows"]
        rows.extend([self.option(42, 3, keyword=218), self.option(42, 4)])
        frame = self.convert(result)
        self.assertEqual(frame.candidates, [{"kind": "end_turn"}])
        self.assertTrue(all(row["code"] == "ambiguous_action_option_binding"
                            for row in frame.actor_bindings["unsupported_options"]))
        self.assertTrue(frame.actor_bindings["unsupported_options"])
        self.assertEqual(frame.actor_bindings["options"], {'{"kind":"end_turn"}': 2})

    def test_duplicate_or_noninteger_packet_indices_are_not_actionable(self):
        for index in (2, True, 1.0, -1):
            result = native_fixture()
            result["snapshot"]["visible"]["legal_options"]["packet"]["options"]["rows"].append(
                self.option(42, index))
            with self.subTest(index=index), self.assertRaises(p.DecisionError):
                self.convert(result)

    def test_normal_placement_keeps_exact_generating_option_without_extra_aliases(self):
        result = native_fixture()
        result["snapshot"]["visible"]["legal_options"]["packet"]["options"]["rows"].append(
            self.option(42, 3, keyword=218))
        frame = self.convert(result)
        placements = [row for row in frame.candidates if row["kind"] == "play_minion"]
        self.assertEqual(len(placements), 2)
        for action in placements:
            self.assertEqual(frame.actor_bindings["options"][p.canonical(action).decode()], 3)

    def test_incomplete_hand_board_options_and_transitional_phase_are_rejected(self):
        for field in ("hand", "public_board", "legal_options", "phase"):
            result = native_fixture()
            visible = result["snapshot"]["visible"]
            if field == "hand":
                visible["hand"]["local_hand"]["truncated"] = True
            elif field == "public_board":
                visible["public_board"]["boards"]["opponent"]["complete_within_play_zone"] = False
            elif field == "legal_options":
                visible["legal_options"]["truncated"] = True
            else:
                visible["legal_options"]["phase"]["game_busy"] = True
            with self.subTest(field=field), self.assertRaises(p.DecisionError):
                self.convert(result)

    def test_opponent_turn_is_not_inferred_from_our_busy_flag(self):
        result = native_fixture()
        flags = result["snapshot"]["visible"]["legal_options"]["phase"]
        flags.update(local_current_tag=0, opponent_current_tag=1, game_busy=True)
        frame = self.convert(result)
        self.assertEqual(frame.observation["phase"], "opponent_turn")
        self.assertEqual(frame.observation["active_side"], "opponent")
        self.assertEqual(frame.candidates, [])

    def test_internal_identity_cannot_replace_the_rendered_card_identity(self):
        result = native_fixture()
        result["snapshot"]["visible"]["hand"]["local_hand"]["cards"][0]["card_id"] = "SYN_RENDERED_DISGUISE"
        with self.assertRaises(p.DecisionError) as error:
            self.convert(result)
        self.assertEqual(error.exception.code, "strategy_state_incomplete")

    def test_positions_are_relative_visual_order_not_raw_list_index_or_gapped_ui_slot(self):
        value = self.two_card_hand()
        rows = value["snapshot"]["visible"]["hand"]["local_hand"]["cards"]
        rows[0]["ui_position"], rows[1]["ui_position"] = 3, 1
        expected = [rows[1]["entity_id"], rows[0]["entity_id"]]
        frame = self.convert(value)
        self.assertEqual(frame.observation["self"]["hand_entity_ids"], expected)
        entities = {row["entity_id"]: row for row in frame.observation["entities"]}
        self.assertEqual([entities[entity_id]["position"] for entity_id in expected], [0, 1])

    def test_duplicate_visual_positions_do_not_produce_an_actionable_frame(self):
        value = self.two_card_hand()
        rows = value["snapshot"]["visible"]["hand"]["local_hand"]["cards"]
        rows[1]["ui_position"] = rows[0]["ui_position"]
        with self.assertRaises(p.DecisionError):
            self.convert(value)

    def test_terminal_result_does_not_require_decision_only_zone_readers_to_remain_active(self):
        value = native_fixture()
        visible = value["snapshot"]["visible"]
        visible["dynamic"]["model_state"]["name"] = "COMPLETE"
        visible["dynamic"]["player_states"] = {"local": {"name": "WON"}, "opponent": {"name": "LOST"}}
        visible["hand"]["local_hand"] = None
        visible["public_board"]["boards"] = {}
        frame = self.convert(value)
        self.assertEqual(frame.observation["phase"], "terminal")
        self.assertEqual(frame.outcome, "win")
        self.assertFalse(frame.observation_complete)
        self.assertEqual(frame.candidates, [])
        with self.assertRaises(p.DecisionError):
            observations.require_complete(frame)

    def test_inconsistent_terminal_player_results_are_still_rejected(self):
        value = native_fixture()
        value["snapshot"]["visible"]["dynamic"].update(model_state={"name": "COMPLETE"},
            player_states={"local": {"name": "WON"}, "opponent": {"name": "WON"}})
        with self.assertRaises(p.DecisionError):
            self.convert(value)

    def test_mandatory_choice_offers_only_exact_current_visible_entities(self):
        result = native_fixture()
        rich = result["snapshot"]["strategy"]
        entity_id = rich["self"]["hand_entity_ids"][0]
        rich["choice_entity_ids"] = [entity_id]
        result["snapshot"]["visible"]["legal_options"]["choices"] = {
            "choice_type_name": "GENERAL", "choice_id": 201, "source_entity_id": None,
            "count_min": 1, "count_max": 1, "entities": {"source_count": 1}}
        frame = self.convert(result)
        self.assertEqual(frame.candidates, [{"kind": "choose", "choice_id": 201, "entity_ids": [entity_id]}])

    def test_public_history_retains_known_identity_not_hidden_hand_tracking(self):
        previous = observations.from_request(example("decision-request"))
        changed = deepcopy(previous.observation)
        changed["opponent"]["hand_count"] -= 1
        enemy = next(row for row in changed["entities"] if row["controller"] == "opponent" and row["zone"] == "hero")
        enemy["attributes"]["health"] -= 1
        changed = p.new_observation(changed, "new-public-frame", changed["observed_at_ms"] + 1)
        current = replace(previous, observation=changed)
        history = observations.History()
        history.observed(previous, current)
        events = history.window()["events"]
        self.assertTrue(any(event["card_ids"] == [enemy["card_id"]] for event in events))
        self.assertTrue(any(change["field"] == "opponent_hand_count" for event in events for change in event["changes"]))
        request = observations.request_for(current, "session", "match", 1, history.window())
        p.validate_request(request)
        self.assertNotIn("known_hand", request["observation"]["opponent"])
