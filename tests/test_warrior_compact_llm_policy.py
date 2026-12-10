from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mono_gameplay import decision_protocol_v1 as p, policy_api as sp, policy_service
from mono_gameplay import service_stack
from mono_gameplay.policies import compact_player_view_v2 as v2
from mono_gameplay.policies.cannon_warrior import beam
from mono_gameplay.policies.cannon_warrior import llm_compact as compact
from tests.test_warrior_beam_policy import (
    _base_heroes,
    _card_def,
    _entity,
    _make_v2_request,
)
from tests.test_warrior_llm_policy import _choice_request


def _evidence(*, tracking: str = "count_only") -> dict:
    value = {
        "format": "standard",
        "going_first": False,
        "classes": {
            "self": {"original": "warrior", "current": "warrior"},
            "opponent": {"original": "mage", "current": "mage"},
        },
        "hero_power": {
            "11": {
                "disabled": False,
                "activations_this_turn": 0,
                "activations_this_game": 2,
                "uses_remaining": 1,
            },
        },
    }
    if tracking != "count_only":
        unknown = 0 if tracking == "exact" else 3
        value["deck"] = {
            "self": {
                "tracking": tracking,
                "remaining": [{"card_id": "HERO_01bp", "count": 18 - unknown}],
                "known_added": [],
                "unknown_count": unknown,
            },
        }
    return value


class WarriorCompactLLMPolicyTests(unittest.TestCase):
    def test_compact_request_uses_short_pick_and_local_candidate_mapping(self):
        req, actions = _choice_request()
        calls = []

        def transport(payload, timeout):
            calls.append((payload, timeout))
            return {
                "output": [{
                    "content": [{
                        "type": "output_text",
                        "text": p.canonical({
                            "pick": 1,
                            "reason": "选择当前可见的较大随从。",
                        }).decode(),
                    }],
                }],
            }

        policy = compact.WarriorCompactLLMPolicy(
            seed=7,
            timeout_ms=1800,
            transport=transport,
            evidence_provider=lambda _inp: _evidence(),
        )
        response = sp.execute_policy_request(policy, req)
        self.assertEqual(response["actions"][0]["action"], actions[1])
        self.assertEqual(len(calls), 1)
        payload, timeout = calls[0]
        self.assertEqual(timeout, 1.8)
        self.assertIn("只返回pick=option.index", payload["input"][0]["content"][0]["text"])
        model_input = json.loads(payload["input"][1]["content"][0]["text"])
        self.assertEqual(
            set(model_input),
            {"context", "state", "entities", "cards", "history", "choice", "options", "quality"},
        )
        self.assertEqual([row["index"] for row in model_input["options"]], [0, 1])
        self.assertEqual(len(model_input["choice"]["candidates"]), 2)
        self.assertNotIn("candidate_id", payload["input"][1]["content"][0]["text"])
        self.assertIn("state.me.deck.remaining", model_input["quality"]["gaps"])
        self.assertLess(len(p.canonical(model_input)), 15 * 1024)
        self.assertEqual(response["reason"].split(" -> ", 1)[1].split(":", 1)[0], response["actions"][0]["candidate_id"])

    def test_builder_closes_dynamic_cards_entities_and_unknown_public_effects(self):
        entities, cards = _base_heroes()
        aura = _entity(
            30,
            "SYN_AURA",
            "play",
            0,
            "self",
            "minion",
            atk=2,
            hp=2,
            attacks_remaining=1,
        )
        aura.update(
            definition_source="dynamic",
            effective_name="动态光环",
            effective_text="你的其他随从拥有+1/+1。",
            effective_classes=["warrior"],
            effective_tribes=["pirate"],
        )
        target = _entity(
            31,
            "SYN_TARGET",
            "play",
            1,
            "self",
            "minion",
            atk=3,
            hp=3,
            attacks_remaining=1,
        )
        target["effects"] = [{
            "source_entity_id": 30,
            "card_id": "SYN_AURA",
            "definition_source": "dynamic",
            "text": "你的其他随从拥有+1/+1。",
            "counters": {"attack": 1, "health": 1},
        }]
        entities.extend([aura, target])
        cards.extend([
            _card_def("SYN_AURA", "minion", cost=2, atk=1, hp=1, text="基础文本"),
            _card_def("SYN_TARGET", "minion", cost=3, atk=2, hp=2),
        ])
        req = _make_v2_request(
            mana=5,
            entities=entities,
            self_board=[30, 31],
            opp_board=[],
            self_hand=[],
            actions=[
                {"kind": "attack", "source_entity_id": 31, "target_entity_id": 20},
                {"kind": "end_turn"},
            ],
            catalog_cards=cards,
        )
        inp = sp.PolicyInput.from_request(req)
        result = compact.build_compact_request(
            inp,
            list(inp.legal_actions),
            adapter_evidence=_evidence(),
        ).value
        dynamic_card = result["cards"][result["entities"]["30"]["card"]]
        self.assertEqual(dynamic_card["name"], "动态光环")
        self.assertEqual(dynamic_card["text"], "你的其他随从拥有+1/+1。")
        self.assertEqual(dynamic_card["definition_source"], "dynamic")
        effect = result["entities"]["31"]["effects"][0]
        self.assertEqual(effect["kind"], "unknown_public_effect")
        self.assertEqual(effect["source_entity"], 30)
        self.assertEqual(effect["text"], "你的其他随从拥有+1/+1。")
        self.assertIn("30", result["entities"])

    def test_static_definition_source_preserves_each_instances_current_text(self):
        entities, cards = _base_heroes()
        card_id = "SYN_REMAINDER"
        base_text = "Deal 8 damage to a damaged minion."
        texts = [
            "Deal 2 damage to a damaged minion.", "Deal 1 damage to a damaged minion.",
            base_text, "", "Deal 2 damage to a damaged minion.",
        ]
        for eid, text in enumerate(texts, 30):
            entity = _entity(eid, card_id, "hand", eid - 30, "self", "spell", cost=1)
            if eid != 32:
                entity.update(
                    definition_source="static", effective_name=card_id, effective_text=text,
                    effective_classes=["warrior"], effective_tribes=[],
                )
            entities.append(entity)
        entities.append(_entity(40, "SYN_TARGET", "play", 0, "opponent", "minion",
                                atk=8, hp=7, max_hp=9))
        cards.extend([
            _card_def(card_id, "spell", cost=1, text=base_text),
            _card_def("SYN_TARGET", "minion", atk=8, hp=9),
        ])
        request = _make_v2_request(
            entities=entities, catalog_cards=cards, self_hand=list(range(30, 35)),
            self_board=[], opp_board=[40], actions=[
                {"kind": "cast_spell", "source_entity_id": 30, "target_entity_id": 40},
                {"kind": "end_turn"},
            ],
        )
        inp = sp.PolicyInput.from_request(request)
        for build in (compact.build_compact_request, v2.build_compact_request):
            with self.subTest(builder=build.__module__):
                result = build(inp, list(inp.legal_actions)).value
                refs = [result["entities"][str(eid)]["card"] for eid in range(30, 35)]
                self.assertEqual([result["cards"][ref]["text"] for ref in refs], texts)
                self.assertEqual(len(set(refs)), 4)
                self.assertEqual(refs[0], refs[4])

    def test_action_union_preserves_placement_targets_and_multi_select(self):
        cases = [
            (
                {
                    "kind": "play_minion",
                    "source_entity_id": 5,
                    "target_entity_id": 9,
                    "placement": {"mode": "before_entity", "entity_id": 7, "side": "opponent"},
                },
                {
                    "kind": "play_minion",
                    "source": 5,
                    "target": 9,
                    "placement": {"mode": "before", "entity": 7, "side": "opponent"},
                },
            ),
            (
                {"kind": "mulligan", "choice_id": 2, "replace_entity_ids": [5, 6]},
                {"kind": "mulligan", "choice": 2, "replace": [5, 6]},
            ),
            (
                {"kind": "choose", "choice_id": 3, "entity_ids": [8], "ordered": True},
                {"kind": "choose", "choice": 3, "selected": [8], "ordered": True},
            ),
            (
                {
                    "kind": "select_entities",
                    "interaction_id": 4,
                    "entity_ids": [8, 9],
                    "ordered": True,
                    "confirm": True,
                },
                {
                    "kind": "select_entities",
                    "interaction": 4,
                    "selected": [8, 9],
                    "ordered": True,
                    "confirm": True,
                },
            ),
            (
                {
                    "kind": "activate_ability",
                    "interaction_id": 4,
                    "source_entity_id": 8,
                    "target_entity_id": 9,
                    "option_id": 12,
                    "quantity": 1,
                },
                {
                    "kind": "activate_ability",
                    "interaction": 4,
                    "source": 8,
                    "target": 9,
                    "ability": 12,
                    "quantity": 1,
                },
            ),
            (
                {
                    "kind": "select_target",
                    "interaction_id": 5,
                    "source_entity_id": 8,
                    "target_entity_id": 9,
                    "quantity": 1,
                },
                {
                    "kind": "select_target",
                    "interaction": 5,
                    "source": 8,
                    "target": 9,
                    "quantity": 1,
                },
            ),
        ]
        for action, expected in cases:
            with self.subTest(kind=action["kind"]):
                self.assertEqual(compact.compact_action(action), expected)

    def test_deck_tracking_quality_is_explicit_and_count_closed(self):
        req, _ = _choice_request()
        inp = sp.PolicyInput.from_request(req)
        for tracking in ("count_only", "partial", "exact"):
            with self.subTest(tracking=tracking):
                result = compact.build_compact_request(
                    inp,
                    list(inp.legal_actions),
                    adapter_evidence=_evidence(tracking=tracking),
                ).value
                deck = result["state"]["me"]["deck"]
                self.assertEqual(deck["tracking"], tracking)
                if tracking == "count_only":
                    self.assertNotIn("remaining", deck)
                    self.assertIn("state.me.deck.remaining", result["quality"]["gaps"])
                else:
                    self.assertEqual(
                        sum(row["count"] for row in deck["remaining"]) + deck["unknown_count"],
                        deck["count"],
                    )
                if tracking == "exact":
                    self.assertEqual(result["quality"], {"status": "complete", "gaps": []})

    def test_history_is_semantic_current_previous_turn_only(self):
        req, _ = _choice_request()
        inp = sp.PolicyInput.from_request(req)
        inp.snapshot["history"] = {
            "from_seq": 1,
            "to_seq": 3,
            "events": [
                {
                    "seq": 1,
                    "turn": 3,
                    "observed_at_ms": 1,
                    "observation_id": "old",
                    "kind": "public_change",
                    "actor": "opponent",
                    "entity_ids": [20],
                    "card_ids": ["HERO_08"],
                    "action": None,
                    "changes": [{"entity_id": 20, "field": "health", "before": 30, "after": 29}],
                },
                {
                    "seq": 2,
                    "turn": 4,
                    "observed_at_ms": 2,
                    "observation_id": "previous",
                    "kind": "entity_revealed",
                    "actor": "self",
                    "entity_ids": [70],
                    "card_ids": ["DERIVED_DG_1"],
                    "action": None,
                    "changes": [{"entity_id": 70, "field": "zone", "before": None, "after": "choice"}],
                },
                {
                    "seq": 3,
                    "turn": 5,
                    "observed_at_ms": 3,
                    "observation_id": "current",
                    "kind": "public_change",
                    "actor": "opponent",
                    "entity_ids": [20],
                    "card_ids": ["HERO_08"],
                    "action": None,
                    "changes": [{"entity_id": 20, "field": "health", "before": 20, "after": 14}],
                },
            ],
        }
        history = compact.build_compact_request(
            inp,
            list(inp.legal_actions),
            adapter_evidence=_evidence(),
        ).value["history"]
        self.assertEqual(history["previous_turn"][0]["event"], "reveal")
        self.assertEqual(history["current_turn"][0]["event"], "damage")
        self.assertEqual(history["current_turn"][0]["amount"], 6)
        self.assertEqual(len(history["previous_turn"]), 1)

    def test_missing_reference_and_indistinguishable_options_fail_closed(self):
        req, _ = _choice_request()
        inp = sp.PolicyInput.from_request(req)
        inp.snapshot["legal_actions"][0]["action"]["entity_ids"] = [999]
        with self.assertRaises(p.DecisionError) as missing:
            compact.build_compact_request(
                inp,
                list(inp.legal_actions),
                adapter_evidence=_evidence(),
            )
        self.assertEqual(missing.exception.code, "strategy_state_incomplete")

        inp = sp.PolicyInput.from_request(req)
        duplicate = deepcopy(inp.snapshot["legal_actions"][0])
        duplicate["candidate_id"] = "candidate-distinct-local-id"
        inp.snapshot["legal_actions"].append(duplicate)
        with self.assertRaises(p.DecisionError) as indistinguishable:
            compact.build_compact_request(
                inp,
                list(inp.legal_actions),
                adapter_evidence=_evidence(),
            )
        self.assertEqual(indistinguishable.exception.code, "strategy_state_incomplete")

    def test_missing_strategy_enhancements_are_quality_gaps_not_fallbacks(self):
        req, actions = _choice_request()
        calls = []

        def transport(payload, _timeout):
            calls.append(json.loads(payload["input"][1]["content"][0]["text"]))
            return {
                "output": [{
                    "content": [{
                        "type": "output_text",
                        "text": p.canonical({"pick": 1, "reason": "合法选择"}).decode(),
                    }],
                }],
            }

        policy = compact.WarriorCompactLLMPolicy(
            seed=11,
            transport=transport,
        )
        response = sp.execute_policy_request(policy, req)
        self.assertEqual(response["actions"][0]["action"], actions[1])
        self.assertEqual(len(calls), 1)
        model_input = calls[0]
        self.assertEqual(model_input["quality"]["status"], "partial")
        self.assertNotIn("format", model_input["context"])
        self.assertNotIn("going_first", model_input["context"])
        self.assertNotIn("original", model_input["state"]["me"]["class"])
        self.assertEqual(model_input["state"]["me"]["class"]["current"], "warrior")
        self.assertIn("context.format", model_input["quality"]["gaps"])
        self.assertIn("context.going_first", model_input["quality"]["gaps"])
        self.assertIn("state.me.class.original", model_input["quality"]["gaps"])
        self.assertIn("entities.11.activations_this_game", model_input["quality"]["gaps"])

    def test_out_of_range_pick_uses_beam_fallback(self):
        req, _ = _choice_request()
        selected_id = req["payload"]["snapshot"]["legal_actions"][0]["candidate_id"]

        def transport(_payload, _timeout):
            return {
                "output": [{
                    "content": [{
                        "type": "output_text",
                        "text": p.canonical({"pick": 99, "reason": "invalid"}).decode(),
                    }],
                }],
            }

        beam_decision = sp.PolicyDecision.act(
            selected_id,
            reason="synthetic beam choice",
            metadata={"generator_kind": "beam_search"},
        )
        policy = compact.WarriorCompactLLMPolicy(
            seed=11,
            transport=transport,
            evidence_provider=lambda _inp: _evidence(),
        )
        with patch.object(beam.WarriorBeamPolicy, "decide", return_value=beam_decision):
            decision = policy.decide(sp.PolicyInput.from_request(req))
        self.assertEqual(decision.metadata["failure"], "candidate_not_offered")
        self.assertEqual(decision.steps[0].candidate_id, selected_id)

    def test_descriptor_policy_service_and_stack_register_v3_without_changing_v2(self):
        descriptor = compact.WarriorCompactLLMPolicy(
            seed=5,
            transport=lambda _payload, _timeout: {},
        ).descriptor()
        self.assertEqual(descriptor.name, "warrior_llm_v3")
        self.assertEqual(descriptor.version, compact.VERSION)
        self.assertEqual(descriptor.config["fallback"], beam.VERSION)
        self.assertEqual(descriptor.config["input_schema"], compact.INPUT_SCHEMA)
        with tempfile.TemporaryDirectory() as root:
            state = policy_service.PolicyServiceState(Path(root), "warrior_llm_v3", seed=3)
        self.assertEqual(state.marker["name"], "warrior_llm_v3")
        self.assertEqual(state.marker["policy"], compact.VERSION)
        self.assertEqual(
            service_stack.build_parser().parse_args([
                "preflight",
                "--policy",
                "warrior_llm_v3",
            ]).policy,
            "warrior_llm_v3",
        )
        v2, _ = sp.resolve_policy("warrior_llm_v2", seed=3)
        self.assertEqual(v2.descriptor().name, "warrior_llm_v2")


if __name__ == "__main__":
    unittest.main()
