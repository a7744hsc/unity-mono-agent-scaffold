import json
from pathlib import Path
import tempfile
import unittest

from mono_gameplay import decision_protocol_v1 as p, policy_api as sp
from mono_gameplay import policy_service
from mono_gameplay.policies.cannon_warrior import llm_basic as pure
from tests.test_warrior_beam_policy import (
    _base_heroes,
    _card_def,
    _entity,
    _make_v2_request,
)


def _choice_request():
    ents, cats = _base_heroes()
    ents.extend([
        _entity(70, "DERIVED_DG_1", "choice", 0, "self", "minion", cost=3, atk=4, hp=4),
        _entity(71, "DERIVED_DG_2", "choice", 1, "self", "minion", cost=5, atk=6, hp=6),
    ])
    cats.extend([
        _card_def("DERIVED_DG_1", "minion", cost=3, atk=4, hp=4),
        _card_def("DERIVED_DG_2", "minion", cost=5, atk=6, hp=6),
    ])
    choice = {
        "choice_id": 9,
        "kind": "general_single",
        "source_entity_id": None,
        "min_selections": 1,
        "max_selections": 1,
        "candidate_entity_ids": [70, 71],
    }
    actions = [
        {"kind": "choose", "choice_id": 9, "entity_ids": [70]},
        {"kind": "choose", "choice_id": 9, "entity_ids": [71]},
    ]
    return _make_v2_request(
        phase="choice",
        mana=4,
        entities=ents,
        self_board=[],
        opp_board=[],
        self_hand=[],
        actions=actions,
        catalog_cards=cats,
        choice=choice,
    ), actions


class WarriorLLMPolicyTests(unittest.TestCase):
    def test_multi_candidate_decision_uses_llm_without_beam_filtering(self):
        req, actions = _choice_request()
        offered = req["payload"]["snapshot"]["legal_actions"]
        selected_id = offered[1]["candidate_id"]
        calls = []

        def transport(payload, timeout):
            calls.append((payload, timeout))
            return {
                "output": [{
                    "content": [{
                        "type": "output_text",
                        "text": p.canonical({
                            "candidate_id": selected_id,
                            "reason": "Choose the larger visible minion.",
                        }).decode(),
                    }],
                }],
            }

        policy = pure.WarriorLLMPolicy(seed=7, timeout_ms=1800, transport=transport)
        response = sp.execute_policy_request(policy, req)
        self.assertEqual(response["actions"][0]["action"], actions[1])
        self.assertIn("llm(pure_llm:choice)", response["reason"])
        self.assertEqual(len(calls), 1)
        payload, timeout = calls[0]
        self.assertEqual(timeout, 1.8)
        self.assertIn("primary bounded Hearthstone decision policy", payload["input"][0]["content"][0]["text"])
        model_input = json.loads(payload["input"][1]["content"][0]["text"])
        self.assertEqual(model_input["schema_version"], pure.INPUT_SCHEMA)
        self.assertEqual(
            [row["candidate_id"] for row in model_input["candidates"]],
            [row["candidate_id"] for row in offered],
        )

    def test_single_candidate_does_not_call_llm(self):
        ents, cats = _base_heroes()
        req = _make_v2_request(
            mana=0,
            entities=ents,
            self_board=[],
            opp_board=[],
            self_hand=[],
            actions=[{"kind": "end_turn"}],
            catalog_cards=cats,
        )

        def unexpected_transport(_payload, _timeout):
            raise AssertionError("single candidate must not call LLM")

        policy = pure.WarriorLLMPolicy(seed=1, transport=unexpected_transport)
        response = sp.execute_policy_request(policy, req)
        self.assertEqual(response["actions"][0]["action"], {"kind": "end_turn"})
        self.assertIn("deterministic_single", response["reason"])

    def test_timeout_uses_one_seeded_legal_fallback(self):
        req, actions = _choice_request()
        calls = []

        def timeout_transport(_payload, _timeout):
            calls.append(True)
            raise TimeoutError("synthetic timeout")

        policy = pure.WarriorLLMPolicy(seed=11, timeout_ms=900, transport=timeout_transport)
        first = sp.execute_policy_request(policy, req)
        second = sp.execute_policy_request(pure.WarriorLLMPolicy(
            seed=11,
            timeout_ms=900,
            transport=timeout_transport,
        ), req)
        self.assertEqual(first["actions"][0]["action"], second["actions"][0]["action"])
        self.assertIn(first["actions"][0]["action"], actions)
        self.assertIn("llm_fallback(pure_llm:choice,timeout)", first["reason"])
        self.assertEqual(len(calls), 2)

    def test_descriptor_marks_llm_primary_and_not_beam_search(self):
        descriptor = pure.WarriorLLMPolicy(seed=5, transport=lambda _p, _t: {}).descriptor()
        self.assertEqual(descriptor.name, "warrior_llm")
        self.assertEqual(descriptor.version, pure.VERSION)
        self.assertEqual(descriptor.backend_kind, "llm")
        self.assertEqual(descriptor.config["selector"], "llm_for_every_multi_candidate_decision")
        self.assertNotIn("beam_width", descriptor.config)

    def test_policy_service_resolves_registered_pure_llm_policy(self):
        with tempfile.TemporaryDirectory() as root:
            state = policy_service.PolicyServiceState(Path(root), "warrior_llm", seed=3)
        self.assertEqual(state.marker["name"], "warrior_llm")
        self.assertEqual(state.marker["policy"], pure.VERSION)
        self.assertEqual(state.marker["backend_kind"], "llm")


if __name__ == "__main__":
    unittest.main()
