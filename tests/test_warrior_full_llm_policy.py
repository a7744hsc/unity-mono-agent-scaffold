import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mono_gameplay import decision_protocol_v1 as p, decision_protocol_v2 as wire, policy_api as sp
from mono_gameplay import policy_service
from mono_gameplay.policies.cannon_warrior import beam
from mono_gameplay.policies.cannon_warrior import llm_full as full
from tests.test_warrior_llm_policy import _choice_request


class WarriorFullLLMPolicyTests(unittest.TestCase):
    def test_multi_candidate_prompt_contains_full_normalized_player_view(self):
        req, actions = _choice_request()
        snapshot = req["payload"]["snapshot"]
        turn = snapshot["state"]["observation"]["turn"]
        fire_card = next(iter(beam.FIRE_SPELL_IDS))
        snapshot["history"] = {
            "from_seq": 1,
            "to_seq": 1,
            "events": [{
                "seq": 1,
                "turn": turn,
                "observed_at_ms": 1,
                "observation_id": "observation-fire",
                "kind": "action_effect",
                "actor": "self",
                "entity_ids": [99],
                "card_ids": [fire_card],
                "action": {"kind": "cast_spell", "source_entity_id": 99, "target_entity_id": None},
                "changes": [],
            }],
        }
        snapshot["context"]["decision_fingerprint"] = wire.snapshot_fingerprint(snapshot)
        for candidate in snapshot["legal_actions"]:
            candidate["candidate_id"] = wire.candidate_id(snapshot["context"], candidate["action"])
        offered = snapshot["legal_actions"]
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
                            "reason": "Use the larger supplied choice.",
                        }).decode(),
                    }],
                }],
            }

        policy = full.WarriorFullLLMPolicy(seed=7, timeout_ms=1800, transport=transport)
        response = sp.execute_policy_request(policy, req)
        self.assertEqual(response["actions"][0]["action"], actions[1])
        self.assertEqual(len(calls), 1)
        payload, timeout = calls[0]
        self.assertEqual(timeout, 1.8)
        self.assertIn("complete normalized player-view state", payload["input"][0]["content"][0]["text"])
        model_input = json.loads(payload["input"][1]["content"][0]["text"])
        self.assertEqual(model_input["schema_version"], full.INPUT_SCHEMA)
        self.assertIn("player_view_state", model_input)
        self.assertIn("public_history", model_input)
        self.assertIn("observation_quality", model_input)
        self.assertIn("snapshot_consistency", model_input)
        self.assertIn("control_quality", model_input)
        self.assertGreaterEqual(
            len(model_input["player_view_state"]["observation"]["entities"]),
            len(snapshot["state"]["observation"]["entities"]),
        )
        self.assertTrue(model_input["derived_public_facts"]["fire_spell_played_this_turn"])
        self.assertEqual(
            [row["candidate_id"] for row in model_input["candidates"]],
            [row["candidate_id"] for row in offered],
        )
        self.assertEqual(policy.descriptor().config["input_schema"], full.INPUT_SCHEMA)

    def test_timeout_uses_beam_fallback_instead_of_random_policy_fallback(self):
        req, _ = _choice_request()
        selected_id = req["payload"]["snapshot"]["legal_actions"][0]["candidate_id"]

        def timeout_transport(_payload, _timeout):
            raise TimeoutError("synthetic timeout")

        beam_decision = sp.PolicyDecision.act(
            selected_id,
            reason="synthetic beam choice",
            metadata={"generator_kind": "beam_search"},
        )
        policy = full.WarriorFullLLMPolicy(seed=11, timeout_ms=900, transport=timeout_transport)
        with patch.object(beam.WarriorBeamPolicy, "decide", return_value=beam_decision) as fallback:
            decision = policy.decide(sp.PolicyInput.from_request(req))
        fallback.assert_called_once()
        self.assertEqual(decision.steps[0].candidate_id, selected_id)
        self.assertIn("beam_fallback(pure_llm_v2:choice,timeout)", decision.reason)
        self.assertEqual(decision.metadata["generator_kind"], "beam_fallback")

    def test_descriptor_marks_full_state_schema_and_beam_fallback(self):
        descriptor = full.WarriorFullLLMPolicy(seed=5, transport=lambda _p, _t: {}).descriptor()
        self.assertEqual(descriptor.name, "warrior_llm_v2")
        self.assertEqual(descriptor.version, full.VERSION)
        self.assertEqual(descriptor.config["input_schema"], full.INPUT_SCHEMA)
        self.assertEqual(descriptor.config["selector"], "llm_full_normalized_player_view")
        self.assertEqual(descriptor.config["fallback"], beam.VERSION)

    def test_policy_service_resolves_registered_full_llm_policy(self):
        with tempfile.TemporaryDirectory() as root:
            state = policy_service.PolicyServiceState(Path(root), "warrior_llm_v2", seed=3)
        self.assertEqual(state.marker["name"], "warrior_llm_v2")
        self.assertEqual(state.marker["policy"], full.VERSION)
        self.assertEqual(state.marker["backend_kind"], "llm")


if __name__ == "__main__":
    unittest.main()
