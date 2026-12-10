"""Focused unit tests for compact_player_view_v2 and warrior_llm_v5."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mono_gameplay import decision_protocol_v1 as p, decision_protocol_v2 as wire
from mono_gameplay import policy_api as sp, policy_service, service_stack
from mono_gameplay.policies import compact_player_view_v1 as v1
from mono_gameplay.policies import compact_player_view_v2 as v2
from mono_gameplay.policies.cannon_warrior import beam
from mono_gameplay.policies.cannon_warrior import llm_compact as compact_v3
from mono_gameplay.policies.cannon_warrior import llm_guided as guided_v4
from mono_gameplay.policies.cannon_warrior import llm_tactical as tactical_v5
from tests.test_warrior_compact_llm_policy import _evidence
from tests.test_warrior_guided_llm_policy import V3_DESCRIPTOR_SHA256, V3_PROMPT_SHA256
from tests.test_warrior_llm_policy import _choice_request


V4_PROMPT_SHA256 = "9371f80f19a33c6b503ede41f69720a4457e598b7ed2ba346f0563699f64160f"
V4_DESCRIPTOR_SHA256 = "bed10f8eb579a61d889373b9e32edd880aa30e9b5b6664e6648a3fd062e00b96"
V5_PROMPT_SHA256 = "37400a73d2fd907881fe50f7392c0117a8bc0a1155887fb97cde4be81cd3d16e"
V5_DESCRIPTOR_SHA256 = "03e00daa3417de4ad4c454ef0ebdc6a316c497212ef50e0bde5790276da4dadf"


def _response(pick: int, reason: str = "合法选择") -> dict:
    return {
        "status": "completed",
        "output": [{
            "type": "message",
            "content": [{
                "type": "output_text",
                "text": p.canonical({"pick": pick, "reason": reason}).decode(),
            }],
        }],
    }


class CompactPlayerViewV2AndTacticalV5Tests(unittest.TestCase):
    def test_v1_and_v2_schemas_coexist_and_v3_v4_identities_remain_pinned(self):
        self.assertEqual(v1.INPUT_SCHEMA, "compact_player_view_v1")
        self.assertEqual(v2.INPUT_SCHEMA, "compact_player_view_v2")
        self.assertEqual(
            hashlib.sha256(compact_v3.SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
            V3_PROMPT_SHA256,
        )
        self.assertEqual(
            hashlib.sha256(guided_v4.SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
            V4_PROMPT_SHA256,
        )
        d3 = compact_v3.WarriorCompactLLMPolicy(transport=lambda _p, _t: {}).descriptor()
        d4 = guided_v4.WarriorGuidedLLMPolicy(transport=lambda _p, _t: {}).descriptor()
        d5 = tactical_v5.WarriorTacticalLLMPolicy(transport=lambda _p, _t: {}).descriptor()
        self.assertEqual(d3.artifact_sha256, V3_DESCRIPTOR_SHA256)
        self.assertEqual(d4.artifact_sha256, V4_DESCRIPTOR_SHA256)
        self.assertEqual(d5.artifact_sha256, V5_DESCRIPTOR_SHA256)
        self.assertEqual(tactical_v5.SYSTEM_PROMPT_SHA256, V5_PROMPT_SHA256)
        self.assertEqual(d3.config["input_schema"], "compact_player_view_v1")
        self.assertEqual(d4.config["input_schema"], "compact_player_view_v1")
        self.assertEqual(d5.config["input_schema"], "compact_player_view_v2")
        self.assertNotEqual(d5.artifact_sha256, d4.artifact_sha256)

    def test_v2_closes_overload_fatigue_transform_silence_controller_and_resume_events(self):
        req, _ = _choice_request()
        inp = sp.PolicyInput.from_request(req)
        inp.snapshot["history"] = {
            "from_seq": 1,
            "to_seq": 4,
            "events": [
                {
                    "seq": 1,
                    "turn": 4,
                    "observed_at_ms": 1,
                    "observation_id": "prev",
                    "kind": "public_change",
                    "actor": "opponent",
                    "entity_ids": [],
                    "card_ids": [],
                    "action": None,
                    "changes": [
                        {"entity_id": None, "field": "opponent_overload_locked", "before": 0, "after": 2},
                        {"entity_id": None, "field": "opponent_overload_next_turn", "before": 2, "after": 1},
                        {"entity_id": None, "field": "self_fatigue", "before": 0, "after": 1},
                        {"entity_id": None, "field": "opponent_fatigue", "before": 0, "after": 2},
                    ],
                },
                {
                    "seq": 2,
                    "turn": 5,
                    "observed_at_ms": 2,
                    "observation_id": "cur1",
                    "kind": "public_change",
                    "actor": "self",
                    "entity_ids": [70],
                    "card_ids": ["DERIVED_DG_1"],
                    "action": None,
                    "changes": [
                        {"entity_id": 70, "field": "card_id", "before": "DERIVED_DG_2", "after": "DERIVED_DG_1"},
                        {"entity_id": 70, "field": "silenced", "before": False, "after": True},
                        {"entity_id": 70, "field": "controller", "before": "opponent", "after": "self"},
                        {"entity_id": 70, "field": "charges", "before": 2, "after": 1},
                        {"entity_id": 70, "field": "health", "before": None, "after": 4},
                    ],
                },
                {
                    "seq": 3,
                    "turn": 5,
                    "observed_at_ms": 3,
                    "observation_id": "cur2",
                    "kind": "choice_opened",
                    "actor": "self",
                    "entity_ids": [],
                    "card_ids": ["DERIVED_DG_1"],
                    "action": None,
                    "changes": [],
                },
                {
                    "seq": 4,
                    "turn": 5,
                    "observed_at_ms": 4,
                    "observation_id": "cur3",
                    "kind": "controller_resumed",
                    "actor": "self",
                    "entity_ids": [],
                    "card_ids": [],
                    "action": None,
                    "changes": [],
                },
            ],
        }
        with self.assertRaises(p.DecisionError) as v1_err:
            v1.build_compact_request(inp, list(inp.legal_actions), adapter_evidence=_evidence())
        self.assertEqual(v1_err.exception.code, "strategy_state_incomplete")

        built = v2.build_compact_request(inp, list(inp.legal_actions), adapter_evidence=_evidence()).value
        self.assertEqual(
            set(built),
            {"context", "state", "entities", "cards", "history", "choice", "options", "quality"},
        )
        prev_events = [row["resource"] for row in built["history"]["previous_turn"]]
        self.assertEqual(
            prev_events,
            ["overload_locked", "overload_next_turn", "fatigue", "fatigue"],
        )
        cur_events = [row["event"] for row in built["history"]["current_turn"]]
        self.assertEqual(
            cur_events,
            [
                "card_change",
                "silenced_change",
                "controller_change",
                "charges_change",
                "health_change",
                "choice_opened",
                "controller_resumed",
            ],
        )
        card_change = built["history"]["current_turn"][0]
        self.assertIn(card_change["from_card"], built["cards"])
        self.assertIn(card_change["to_card"], built["cards"])

    def test_orthogonal_effort_and_max_output_tokens_in_v5_and_services(self):
        req, _ = _choice_request()
        calls = []

        def transport(payload, _timeout):
            calls.append(payload)
            return _response(1, "分步合力最优")

        with tempfile.TemporaryDirectory() as root:
            policy = tactical_v5.WarriorTacticalLLMPolicy(
                model="gpt-synthetic",
                reasoning_effort="low",
                max_output_tokens=1536,
                transport=transport,
                diagnostics_dir=Path(root),
                evidence_provider=lambda _inp: _evidence(),
            )
            decision = policy.decide(sp.PolicyInput.from_request(req))
            diag = json.loads(next(Path(root).glob("llm-call-*.json")).read_text())

        self.assertEqual(calls[0]["reasoning"], {"effort": "low"})
        self.assertEqual(calls[0]["max_output_tokens"], 1536)
        self.assertEqual(diag["reasoning_effort"], "low")
        self.assertEqual(diag["max_output_tokens"], 1536)
        self.assertEqual(decision.metadata["reasoning_effort"], "low")
        self.assertEqual(decision.metadata["max_output_tokens"], 1536)
        self.assertEqual(decision.metadata["input_schema"], "compact_player_view_v2")

        with tempfile.TemporaryDirectory(dir="local") as tmp:
            cat_dir = Path(tmp).resolve()
            # Pre-create an existing v4 none journal; selecting v4 under default v5(low, 1536) must not contaminate v4!
            v4_dir = cat_dir / "policy-catalog/warrior_llm_v4"
            policy_service.PolicyServiceState(
                v4_dir,
                "warrior_llm_v4",
                llm_model="gpt-synthetic",
                llm_reasoning_effort="none",
            )
            catalog = policy_service.PolicyCatalog(
                cat_dir,
                default_backend="warrior_llm_v5",
                llm_model="gpt-synthetic",
                llm_reasoning_effort="low",
                llm_max_output_tokens=1536,
            )
            v5_state = catalog.select("warrior_llm_v5")
            self.assertEqual(v5_state.marker["config"]["reasoning_effort"], "low")
            self.assertEqual(v5_state.marker["config"]["max_output_tokens"], 1536)
            v4_state = catalog.select("warrior_llm_v4")
            self.assertEqual(v4_state.marker["config"]["reasoning_effort"], "none")
            _, reopened = catalog.reopen(v5_state.store.directory, v5_state.marker)
            self.assertEqual(reopened.marker, v5_state.marker)

        parsed = service_stack.build_parser().parse_args([
            "start",
            "--policy",
            "warrior_llm_v5",
            "--llm-reasoning-effort",
            "low",
            "--llm-max-output-tokens",
            "2048",
        ])
        self.assertEqual(parsed.policy, "warrior_llm_v5")
        self.assertEqual(parsed.llm_reasoning_effort, "low")
        self.assertEqual(parsed.llm_max_output_tokens, 2048)

        with self.assertRaises(p.DecisionError):
            sp.resolve_policy("warrior_llm_v4", llm_max_output_tokens=1024)

    def test_incomplete_response_and_tight_dispatch_guard_fall_back_to_beam(self):
        req, _ = _choice_request()
        selected_id = req["payload"]["snapshot"]["legal_actions"][0]["candidate_id"]
        beam_decision = sp.PolicyDecision.act(
            selected_id,
            reason="synthetic beam choice",
            metadata={"generator_kind": "beam_search"},
        )

        def incomplete_transport(_payload, _timeout):
            return {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [{"type": "reasoning"}],
            }

        policy = tactical_v5.WarriorTacticalLLMPolicy(
            transport=incomplete_transport,
            evidence_provider=lambda _inp: _evidence(),
        )
        with patch.object(beam.WarriorBeamPolicy, "decide", return_value=beam_decision):
            dec = policy.decide(sp.PolicyInput.from_request(req))
        self.assertEqual(dec.metadata["generator_kind"], "beam_fallback")
        self.assertEqual(dec.metadata["failure"], "incomplete_max_output_tokens")

        tight_req = deepcopy(req)
        tight_req["decision_budget_ms"] = 1750  # 1750 - 1600 = 150ms < MIN_CALL_BUDGET_MS (250ms)
        never_called = tactical_v5.WarriorTacticalLLMPolicy(
            transport=lambda _p, _t: (_ for _ in ()).throw(AssertionError("must not call LLM")),
        )
        with patch.object(beam.WarriorBeamPolicy, "decide", return_value=beam_decision):
            tight_dec = never_called.decide(sp.PolicyInput.from_request(tight_req))
        self.assertEqual(tight_dec.metadata["generator_kind"], "beam_fallback")
        self.assertEqual(tight_dec.metadata["failure"], "budget_150ms")

    def test_tactical_v5_prompt_covers_friendly_fire_multi_attacker_and_ordering_rules(self):
        prompt = tactical_v5.SYSTEM_PROMPT
        for expected in (
            "火炮战战术指南（v5）",
            "六步决策清单",
            "严禁友军误伤",
            "烈火炙烤",
            "手持火炮",
            "炸药工程师",
            "多随从分步合力交换",
            "三只可攻击1/1突袭小鸭子面对敌方3/3嘲讽",
            "choice.candidates尚未进入state.me.hand",
            "options是唯一动作域",
        ):
            self.assertIn(expected, prompt)

    def test_non_object_json_and_malformed_incomplete_trigger_beam_fallback(self):
        req, _ = _choice_request()
        selected_id = req["payload"]["snapshot"]["legal_actions"][0]["candidate_id"]
        beam_decision = sp.PolicyDecision.act(
            selected_id,
            reason="synthetic beam choice",
            metadata={"generator_kind": "beam_search"},
        )
        bad_envelopes = [
            ({"status": "incomplete", "incomplete_details": "max_output_tokens"}, "incomplete_response"),
            ({"output": "not-a-list"}, "missing_output"),
            ({"output": [{"content": [{"type": "output_text", "text": "null"}]}]}, "invalid_output"),
            ({"output": [{"content": [{"type": "output_text", "text": '["pick","reason"]'}]}]}, "invalid_output"),
        ]
        for envelope, expected_failure in bad_envelopes:
            with self.subTest(failure=expected_failure, envelope=envelope):
                policy = tactical_v5.WarriorTacticalLLMPolicy(
                    transport=lambda _p, _t, env=envelope: env,
                    evidence_provider=lambda _inp: _evidence(),
                )
                with patch.object(beam.WarriorBeamPolicy, "decide", return_value=beam_decision):
                    dec = policy.decide(sp.PolicyInput.from_request(req))
                self.assertEqual(dec.metadata["generator_kind"], "beam_fallback")
                self.assertEqual(dec.metadata["failure"], expected_failure)

    def test_departed_action_effect_entity_and_catalog_override_isolation(self):
        req, _ = _choice_request()
        inp = sp.PolicyInput.from_request(req)
        inp.snapshot["history"] = {
            "from_seq": 1,
            "to_seq": 1,
            "events": [{
                "seq": 1,
                "turn": 5,
                "observed_at_ms": 1,
                "observation_id": "cur",
                "kind": "action_effect",
                "actor": "self",
                "entity_ids": [999],
                "card_ids": ["DERIVED_DG_1"],
                "action": {"kind": "trade", "source_entity_id": 999},
                "changes": [],
            }],
        }
        built = v2.build_compact_request(inp, list(inp.legal_actions), adapter_evidence=_evidence())
        self.assertEqual(built.value["history"]["current_turn"][0]["event"], "action")

        with tempfile.TemporaryDirectory(dir="local") as tmp:
            cat_dir = Path(tmp).resolve()
            with self.assertRaises(p.DecisionError):
                policy_service.PolicyCatalog(cat_dir, llm_max_output_tokens=0)
            cat_random = policy_service.PolicyCatalog(
                cat_dir,
                default_backend="random",
                llm_reasoning_effort="low",
                llm_max_output_tokens=1536,
            )
            # v4 does not support max_output_tokens, so overrides must not split onto v4
            self.assertEqual(cat_random.select("warrior_llm_v4").marker["config"]["reasoning_effort"], "none")
            v5_state = cat_random.select("warrior_llm_v5")
            self.assertEqual(v5_state.marker["config"]["reasoning_effort"], "low")
            self.assertEqual(v5_state.marker["config"]["max_output_tokens"], 1536)

    def test_chat_completions_auto_endpoint_fenced_or_minimal_json_and_extended_timeout(self):
        req, _ = _choice_request()
        req["decision_budget_ms"] = 20000
        captured_payloads = []
        responses = [
            {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": '```json\n{"pick": 0, "reason": "fenced gemini pick"}\n```'},
                }],
            },
            {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": '{"pick":0}'},
                }],
            },
            {
                "choices": [{
                    "finish_reason": "length",
                    "message": {"content": '{"pick":'},
                }],
            },
        ]

        def chat_transport(payload, _timeout):
            captured_payloads.append(payload)
            return responses.pop(0)

        pol = tactical_v5.WarriorTacticalLLMPolicy(
            model="gemini-2.5-pro",
            reasoning_effort="low",
            max_output_tokens=2048,
            timeout_ms=18000,
            transport=chat_transport,
            evidence_provider=lambda _inp: _evidence(),
        )
        self.assertEqual(pol.endpoint, "http://127.0.0.1:5001/v1/chat/completions")
        d1 = pol.decide(sp.PolicyInput.from_request(req))
        self.assertEqual(d1.status, "act")
        self.assertIn("fenced gemini pick", d1.reason)
        self.assertIn("messages", captured_payloads[0])
        self.assertEqual(captured_payloads[0]["reasoning_effort"], "low")
        self.assertEqual(captured_payloads[0]["max_completion_tokens"], 2048)
        self.assertEqual(
            captured_payloads[0]["tool_choice"],
            {"type": "function", "function": {"name": "hearthstone_compact_pick"}},
        )

        d2 = pol.decide(sp.PolicyInput.from_request(req))
        self.assertEqual(d2.status, "act")

        selected_id = req["payload"]["snapshot"]["legal_actions"][0]["candidate_id"]
        beam_decision = sp.PolicyDecision.act(
            selected_id, reason="beam", metadata={"generator_kind": "beam_search"},
        )
        with patch.object(beam.WarriorBeamPolicy, "decide", return_value=beam_decision):
            d3 = pol.decide(sp.PolicyInput.from_request(req))
        self.assertEqual(d3.metadata["generator_kind"], "beam_fallback")
        self.assertEqual(d3.metadata["failure"], "incomplete_max_output_tokens")


if __name__ == "__main__":
    unittest.main()
