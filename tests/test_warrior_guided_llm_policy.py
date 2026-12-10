from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mono_gameplay import decision_protocol_v1 as p, decision_protocol_v2 as wire
from mono_gameplay import policy_api as sp, policy_service
from mono_gameplay import service_stack
from mono_gameplay.policies.cannon_warrior import beam
from mono_gameplay.policies.cannon_warrior import llm_compact as compact
from mono_gameplay.policies.cannon_warrior import llm_guided as guided
from tests.test_warrior_compact_llm_policy import _evidence
from tests.test_warrior_llm_policy import _choice_request


V3_DESCRIPTOR_SHA256 = "d76cef53045cdc92530e3d12076c103420f2fbb62e1d1bb5dd40bc16901015dc"
V3_PROMPT_SHA256 = "255299919941c938d5d55ccfcc28399d1b524067f5f473be8b8591c72f259e5b"


def _response(pick: int, reason: str = "合法选择") -> dict:
    return {
        "output": [{
            "content": [{
                "type": "output_text",
                "text": p.canonical({"pick": pick, "reason": reason}).decode(),
            }],
        }],
    }


def _rebind_snapshot(snapshot: dict) -> None:
    context = snapshot["context"]
    context["decision_fingerprint"] = wire.snapshot_fingerprint(snapshot)
    for candidate in snapshot["legal_actions"]:
        candidate["candidate_id"] = wire.candidate_id(context, candidate["action"])


class WarriorGuidedLLMPolicyTests(unittest.TestCase):
    def test_guided_prompt_contains_strategy_and_current_request_authority(self):
        req, _ = _choice_request()
        calls = []

        def transport(payload, _timeout):
            calls.append(payload)
            return _response(1)

        policy = guided.WarriorGuidedLLMPolicy(
            transport=transport,
            evidence_provider=lambda _inp: _evidence(),
        )
        sp.execute_policy_request(policy, req)
        prompt = calls[0]["input"][0]["content"][0]["text"]
        for expected in (
            "五步决策清单",
            "当前cards文本",
            "先计算当前确定斩杀",
            "条件已满足的确定性消灭通常优于低攻击随从fight-to-death",
            "Fire spell",
            "Erupting Volcano",
            "先火焰法术再地标",
            "Hand Cannon",
            "合法攻击不等于必须攻击",
            "存活随从的回合末/后续价值",
            "不要因attack合法连续撞高血随从",
            "face后仍存活并结算回合末炮火",
            "炸药工程师",
            "烈火炙烤",
            "溢出伤害",
            "四个不同友方角色",
            "手牌空位",
            "场面空位",
            "对快攻",
            "对控制",
            "镜像",
            "随机炮火不能当确定斩杀",
            "native合法options",
            "不得仅凭职业编造对手套牌",
            "只有该顺序达到确定斩杀",
            "合法options只有face或end",
            "两个1/1 Cannoneer撞5血随从",
            "choice: end_turn",
            "options是唯一动作域",
        ):
            self.assertIn(expected, prompt)
        self.assertTrue(prompt.startswith("火炮战静态指南"))
        self.assertLess(prompt.index("1. 逐项核对"), prompt.index("2. 先计算"))
        self.assertLess(prompt.index("2. 先计算"), prompt.index("3. 比较确定收益"))
        self.assertLess(prompt.index("3. 比较确定收益"), prompt.index("4. 检查同回合顺序"))
        self.assertLess(prompt.index("4. 检查同回合顺序"), prompt.index("5. 结束回合前"))
        self.assertNotIn("\n6.", prompt)
        self.assertNotIn("不能有合法攻击和炮火触发却直接end_turn", prompt)
        self.assertEqual(prompt, guided.SYSTEM_PROMPT)
        self.assertEqual(len(prompt.encode("utf-8")), guided.SYSTEM_PROMPT_BYTES)

    def test_v3_prompt_and_descriptor_hash_remain_unchanged(self):
        descriptor = compact.WarriorCompactLLMPolicy(
            transport=lambda _payload, _timeout: {},
        ).descriptor()
        self.assertEqual(
            hashlib.sha256(compact.SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
            V3_PROMPT_SHA256,
        )
        self.assertEqual(descriptor.artifact_sha256, V3_DESCRIPTOR_SHA256)

    def test_descriptor_service_and_stack_register_v4_without_changing_v3(self):
        default_descriptor = guided.WarriorGuidedLLMPolicy(
            transport=lambda _payload, _timeout: {},
        ).descriptor()
        self.assertEqual(default_descriptor.config["reasoning_effort"], "none")
        self.assertEqual(default_descriptor.config["deck_family"], "cannon_warrior")
        self.assertTrue(default_descriptor.config["requires_expected_deck_id"])
        descriptor = guided.WarriorGuidedLLMPolicy(
            seed=5,
            model="gpt-synthetic",
            reasoning_effort="high",
            transport=lambda _payload, _timeout: {},
        ).descriptor()
        self.assertEqual(descriptor.name, "warrior_llm_v4")
        self.assertEqual(descriptor.version, guided.VERSION)
        self.assertEqual(descriptor.config["fallback"], beam.VERSION)
        self.assertEqual(descriptor.config["input_schema"], compact.INPUT_SCHEMA)
        self.assertEqual(
            descriptor.config["system_prompt_sha256"],
            guided.SYSTEM_PROMPT_SHA256,
        )
        self.assertEqual(descriptor.config["guidance"], "cannon_warrior_static_v3")
        self.assertEqual(descriptor.config["model"], "gpt-synthetic")
        self.assertEqual(descriptor.config["reasoning_effort"], "high")
        with tempfile.TemporaryDirectory() as root:
            state = policy_service.PolicyServiceState(
                Path(root),
                "warrior_llm_v4",
                seed=3,
                llm_model="gpt-synthetic",
                llm_reasoning_effort="high",
            )
        self.assertEqual(state.marker["name"], "warrior_llm_v4")
        self.assertEqual(state.marker["policy"], guided.VERSION)
        self.assertEqual(state.marker["config"]["model"], "gpt-synthetic")
        self.assertEqual(state.marker["config"]["reasoning_effort"], "high")
        self.assertEqual(
            service_stack.build_parser().parse_args([
                "preflight",
                "--policy",
                "warrior_llm_v4",
            ]).policy,
            "warrior_llm_v4",
        )
        parsed = service_stack.build_parser().parse_args([
            "start",
            "--policy",
            "warrior_llm_v4",
            "--llm-model",
            "gpt-synthetic",
            "--llm-reasoning-effort",
            "xhigh",
        ])
        self.assertEqual(parsed.llm_model, "gpt-synthetic")
        self.assertEqual(parsed.llm_reasoning_effort, "xhigh")
        v3, _ = sp.resolve_policy("warrior_llm_v3", seed=3)
        self.assertEqual(v3.descriptor().artifact_sha256, V3_DESCRIPTOR_SHA256)

    def test_custom_reasoning_effort_enters_payload_diagnostic_and_latest_metadata(self):
        req, _ = _choice_request()
        calls = []

        def transport(payload, _timeout):
            calls.append(payload)
            return _response(1)

        with tempfile.TemporaryDirectory() as root:
            policy = guided.WarriorGuidedLLMPolicy(
                model="gpt-synthetic",
                reasoning_effort="medium",
                transport=transport,
                diagnostics_dir=Path(root),
                evidence_provider=lambda _inp: _evidence(),
            )
            decision = policy.decide(sp.PolicyInput.from_request(req))
            diagnostic = json.loads(next(Path(root).glob("llm-call-*.json")).read_text())
        self.assertEqual(calls[0]["model"], "gpt-synthetic")
        self.assertEqual(calls[0]["reasoning"], {"effort": "medium"})
        self.assertEqual(diagnostic["model"], "gpt-synthetic")
        self.assertEqual(diagnostic["reasoning_effort"], "medium")
        self.assertEqual(decision.metadata["model"], "gpt-synthetic")
        self.assertEqual(decision.metadata["reasoning_effort"], "medium")
        with tempfile.TemporaryDirectory() as root:
            state = policy_service.PolicyServiceState(Path(root), policy=policy)
            state._accept_policy_trace({"metadata": decision.metadata})
            state._publish_decision({
                "status": "completed",
                "policy": state.marker,
                "decision": {"snapshot_id": "synthetic"},
                "generator": state._pending_policy_trace["metadata"],
                "response": None,
            })
            latest = state.latest_decision()
        self.assertEqual(latest["generator"]["model"], "gpt-synthetic")
        self.assertEqual(latest["generator"]["reasoning_effort"], "medium")

    def test_effort_identity_rejects_mismatched_records_and_unsupported_policy(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            policy_service.PolicyServiceState(
                path,
                "warrior_llm_v4",
                llm_model="gpt-synthetic",
                llm_reasoning_effort="low",
            )
            with self.assertRaises(p.DecisionError) as mismatch:
                policy_service.PolicyServiceState(
                    path,
                    "warrior_llm_v4",
                    llm_model="gpt-synthetic",
                    llm_reasoning_effort="high",
                )
        self.assertEqual(mismatch.exception.code, "VERSION_UNSUPPORTED")
        with self.assertRaises(p.DecisionError) as unsupported:
            sp.resolve_policy("warrior_llm_v3", llm_reasoning_effort="high")
        self.assertEqual(unsupported.exception.code, "INVALID_REQUEST")

    def test_single_candidate_does_not_call_model(self):
        req, _ = _choice_request()
        req["payload"]["snapshot"]["legal_actions"] = [
            req["payload"]["snapshot"]["legal_actions"][0],
        ]
        _rebind_snapshot(req["payload"]["snapshot"])

        def transport(_payload, _timeout):
            raise AssertionError("single candidate must not call the model")

        policy = guided.WarriorGuidedLLMPolicy(transport=transport)
        response = sp.execute_policy_request(policy, req)
        self.assertEqual(response["status"], "act")
        self.assertIn(guided.VERSION, response["reason"])
        self.assertNotIn(compact.VERSION, response["reason"])

    def test_model_error_and_missing_evidence_still_use_beam_fallback(self):
        req, _ = _choice_request()
        selected_id = req["payload"]["snapshot"]["legal_actions"][0]["candidate_id"]
        beam_decision = sp.PolicyDecision.act(
            selected_id,
            reason="synthetic beam choice",
            metadata={"generator_kind": "beam_search"},
        )
        cases = []

        def invalid_transport(_payload, _timeout):
            return {}

        cases.append((
            guided.WarriorGuidedLLMPolicy(
                transport=invalid_transport,
                evidence_provider=lambda _inp: _evidence(),
            ),
            req,
            "missing_output",
        ))
        missing = json.loads(json.dumps(req))
        missing["payload"]["snapshot"]["legal_actions"][0]["action"]["entity_ids"] = [999]
        _rebind_snapshot(missing["payload"]["snapshot"])
        cases.append((
            guided.WarriorGuidedLLMPolicy(
                transport=lambda _payload, _timeout: _response(0),
                evidence_provider=lambda _inp: _evidence(),
            ),
            missing,
            "strategy_state_incomplete",
        ))
        for policy, request, failure in cases:
            with self.subTest(failure=failure), patch.object(
                beam.WarriorBeamPolicy,
                "decide",
                return_value=beam_decision,
            ):
                decision = policy.decide(sp.PolicyInput.from_request(request))
            self.assertEqual(decision.metadata["failure"], failure)
            self.assertEqual(decision.metadata["fallback_from"], guided.ROUTE)
            self.assertEqual(decision.steps[0].candidate_id, selected_id)
            self.assertIn(guided.VERSION, decision.reason)
            self.assertNotIn(compact.VERSION, decision.reason)

    def test_v4_reuses_v3_request_and_pick_mapping(self):
        req, actions = _choice_request()
        captured = {}

        def transport(name):
            def invoke(payload, _timeout):
                captured[name] = payload
                return _response(1)
            return invoke

        v3 = compact.WarriorCompactLLMPolicy(
            transport=transport("v3"),
            evidence_provider=lambda _inp: _evidence(),
        )
        v4 = guided.WarriorGuidedLLMPolicy(
            transport=transport("v4"),
            evidence_provider=lambda _inp: _evidence(),
        )
        v3_response = sp.execute_policy_request(v3, req)
        v4_response = sp.execute_policy_request(v4, req)
        self.assertEqual(v3_response["actions"][0]["action"], actions[1])
        self.assertEqual(v4_response["actions"][0]["action"], actions[1])
        self.assertEqual(
            captured["v3"]["input"][1]["content"][0]["text"],
            captured["v4"]["input"][1]["content"][0]["text"],
        )
        self.assertEqual(
            captured["v3"]["text"]["format"],
            captured["v4"]["text"]["format"],
        )
        self.assertEqual(
            captured["v3"]["input"][0]["content"][0]["text"],
            compact.SYSTEM_PROMPT,
        )
        self.assertEqual(
            captured["v4"]["input"][0]["content"][0]["text"],
            guided.SYSTEM_PROMPT,
        )


if __name__ == "__main__":
    unittest.main()
