"""Model compatibility tests for compact_player_view_v2 and warrior_llm_v5.

Covers:
1. Byte-for-byte identical SYSTEM_PROMPT across /v1/responses and /v1/chat/completions;
2. Protocol-level strict schema enforcement on both endpoints:
   - /v1/responses via text.format (type=json_schema, strict=True)
   - /v1/chat/completions via forced function calling (tools + tool_choice)
3. Per-model automatic endpoint & reasoning_effort resolution plus fast preflight
   rejection of unsupported effort levels (e.g. 'none' on Gemini/o3/o4-mini/Grok);
4. Opt-in live gateway smoke verification (HS_LIVE_LLM_COMPAT=1) against local :5001.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from mono_gameplay import decision_protocol_v1 as p, policy_api as sp, service_stack
from mono_gameplay.policies import compact_player_view_v2 as v2
from mono_gameplay.policies.cannon_warrior import beam, llm_tactical as tactical_v5
from tests.test_warrior_compact_llm_policy import _evidence
from tests.test_warrior_llm_policy import _choice_request


class LLMModelCompatibilityUnitTests(unittest.TestCase):
    def test_prompt_stays_byte_identical_while_schema_lock_adapts_by_protocol(self):
        req, _ = _choice_request()
        req["decision_budget_ms"] = 20000
        seen_responses: list[dict] = []
        seen_chat: list[dict] = []

        def responses_transport(payload, _timeout):
            seen_responses.append(payload)
            return {
                "status": "completed",
                "output": [{
                    "type": "message",
                    "content": [{
                        "type": "output_text",
                        "text": '{"pick":0,"reason":"responses lock"}',
                    }],
                }],
            }

        def chat_tool_transport(payload, _timeout):
            seen_chat.append(payload)
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "hearthstone_compact_pick",
                                "arguments": '{"pick":0,"reason":"tool_choice lock"}',
                            },
                        }],
                    },
                }],
            }

        pol_gpt = tactical_v5.WarriorTacticalLLMPolicy(
            model="gpt-5-mini",
            transport=responses_transport,
            evidence_provider=lambda _inp: _evidence(),
        )
        pol_gem = tactical_v5.WarriorTacticalLLMPolicy(
            model="gemini-2.5-pro",
            transport=chat_tool_transport,
            evidence_provider=lambda _inp: _evidence(),
        )

        # Default reasoning effort resolves per model family without requiring CLI flags
        self.assertEqual(pol_gpt.endpoint, "http://127.0.0.1:5001/v1/responses")
        self.assertEqual(pol_gpt.reasoning_effort, "none")
        self.assertEqual(pol_gem.endpoint, "http://127.0.0.1:5001/v1/chat/completions")
        self.assertEqual(pol_gem.reasoning_effort, "low")

        d_gpt = pol_gpt.decide(sp.PolicyInput.from_request(req))
        d_gem = pol_gem.decide(sp.PolicyInput.from_request(req))
        self.assertEqual(d_gpt.status, "act")
        self.assertEqual(d_gem.status, "act")
        self.assertIn("responses lock", d_gpt.reason)
        self.assertIn("tool_choice lock", d_gem.reason)

        # 1) System & User prompt text must be 100% byte-for-byte identical across protocols!
        gpt_sys = seen_responses[0]["input"][0]["content"][0]["text"]
        gpt_usr = seen_responses[0]["input"][1]["content"][0]["text"]
        gem_sys = seen_chat[0]["messages"][0]["content"]
        gem_usr = seen_chat[0]["messages"][1]["content"]
        self.assertEqual(gpt_sys, gem_sys)
        self.assertEqual(gpt_usr, gem_usr)
        self.assertEqual(gpt_sys, tactical_v5.SYSTEM_PROMPT)

        # 2) Underlying JSON schema object must be identical across text.format and tools[0].function.parameters!
        gpt_schema = seen_responses[0]["text"]["format"]["schema"]
        self.assertEqual(
            seen_chat[0]["tool_choice"],
            {"type": "function", "function": {"name": "hearthstone_compact_pick"}},
        )
        gem_tool = seen_chat[0]["tools"][0]["function"]
        self.assertEqual(gem_tool["name"], "hearthstone_compact_pick")
        self.assertEqual(gem_tool["parameters"], gpt_schema)
        self.assertNotIn("response_format", seen_chat[0])

    def test_model_matrix_auto_defaults_and_unsupported_effort_preflight_rejection(self):
        matrix = (
            ("gpt-5-mini", "http://127.0.0.1:5001/v1/responses", "none"),
            ("gpt-5", "http://127.0.0.1:5001/v1/responses", "none"),
            ("o3", "http://127.0.0.1:5001/v1/responses", "low"),
            ("o4-mini", "http://127.0.0.1:5001/v1/responses", "low"),
            ("o3-mini", "http://127.0.0.1:5001/v1/responses", "low"),
            ("grok-3-mini", "http://127.0.0.1:5001/v1/responses", "low"),
            ("gemini-2.5-pro", "http://127.0.0.1:5001/v1/chat/completions", "low"),
            ("gemini-2.5-flash", "http://127.0.0.1:5001/v1/chat/completions", "low"),
            ("claude-sonnet-4-0", "http://127.0.0.1:5001/v1/chat/completions", "none"),
        )
        for model_id, expected_endpoint, expected_effort in matrix:
            with self.subTest(model=model_id):
                pol, _ = sp.resolve_policy("warrior_llm_v5", llm_model=model_id)
                self.assertEqual(pol.endpoint, expected_endpoint)
                self.assertEqual(pol.reasoning_effort, expected_effort)

        # Explicit unsupported reasoning_effort='none' fails fast at initialization/preflight
        for no_none_model in ("gemini-2.5-pro", "gemini-2.5-flash", "o4-mini", "o3", "grok-3-mini", "o3-mini"):
            with self.subTest(reject_none=no_none_model):
                with self.assertRaises(p.DecisionError) as err:
                    sp.resolve_policy("warrior_llm_v5", llm_model=no_none_model, llm_reasoning_effort="none")
                self.assertEqual(err.exception.code, "INVALID_REQUEST")

        # Models capped at 'high' reject 'xhigh' / 'max'
        for high_capped in ("gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash", "o3-mini"):
            with self.subTest(reject_xhigh=high_capped):
                with self.assertRaises(p.DecisionError) as err2:
                    sp.resolve_policy("warrior_llm_v5", llm_model=high_capped, llm_reasoning_effort="xhigh")
                self.assertEqual(err2.exception.code, "INVALID_REQUEST")

        # service_stack CLI resolves --llm-reasoning-effort automatically when omitted
        args_default = service_stack.build_parser().parse_args(["start"])
        self.assertEqual(service_stack.effective_reasoning_effort(args_default), "none")
        args_gem = service_stack.build_parser().parse_args(["start", "--default-policy", "warrior_llm_v5", "--llm-model", "gemini-2.5-pro"])
        self.assertEqual(service_stack.effective_reasoning_effort(args_gem), "low")

    def test_chat_tool_call_malformed_envelopes_fall_back_cleanly(self):
        req, _ = _choice_request()
        selected_id = req["payload"]["snapshot"]["legal_actions"][0]["candidate_id"]
        beam_decision = sp.PolicyDecision.act(
            selected_id, reason="beam", metadata={"generator_kind": "beam_search"},
        )
        bad_cases = (
            (
                {"choices": [{"finish_reason": "length", "message": {"tool_calls": []}}]},
                "incomplete_max_output_tokens",
            ),
            (
                {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                    {"function": {"name": "wrong_tool", "arguments": '{"pick":0,"reason":"x"}'}},
                ]}}]},
                "invalid_output",
            ),
            (
                {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                    {"function": {"name": "hearthstone_compact_pick", "arguments": '{"pick":99,"reason":"oob"}'}},
                ]}}]},
                "candidate_not_offered",
            ),
        )
        for envelope, expected_code in bad_cases:
            with self.subTest(failure=expected_code):
                pol = tactical_v5.WarriorTacticalLLMPolicy(
                    model="gemini-2.5-pro",
                    transport=lambda _p, _t, env=envelope: env,
                    evidence_provider=lambda _inp: _evidence(),
                )
                with patch.object(beam.WarriorBeamPolicy, "decide", return_value=beam_decision):
                    dec = pol.decide(sp.PolicyInput.from_request(req))
                self.assertEqual(dec.metadata["generator_kind"], "beam_fallback")
                self.assertEqual(dec.metadata["failure"], expected_code)


@unittest.skipUnless(os.environ.get("HS_LIVE_LLM_COMPAT") == "1", "Set HS_LIVE_LLM_COMPAT=1 to run live :5001 compatibility checks.")
class LiveGatewayModelCompatibilityTests(unittest.TestCase):
    LIVE_MODELS = (
        "gpt-5-mini",
        "o4-mini",
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "grok-3-mini",
        "o3-mini",
    )

    def test_live_models_execute_identical_prompt_with_zero_beam_fallback(self):
        bench = Path(__file__).resolve().parents[1] / "fixtures/cannon_warrior_policy_benchmark.jsonl.gz"
        with gzip.open(bench, "rt", encoding="utf-8") as f:
            case = json.loads(next(f))
        req = dict(case["request"])
        req["decision_budget_ms"] = 25000
        legal_ids = {row["candidate_id"] for row in req["payload"]["snapshot"]["legal_actions"]}

        for model_id in self.LIVE_MODELS:
            with self.subTest(model=model_id):
                pol, _ = sp.resolve_policy(
                    "warrior_llm_v5",
                    llm_model=model_id,
                    llm_max_output_tokens=2048,
                    llm_timeout_ms=20000,
                )
                dec = pol.decide(sp.PolicyInput.from_request(req))
                self.assertEqual(dec.status, "act", f"{model_id} did not act: {dec}")
                self.assertNotEqual(
                    (dec.metadata or {}).get("generator_kind"),
                    "beam_fallback",
                    f"{model_id} fell back to beam: {dec.metadata} / {dec.reason}",
                )
                self.assertIn(dec.steps[0].candidate_id, legal_ids)
                self.assertIn("llm(", dec.reason)


if __name__ == "__main__":
    unittest.main()
