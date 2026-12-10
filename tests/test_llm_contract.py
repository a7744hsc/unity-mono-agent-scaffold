"""Verify the shared compact model contract without using a model by default."""

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from jsonschema import Draft202012Validator

from mono_gameplay import decision_protocol_v1 as p, lab_logging, policy_api as sp
from mono_gameplay.policies import arena_play, general_llm, llm_contract
from mono_gameplay.policies.cannon_warrior import llm_few_shot, llm_strategic
from tests.test_general_llm_policy import _arena_request
from tests.test_warrior_strategic_llm_policy import _cannon_warrior_board_request
from tools.evaluate_policy_benchmark import load_benchmark_cases


class CompactModelContractTests(unittest.TestCase):
    def test_v8_template_controls_both_roles_in_both_apis(self):
        source = (
            '{% macro system_message() %}测试 system 文本{% endmacro %}\n'
            '{% macro user_message(view) %} {{ view | compact_json }} {% endmacro %}\n'
        ).encode()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompt.jinja"
            path.write_bytes(source)
            with (patch.object(llm_few_shot, "PROMPT_PATH", path),
                  patch.object(llm_few_shot, "PROMPT_TEMPLATE_SHA256", hashlib.sha256(source).hexdigest())):
                for chat in (False, True):
                    with self.subTest(chat=chat):
                        answer = p.canonical({"pick": 0, "reason": "合法动作", "next_turn_plan": None}).decode()

                        def transport(payload, _timeout):
                            if chat:
                                [system, user] = payload["messages"]
                                self.assertEqual(system["content"], "测试 system 文本")
                                user_text = user["content"]
                            else:
                                [system, user] = payload["input"]
                                self.assertEqual(system["content"][0]["text"], "测试 system 文本")
                                user_text = user["content"][0]["text"]
                            self.assertEqual((system["role"], user["role"]), ("system", "user"))
                            self.assertTrue(user_text.startswith(" {") and user_text.endswith("} "))
                            view = json.loads(user_text)
                            llm_contract.validate_input(view)
                            self.assertIn("board_tactics", view["extra_info"])
                            self.assertIn("deck_tactics", view["extra_info"])
                            self.assertEqual(view["extra_info"]["deck_tactics"]["deck_family"], "cannon_warrior")
                            if chat:
                                name = payload["tools"][0]["function"]["name"]
                                return {"choices": [{"message": {"tool_calls": [
                                    {"function": {"name": name, "arguments": answer}},
                                ]}}]}
                            return {"status": "completed", "output": [
                                {"content": [{"type": "output_text", "text": answer}]},
                            ]}

                        endpoint = "http://127.0.0.1:5001/v1/chat/completions" if chat else None
                        policy = llm_few_shot.WarriorFewShotLLMPolicy(endpoint=endpoint, transport=transport)
                        request = {**_cannon_warrior_board_request(), "max_actions": 1}
                        decision = policy.decide(sp.PolicyInput.from_request(request))
                        self.assertEqual(decision.metadata["generator_kind"], "llm")

    def test_one_input_contract_validates_current_policy_builders(self):
        Draft202012Validator.check_schema(json.loads(llm_contract.SCHEMA_PATH.read_bytes()))
        general = general_llm.GeneralLLMPolicy()
        v8 = llm_few_shot.WarriorFewShotLLMPolicy()
        for case in load_benchmark_cases():
            inp = sp.PolicyInput.from_request(case["request"])
            for policy in (general, v8):
                with self.subTest(case=case["case_id"], policy=type(policy).__name__):
                    view = policy._build_request(inp, list(inp.legal_actions)).value
                    llm_contract.validate_input(view)
                    self.assertNotIn("cannon_warrior_tactics", view)
                    self.assertIn("board_tactics", view["extra_info"])
                    if policy is v8:
                        self.assertEqual(view["extra_info"]["deck_tactics"]["deck_family"], "cannon_warrior")
                    else:
                        self.assertNotIn("deck_tactics", view["extra_info"])

        deck = [{"card_id": "SYN_001", "count": 30, "name": "Fixture", "kind": "minion", "cost": 2, "text": ""}]
        arena_inp = sp.PolicyInput.from_request(_arena_request(deck))
        arena = arena_play.ArenaPlayPolicy()._build_request(arena_inp, list(arena_inp.legal_actions)).value
        self.assertIn("board_tactics", arena["extra_info"])
        self.assertIn("own_starting_deck", arena["extra_info"]["deck_context"])
        self.assertNotIn("deck_tactics", arena["extra_info"])
        llm_contract.validate_input(arena)
        v7_inp = sp.PolicyInput.from_request(_cannon_warrior_board_request())
        v7_view = llm_strategic.WarriorStrategicLLMPolicy()._build_request(v7_inp, list(v7_inp.legal_actions)).value
        self.assertIn("board_tactics", v7_view["extra_info"])
        self.assertEqual(v7_view["extra_info"]["deck_tactics"]["deck_family"], "cannon_warrior")
        llm_contract.validate_input(v7_view)

    def test_invalid_extra_info_and_option_indices_fail_validation(self):
        inp = sp.PolicyInput.from_request(_cannon_warrior_board_request())
        policy = llm_few_shot.WarriorFewShotLLMPolicy()
        view = policy._build_request(inp, list(inp.legal_actions)).value

        for invalid in (
            {**view, "extra_info": {**view["extra_info"], "match_plan_context": {"next_turn_plan": None}}},
            {**view, "cannon_warrior_tactics": view["extra_info"]["deck_tactics"]},
            {**view, "extra_info": {**view["extra_info"], "matchup_reference": {}}},
            {**view, "matchup_reference": {}},
            {**view, "options": [{**view["options"][0], "index": 1}, *view["options"][1:]]},
        ):
            with self.assertRaises(p.DecisionError):
                llm_contract.validate_input(invalid)

        invalid = deepcopy(view)
        invalid["extra_info"]["deck_tactics"]["fire_spell_played_this_turn"] = "false"
        with self.assertRaisesRegex(p.DecisionError, "/extra_info/deck_tactics"):
            llm_contract.validate_input(invalid)

    def test_invalid_final_input_does_not_call_transport_when_schema_checks_are_enabled(self):
        transport = Mock()
        policy = llm_few_shot.WarriorFewShotLLMPolicy(transport=transport)
        inp = sp.PolicyInput.from_request(_cannon_warrior_board_request())
        request = policy._build_request(inp, list(inp.legal_actions))
        malformatted = replace(request, value={**request.value, "extra_info": []})
        with lab_logging.runtime_mode(skip_jsonschema=False), patch.object(policy, "_build_request", return_value=malformatted):
            decision = policy.decide(inp)
        self.assertEqual(decision.metadata["failure"], "strategy_state_incomplete")
        transport.assert_not_called()

    def test_output_limits_match_the_schema_sent_to_each_api(self):
        cases = (
            (general_llm.GeneralLLMPolicy, False, 1, {"pick": 0, "reason": "合法动作", "next_turn_plan": None}),
            (llm_few_shot.WarriorFewShotLLMPolicy, False, 1,
             {"pick": 0, "reason": "合法动作", "next_turn_plan": "下回合优先解场"}),
            (llm_few_shot.WarriorFewShotLLMPolicy, True, 2, {"picks": [0], "reason": "合法动作", "next_turn_plan": None}),
        )
        for kind, chat, max_actions, answer in cases:
            with self.subTest(policy=kind.__name__, chat=chat):
                def transport(payload, _timeout):
                    if chat:
                        tool = payload["tools"][0]["function"]
                        schema = tool["parameters"]
                        view = json.loads(payload["messages"][1]["content"])
                    else:
                        schema = payload["text"]["format"]["schema"]
                        view = json.loads(payload["input"][1]["content"][0]["text"])
                    llm_contract.validate_input(view)
                    llm_contract.validate_output(answer, schema)
                    beyond = len(view["options"])
                    invalid = (
                        [{**answer, "picks": [beyond]}, {**answer, "picks": [0, 0, 0]}, {**answer, "pick": 0}]
                        if chat else
                        [{**answer, "pick": beyond}, {**answer, "pick": 0.0}, {**answer, "pick": False}]
                    )
                    if "next_turn_plan" in answer:
                        invalid.extend([
                            {**answer, "next_turn_plan": "a" * 81},
                            {key: value for key, value in answer.items() if key != "next_turn_plan"},
                        ])
                    else:
                        invalid.append({**answer, "next_turn_plan": None})
                    for value in invalid:
                        with self.assertRaises(p.DecisionError):
                            llm_contract.validate_output(value, schema)
                    text = p.canonical(answer).decode()
                    if chat:
                        return {"choices": [{"message": {"tool_calls": [
                            {"function": {"name": tool["name"], "arguments": text}},
                        ]}}]}
                    return {"status": "completed", "output": [{"content": [{"type": "output_text", "text": text}]}]}

                endpoint = "http://127.0.0.1:5001/v1/chat/completions" if chat else None
                policy = kind(endpoint=endpoint, transport=transport)
                request = {**_cannon_warrior_board_request(), "max_actions": max_actions}
                decision = policy.decide(sp.PolicyInput.from_request(request))
                self.assertEqual(decision.metadata["generator_kind"], "llm")


@unittest.skipUnless(os.environ.get("HS_LIVE_LLM_SCHEMA") == "1", "Set HS_LIVE_LLM_SCHEMA=1 for one model schema smoke call.")
class LiveCompactModelContractTests(unittest.TestCase):
    def test_v8_single_reply_conforms_to_the_sent_schema(self):
        # A checked-in synthetic board, one model, one request, and no retry or actual game.
        with tempfile.TemporaryDirectory(dir=p.ROOT / "local") as tmp:
            policy = llm_few_shot.WarriorFewShotLLMPolicy(
                model="o4-mini", reasoning_effort="low", max_output_tokens=512, diagnostics_dir=Path(tmp),
            )
            http_transport = policy.client.transport
            calls = 0

            def once(payload, timeout):
                nonlocal calls
                calls += 1
                self.assertEqual(calls, 1, "Live contract smoke must not retry.")
                llm_contract.validate_input(json.loads(payload["input"][1]["content"][0]["text"]))
                return http_transport(payload, timeout)

            request = {**_cannon_warrior_board_request(), "max_actions": 1}
            with patch.object(policy.client, "transport", side_effect=once):
                decision = policy.decide(sp.PolicyInput.from_request(request))
            self.assertEqual(calls, 1)
            self.assertEqual(decision.metadata["generator_kind"], "llm", decision.metadata.get("failure"))
            [diagnostic] = Path(tmp).glob("llm-call-*.json")
            record = json.loads(diagnostic.read_bytes())
            llm_contract.validate_output(record["parsed_selection"], record["payload"]["text"]["format"]["schema"])
