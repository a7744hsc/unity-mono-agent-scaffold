"""Focused unit tests for the deck-agnostic GeneralLLMPolicy (general_llm)."""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mono_gameplay import (
    decision_protocol_v1 as p,
    decision_protocol_v2 as wire,
    game_adapter,
    lab_logging,
    policy_api as sp,
    policy_deck_binding,
    policy_service,
    service_stack,
)
from mono_gameplay.policies import compact_player_view_v2 as v2
from mono_gameplay.policies import random as random_policy
from tests.test_warrior_planner_llm_policy import (
    _main_action_frame_and_request,
    _responses_plan,
)
from tests.test_warrior_compact_llm_policy import _evidence
from tests.test_warrior_llm_policy import _choice_request


def _chat_plan(picks: list[int], reason: str = "通用多步") -> dict:
    return {
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_general_1",
                    "type": "function",
                    "function": {
                        "name": "hearthstone_compact_plan",
                        "arguments": p.canonical({"picks": picks, "reason": reason}).decode(),
                    },
                }],
            },
        }],
    }


def _responses_single(pick: int, reason: str = "通用选择") -> dict:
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


def _non_warrior_request() -> dict:
    _, req = _main_action_frame_and_request()
    snap = req["payload"]["snapshot"]
    obs = snap["state"]["observation"]
    old_hero_card_id = None
    for ent in obs["entities"]:
        if ent.get("card_type") == "hero" and ent.get("controller") == "self":
            old_hero_card_id = ent["card_id"]
            ent["card_id"] = "HERO_04"
            ent["effective_name"] = "乌瑟尔"
            ent["effective_classes"] = ["paladin"]
    for card in snap["state"]["card_catalog"]["cards"]:
        if card.get("card_id") == old_hero_card_id:
            card["card_id"] = "HERO_04"
            card["name"] = "乌瑟尔"
            card["classes"] = ["paladin"]
    obs["state_hash"] = p.state_hash(obs)
    snap["context"]["decision_fingerprint"] = wire.snapshot_fingerprint(snap)
    for cand in snap["legal_actions"]:
        cand["candidate_id"] = wire.candidate_id(snap["context"], cand["action"])
    return req


def _arena_request(deck=None, *, remaining_time_ms=None) -> dict:
    req = (_non_warrior_request() if remaining_time_ms is None else
           _main_action_frame_and_request(remaining_time_ms=remaining_time_ms)[1])
    snap = req["payload"]["snapshot"]
    snap["context"]["mode"] = "arena"
    if deck is not None:
        snap["state"]["own_starting_deck"] = deepcopy(deck)
    snap["context"]["decision_fingerprint"] = wire.snapshot_fingerprint(snap)
    for row in snap["legal_actions"]:
        row["candidate_id"] = wire.candidate_id(snap["context"], row["action"])
    return req


class GeneralLLMPolicyTests(unittest.TestCase):
    def test_resolution_guidance_is_sent_for_both_policies_and_request_modes(self):
        from mono_gameplay.policies import arena_play, general_llm

        for policy_class, request in (
            (general_llm.GeneralLLMPolicy, _non_warrior_request),
            (arena_play.ArenaPlayPolicy, _arena_request),
        ):
            for phase, max_actions in (("main_action", 1), ("main_action", 8), ("choice", 8)):
                with self.subTest(policy=policy_class.policy_name, phase=phase, max_actions=max_actions):
                    sent = []
                    req = request()
                    if phase == "choice":
                        req, _ = _choice_request()
                        if policy_class is arena_play.ArenaPlayPolicy:
                            snap = req["payload"]["snapshot"]
                            snap["context"]["mode"] = "arena"
                            snap["context"]["decision_fingerprint"] = wire.snapshot_fingerprint(snap)
                            for row in snap["legal_actions"]:
                                row["candidate_id"] = wire.candidate_id(snap["context"], row["action"])

                    def transport(payload, _timeout):
                        sent.append(payload)
                        return _responses_plan([0]) if phase == "main_action" and max_actions > 1 else _responses_single(0)

                    policy = policy_class(model="gpt-synthetic", transport=transport,
                                          evidence_provider=lambda _: _evidence())
                    decision = policy.decide(sp.PolicyInput.from_request({**req, "max_actions": max_actions}))
                    self.assertEqual(decision.status, "act")
                    payload, = sent
                    system = next(message["content"][0]["text"] for message in payload["input"]
                                  if message["role"] == "system")
                    for category in ("交互阶段：", "战术优先级：", "机制与结算："):
                        self.assertEqual(system.count(category), 1)
                    self.assertIn("复生体是新目标", system)
                    self.assertIn("未确认同一效果会重取目标", system)
                    self.assertIn("现在触发", system)
                    self.assertIn("留给对手触发", system)
                    self.assertIn("先让可能被亡语伤害打死的就绪随从完成有用的合法攻击", system)
                    self.assertIn("累积资源与进度：", system)
                    self.assertIn("先用不消耗的再触发消耗", system)
                    self.assertIn("优先补齐尚未触发过的效果类型", system)
                    self.assertIn("先验证条件收益", system)
                    self.assertIn("逐项比较各候选结算后的斩杀、生存与节奏", system)
                    self.assertIn("作用于本回合能打脸随从的确定攻击增益", system)
                    self.assertIn("突袭不算", system)
                    self.assertIn("选择阶段 can_attack=false 只表示当前 options 没有该攻击", system)
                    self.assertIn("每次攻击用出手时攻击力结算伤害后再更新圣盾、血量、死亡与受伤触发", system)
                    self.assertIn("能攻击不等于能用法术指定", system)
                    self.assertIn("抽牌或补牌前先核对打出本牌离手 1 张后的剩余手牌空位", system)
                    for case_detail in ("秘典翻译官", "坦克机械师", "克苏恩", "一个4血复生随从", "两只能打脸的 1 攻", "眺望陆地"):
                        self.assertNotIn(case_detail, system)

    def test_corpses_excavate_and_cthun_progress_reach_compact_player_view(self):
        req = _arena_request()
        snap = req["payload"]["snapshot"]
        obs = snap["state"]["observation"]
        obs["self"]["resources"]["counters"] = {"corpses_available": 6, "corpses_spent": 4}
        obs["opponent"]["resources"]["counters"] = {"corpses_available": 2, "corpses_spent": 0}
        obs["self"]["counters"].update({
            "excavate_tier": 2,
            "cthun_ability1_used": 1,
            "cthun_ability2_used": 0,
            "cthun_ability3_used": 1,
            "cthun_ability4_used": 0,
        })
        obs["state_hash"] = p.state_hash(obs)
        snap["context"]["decision_fingerprint"] = wire.snapshot_fingerprint(snap)
        for row in snap["legal_actions"]:
            row["candidate_id"] = wire.candidate_id(snap["context"], row["action"])
        inp = sp.PolicyInput.from_request(req)
        built = v2.build_compact_request(inp, list(inp.legal_actions))
        self.assertEqual(built.value["state"]["me"]["resources"]["other"], {"corpses_available": 6, "corpses_spent": 4})
        self.assertEqual(built.value["state"]["opp"]["resources_other"], {"corpses_available": 2, "corpses_spent": 0})
        mechanics = {(m["scope"], m["owner"], m["key"]): m["value"] for m in built.value["history"]["mechanics"]}
        self.assertEqual(mechanics[("game", "self", "excavate_tier")], 2)
        self.assertEqual(mechanics[("game", "self", "cthun_abilities_used")], {
            "克苏恩的愤怒": True,
            "克苏恩的领域": False,
            "克苏恩的凝视": True,
            "克苏恩的仆从": False,
        })

    def test_registration_deck_agnostic_metadata_and_prompt_hygiene(self):
        from mono_gameplay.policies import general_llm

        self.assertIn("general_llm", sp.POLICY_NAMES)
        self.assertIn("general_llm", sp.REASONING_EFFORT_POLICIES)
        self.assertIn("general_llm", sp.MAX_OUTPUT_TOKENS_POLICIES)

        pol, _ = sp.resolve_policy("general_llm")
        self.assertIsInstance(pol, general_llm.GeneralLLMPolicy)
        desc = pol.descriptor()
        self.assertEqual(desc.name, "general_llm")
        self.assertEqual(desc.version, general_llm.VERSION)
        self.assertEqual(desc.backend_kind, "llm")
        self.assertIsNone(desc.config["deck_family"])
        self.assertFalse(desc.config["requires_expected_deck_id"])
        self.assertEqual(desc.config["input_schema"], "compact_player_view_v2")
        self.assertEqual(desc.config["guidance"], general_llm.GUIDANCE_ID)
        self.assertEqual(desc.config["timeout_ms"], 15000)
        self.assertEqual(desc.config["fallback"], random_policy.VERSION)

        # Must NOT require --expected-deck-id
        marker = {
            "name": desc.name,
            "policy": desc.version,
            "backend_kind": desc.backend_kind,
            "policy_sha256": desc.artifact_sha256,
            "config": desc.config,
        }
        self.assertIsNone(policy_deck_binding.require_expected_deck_id(marker, None))

        # Prompt must be genuinely deck-agnostic (zero Cannon Warrior specific card names)
        for forbidden in ("火炮战", "火炮手", "手持火炮", "炸药工程师", "烈火炙烤", "喷发火山", "克罗雷"):
            self.assertNotIn(forbidden, general_llm.PLAN_SYSTEM_PROMPT)
            self.assertNotIn(forbidden, general_llm.SINGLE_SYSTEM_PROMPT)

        # CLI parsers accept general_llm with both OpenAI and Gemini models
        parsed = service_stack.build_parser().parse_args(
            ["start", "--default-policy", "general_llm", "--llm-model", "gemini-2.5-pro"]
        )
        self.assertEqual(parsed.policy, "general_llm")
        self.assertEqual(service_stack.effective_reasoning_effort(parsed), "low")

        # PolicyCatalog select + reopen roundtrip
        with tempfile.TemporaryDirectory(dir="local") as tmp:
            cat_dir = Path(tmp).resolve()
            catalog = policy_service.PolicyCatalog(
                cat_dir,
                default_backend="general_llm",
                llm_model="gpt-synthetic",
                llm_reasoning_effort="low",
                llm_max_output_tokens=1536,
            )
            state = catalog.select("general_llm")
            self.assertEqual(state.marker["name"], "general_llm")
            self.assertEqual(state.marker["config"]["requires_expected_deck_id"], False)
            self.assertEqual(state.marker["config"]["timeout_ms"], 15000)
            _, reopened = catalog.reopen(state.store.directory, state.marker)
            self.assertEqual(reopened.marker, state.marker)

    def test_multi_step_plan_dual_protocol_and_end_turn_stripping(self):
        from mono_gameplay.policies import general_llm

        req = _non_warrior_request()
        inp = sp.PolicyInput.from_request(req)
        cands = inp.legal_actions
        idx_play = next(i for i, c in enumerate(cands) if c["action"]["kind"] == "play_minion")
        idx_atk = next(i for i, c in enumerate(cands) if c["action"]["kind"] == "attack")
        idx_end = next(i for i, c in enumerate(cands) if c["action"]["kind"] == "end_turn")

        # 1. Responses API strict json_schema: multi-step picks with trailing end_turn -> end_turn stripped!
        seen_resp: list[dict] = []

        def resp_transport(payload: dict, _timeout: float) -> dict:
            seen_resp.append(payload)
            return _responses_plan([idx_play, idx_atk, idx_end], "先下怪再打脸")

        pol_resp = general_llm.GeneralLLMPolicy(
            model="gpt-synthetic",
            reasoning_effort="low",
            transport=resp_transport,
            evidence_provider=lambda _i: _evidence(),
        )
        dec = pol_resp.decide(inp)
        self.assertEqual(dec.status, "act")
        self.assertEqual(dec.metadata["generator_kind"], "llm")
        self.assertEqual(dec.metadata["plan_mode"], "multi_action")
        self.assertEqual([s.action["kind"] for s in dec.steps], ["play_minion", "attack"])
        self.assertIn("stripped_end_turn", dec.metadata["trim_reasons"])
        self.assertEqual(seen_resp[0]["text"]["format"]["type"], "json_schema")
        self.assertTrue(seen_resp[0]["text"]["format"]["strict"])

        # 2. Chat Completions tool_choice strict (e.g., Gemini): multi-step picks
        seen_chat: list[dict] = []

        def chat_transport(payload: dict, _timeout: float) -> dict:
            seen_chat.append(payload)
            return _chat_plan([idx_play, idx_atk], "gemini多步")

        pol_chat = general_llm.GeneralLLMPolicy(
            model="gemini-2.5-pro",
            reasoning_effort="low",
            transport=chat_transport,
            evidence_provider=lambda _i: _evidence(),
        )
        self.assertEqual(pol_chat.endpoint, v2.DEFAULT_CHAT_ENDPOINT)
        dec_chat = pol_chat.decide(inp)
        self.assertEqual([s.action["kind"] for s in dec_chat.steps], ["play_minion", "attack"])
        self.assertEqual(seen_chat[0]["tool_choice"]["type"], "function")

        # 3. Solo [end_turn] is allowed
        pol_end = general_llm.GeneralLLMPolicy(
            model="gpt-synthetic",
            transport=lambda _p, _t: _responses_plan([idx_end], "回合结束"),
            evidence_provider=lambda _i: _evidence(),
        )
        dec_end = pol_end.decide(inp)
        self.assertEqual([s.action["kind"] for s in dec_end.steps], ["end_turn"])

    def test_choice_phase_uses_single_step_and_failures_fallback_to_random_not_beam(self):
        from mono_gameplay.policies import general_llm

        choice_req, _ = _choice_request()
        choice_inp = sp.PolicyInput.from_request(choice_req)
        seen_choice: list[dict] = []
        pol = general_llm.GeneralLLMPolicy(
            seed=42,
            model="gpt-synthetic",
            transport=lambda payload, _t: (seen_choice.append(payload) or _responses_single(0, "发现选择")),
            evidence_provider=lambda _i: _evidence(),
        )
        dec = pol.decide(choice_inp)
        self.assertEqual(dec.status, "act")
        self.assertEqual(dec.metadata["plan_mode"], "single_action")
        self.assertIn("pick", seen_choice[0]["text"]["format"]["schema"]["properties"])

        # Timeout/error falls back to deck-agnostic RandomPolicy (never WarriorBeamPolicy)
        req = _non_warrior_request()
        inp = sp.PolicyInput.from_request(req)
        pol_timeout = general_llm.GeneralLLMPolicy(
            seed=7,
            model="gpt-synthetic",
            transport=lambda _p, _t: (_ for _ in ()).throw(TimeoutError("simulated timeout")),
            evidence_provider=lambda _i: _evidence(),
        )
        with patch("mono_gameplay.policies.cannon_warrior.beam.WarriorBeamPolicy.decide") as beam_mock:
            fb_dec = pol_timeout.decide(inp)
        beam_mock.assert_not_called()
        self.assertEqual(fb_dec.status, "act")
        self.assertEqual(fb_dec.metadata["generator_kind"], "random_fallback")
        self.assertEqual(fb_dec.metadata["failure"], "timeout")
        self.assertIn(fb_dec.steps[0].candidate_id, {c["candidate_id"] for c in inp.legal_actions})

        # Tight rope budget (< MIN_CALL_BUDGET_MS) skips LLM and falls back cleanly to RandomPolicy
        _, tight_req = _main_action_frame_and_request(remaining_time_ms=1700)
        called = False

        def fail_if_called(_p, _t):
            nonlocal called
            called = True
            return _responses_plan([0], "should not call")

        pol_tight = general_llm.GeneralLLMPolicy(
            seed=7,
            model="gpt-synthetic",
            transport=fail_if_called,
            evidence_provider=lambda _i: _evidence(),
        )
        tight_dec = pol_tight.decide(sp.PolicyInput.from_request(tight_req))
        self.assertFalse(called)
        self.assertEqual(tight_dec.metadata["generator_kind"], "random_fallback")
        self.assertTrue(tight_dec.metadata["failure"].startswith("budget_"))


class ArenaPlayPolicyTests(unittest.TestCase):
    def test_textless_visible_enchantment_keeps_all_candidates_and_calls_the_model(self):
        from mono_gameplay.policies import arena_play, general_llm
        from tests.test_warrior_beam_policy import _card_def

        for policy_class, make_request in ((general_llm.GeneralLLMPolicy, _non_warrior_request),
                                           (arena_play.ArenaPlayPolicy, _arena_request)):
            with self.subTest(policy=policy_class.policy_name):
                req = make_request()
                snap = req["payload"]["snapshot"]
                obs = snap["state"]["observation"]
                entity_id = obs["self"]["hand_entity_ids"][0]
                entity = next(row for row in obs["entities"] if row["entity_id"] == entity_id)
                entity["effects"] = [{"card_id": "SYN_VISIBLE_ENCHANTMENT", "source_entity_id": None,
                                      "text": "", "counters": {"charges": 1}}]
                definition = _card_def("SYN_VISIBLE_ENCHANTMENT", "enchantment", text="")
                definition["name"] = "可见附魔"
                snap["state"]["card_catalog"]["cards"].append(definition)
                obs["state_hash"] = p.state_hash(obs)
                snap["context"]["decision_fingerprint"] = wire.snapshot_fingerprint(snap)
                for row in snap["legal_actions"]:
                    row["candidate_id"] = wire.candidate_id(snap["context"], row["action"])
                sent = []

                def transport(payload, _timeout):
                    sent.append(json.loads(next(m["content"][0]["text"] for m in payload["input"]
                                                if m["role"] == "user")))
                    return _responses_single(0)

                policy = policy_class(model="gpt-synthetic", transport=transport,
                                      evidence_provider=lambda _: _evidence())
                resp = sp.execute_policy_request(policy, {**req, "max_actions": 1})
                self.assertEqual(len(sent), 1, resp["reason"])
                value = sent[0]
                self.assertEqual(value["options"], [
                    {"index": i, "action": v2.compact_action(row["action"])}
                    for i, row in enumerate(snap["legal_actions"])
                ])
                self.assertEqual(resp["actions"][0]["candidate_id"], snap["legal_actions"][0]["candidate_id"])
                card = value["entities"][str(entity_id)]
                effect, = card["effects"]
                self.assertEqual(effect["kind"], "unknown_public_effect")
                self.assertEqual(effect["text_status"], "unavailable")
                self.assertNotIn("text", effect)
                self.assertNotIn("source_entity", effect)
                self.assertEqual(effect["counters"], {"charges": 1})
                self.assertEqual(value["cards"][effect["card"]]["name"], "可见附魔")
                self.assertEqual(card["cost"]["amount"], entity["attributes"]["cost"])
                self.assertEqual(value["quality"]["status"], "partial")
                self.assertIn(f"entities.{entity_id}.effects.0.text", value["quality"]["gaps"])

                # The same incomplete text without a verified attachment must still fail closed.
                entity["effects"][0]["card_id"] = None
                obs["state_hash"] = p.state_hash(obs)
                snap["context"]["decision_fingerprint"] = wire.snapshot_fingerprint(snap)
                for row in snap["legal_actions"]:
                    row["candidate_id"] = wire.candidate_id(snap["context"], row["action"])
                rejected = policy.decide(sp.PolicyInput.from_request(req))
                self.assertEqual(rejected.metadata["failure"], "strategy_state_incomplete")
                self.assertEqual(len(sent), 1)

    def test_registered_profile_uses_same_planner_and_passes_own_deck_separately(self):
        from mono_gameplay.policies import arena_play, general_llm

        deck = [
            {"card_id": "SYN_MINION", "count": 18, "name": "Minion", "kind": "MINION", "cost": 2, "text": ""},
            {"card_id": "SYN_SPELL", "count": 12, "name": "Spell", "kind": "SPELL", "cost": 4, "text": "Draw a card."},
        ]
        seen = []
        policy = arena_play.ArenaPlayPolicy(
            model="gpt-synthetic", transport=lambda payload, _: (seen.append(payload) or _responses_plan([0])),
            evidence_provider=lambda _: _evidence(),
        )
        decision = policy.decide(sp.PolicyInput.from_request(_arena_request(deck)))
        self.assertEqual(decision.status, "act")
        self.assertEqual(decision.metadata["plan_mode"], "multi_action")
        messages = {message["role"]: message["content"][0]["text"] for message in seen[0]["input"]}
        self.assertIn(general_llm.PLAN_SYSTEM_PROMPT, messages["system"])
        self.assertIn(arena_play.ARENA_GUIDANCE, messages["system"])
        self.assertNotIn("SYN_SPELL", messages["system"])
        value = json.loads(messages["user"])
        self.assertEqual(value["context"]["mode"], "arena")
        self.assertIn("board_tactics", value["extra_info"])
        starting = value["extra_info"]["deck_context"]["own_starting_deck"]
        self.assertEqual(starting["mana_curve"], {"2": 18, "4": 12})
        self.assertEqual(starting["card_types"], {"MINION": 18, "SPELL": 12})
        self.assertEqual(starting["main_deck"], deck)
        self.assertEqual(value["state"]["me"]["deck"]["tracking"], "count_only")
        with tempfile.TemporaryDirectory(dir="local") as tmp:
            catalog = policy_service.PolicyCatalog(Path(tmp).resolve(), default_backend="arena_play")
            state = catalog.select("arena_play")
            _, reopened = catalog.reopen(state.store.directory, state.marker)
            self.assertEqual(reopened.marker, state.marker)
            self.assertEqual(reopened.marker["config"]["mode"], "arena")

    def test_unknown_deck_recovers_and_timeout_is_deterministic(self):
        from mono_gameplay.policies import arena_play

        seen = []

        def timeout(payload, _):
            seen.append(payload)
            raise TimeoutError("synthetic timeout")

        policy = arena_play.ArenaPlayPolicy(transport=timeout, evidence_provider=lambda _: _evidence())
        constructed = policy.decide(sp.PolicyInput.from_request(_non_warrior_request()))
        self.assertEqual(constructed.metadata["route"], "arena_mode_required")
        self.assertFalse(seen)
        inp = sp.PolicyInput.from_request(_arena_request())
        first = policy.decide(inp)
        permuted = deepcopy(inp)
        permuted.legal_actions.reverse()
        second = policy.decide(permuted)
        self.assertEqual(first.steps, second.steps)
        self.assertIn(first.steps[0].candidate_id, {row["candidate_id"] for row in inp.legal_actions})
        self.assertEqual(first.metadata["failure"], "timeout")
        payload = next(m for m in seen[0]["input"] if m["role"] == "user")
        value = json.loads(payload["content"][0]["text"])
        self.assertNotIn("own_starting_deck", value)
        self.assertIn("own_starting_deck.unknown", value["quality"]["gaps"])
        tight = policy.decide(sp.PolicyInput.from_request(_arena_request(remaining_time_ms=1700)))
        self.assertEqual(len(seen), 2)
        self.assertTrue(tight.metadata["failure"].startswith("budget_"))

    def test_deck_context_yields_to_full_candidate_set(self):
        from mono_gameplay.policies import arena_play

        row = {"card_id": "SYN_CARD", "count": 30, "name": "", "kind": "MINION", "cost": None, "text": "x" * 512}
        policy = arena_play.ArenaPlayPolicy(evidence_provider=lambda _: _evidence())
        inp = sp.PolicyInput.from_request(_arena_request([row]))
        complete = policy._build_request(inp, inp.legal_actions)
        with patch.object(v2, "MAX_INPUT_BYTES", complete.input_bytes - 1):
            reduced = policy._build_request(inp, inp.legal_actions)
        self.assertNotIn("own_starting_deck", reduced.value)
        self.assertNotIn("deck_context", reduced.value.get("extra_info") or {})
        self.assertIn("own_starting_deck.input_limit", reduced.value["quality"]["gaps"])
        self.assertEqual(reduced.value["options"], complete.value["options"])
        self.assertEqual(reduced.index_to_candidate_id, complete.index_to_candidate_id)

    def test_starting_deck_is_accepted_only_from_arena_binding_and_validated_in_fast_mode(self):
        from dataclasses import replace

        frame, _ = _main_action_frame_and_request()
        row = {"card_id": "SYN_CARD", "count": 30, "name": "", "kind": "MINION", "cost": None, "text": ""}
        state = game_adapter.GameAdapter._state(replace(frame, binding={**frame.binding,
            "mode": "arena", "own_starting_deck": [row]}))
        self.assertEqual(state["own_starting_deck"], [row])
        self.assertNotIn("own_starting_deck", game_adapter.GameAdapter._state(replace(frame,
            binding={**frame.binding, "mode": "constructed", "own_starting_deck": [row]})))
        with lab_logging.runtime_mode(skip_jsonschema=True):
            for malformed in ([{**row, "count": 29}], [{**row, "count": 15}] * 2, [{**row, "cost": False}]):
                with self.subTest(malformed=malformed), self.assertRaises(p.DecisionError):
                    sp.PolicyInput.from_request(_arena_request(malformed))

    def test_rewind_choice_links_source_card_and_current_result_in_compact_view(self):
        from mono_gameplay.policies import arena_play

        req = _arena_rewind_sands_of_time_request()
        inp = sp.PolicyInput.from_request(req)
        policy = arena_play.ArenaPlayPolicy(evidence_provider=lambda _: _evidence())
        compact = policy._build_request(inp, inp.legal_actions)
        choice = compact.value["choice"]
        cards = compact.value["cards"]
        self.assertEqual(choice["rewind_cost"], 0)
        src_ref = choice.get("rewind_source_card")
        self.assertIsNotNone(src_ref)
        self.assertEqual(cards[src_ref]["name"], "时间之沙")
        self.assertEqual(choice.get("rewind_current_result"), [181])
        self.assertIn("回溯", policy.single_prompt)

    def test_powered_up_propagates_for_all_self_entities_in_compact_view_v2(self):
        from mono_gameplay.policies import arena_play
        from tests.test_warrior_beam_policy import _card_def, _entity

        req = _arena_request()
        snap = req["payload"]["snapshot"]
        obs = snap["state"]["observation"]
        base_hand = len(obs["self"]["hand_entity_ids"])
        base_opp = len(obs["opponent"]["board_entity_ids"])
        obs["entities"].extend([
            _entity(91, "BE_303", "hand", base_hand, "self", "minion", cost=5, atk=3, hp=3, counters={"powered_up": 1}),
            _entity(92, "BE_303", "hand", base_hand + 1, "self", "minion", cost=5, atk=3, hp=3, counters={"powered_up": 0}),
            _entity(93, "SYN_PLAIN", "hand", base_hand + 2, "self", "minion", cost=2, atk=2, hp=3, counters={"powered_up": None}),
            _entity(94, "SYN_PLAIN", "play", base_opp, "opponent", "minion", cost=2, atk=2, hp=3, counters={"powered_up": 1}),
        ])
        obs["self"]["hand_entity_ids"] = [*obs["self"]["hand_entity_ids"], 91, 92, 93]
        obs["opponent"]["board_entity_ids"] = [*obs["opponent"]["board_entity_ids"], 94]
        obs["entities"].sort(key=lambda row: row["entity_id"])
        snap["state"]["card_catalog"]["cards"].extend([
            {**_card_def("BE_303", "minion", text="战吼：若已满足条件，对所有敌人造成4点伤害。"), "name": "灼拳智者"},
            {**_card_def("SYN_PLAIN", "minion", text=""), "name": "白板怪"},
        ])
        obs["state_hash"] = p.state_hash(obs)
        snap["context"]["decision_fingerprint"] = wire.snapshot_fingerprint(snap)
        for row in snap["legal_actions"]:
            row["candidate_id"] = wire.candidate_id(snap["context"], row["action"])
        inp = sp.PolicyInput.from_request(req)
        policy = arena_play.ArenaPlayPolicy(evidence_provider=lambda _: _evidence())
        compact = policy._build_request(inp, inp.legal_actions)
        ents = compact.value["entities"]
        self.assertIs(ents["91"]["powered_up"], True)
        self.assertIs(ents["92"]["powered_up"], False)
        self.assertNotIn("powered_up", ents["93"])
        self.assertNotIn("powered_up", ents["94"])
        self.assertIn("powered_up", policy.single_prompt)

    def test_arena_play_injects_board_tactics_cached_deck_gameplan_and_confirmed_next_turn_plan(self):
        from mono_gameplay.policies import arena_play, deck_gameplan, llm_contract

        deck = [
            {"card_id": "WW_041", "count": 10, "name": "排污助理", "kind": "MINION", "cost": 2, "text": "战吼，亡语：将一张淤泥桶置于你的牌库底。"},
            {"card_id": "WW_042", "count": 10, "name": "废物清理工", "kind": "MINION", "cost": 4, "text": "在你的回合结束时，摧毁你牌库底的三张牌。"},
            {"card_id": "CORE_CS2_062", "count": 10, "name": "地狱烈焰", "kind": "SPELL", "cost": 3, "text": "对所有角色造成3点伤害。"},
        ]
        gp_calls = 0

        def fake_gp_transport(payload, _timeout):
            nonlocal gp_calls
            gp_calls += 1
            body = {
                "archetype": "中速节奏淤泥术",
                "mulligan": "优先留排污助理，有排污助理时可留废物清理工。",
                "gameplan": "前中期埋淤泥桶接4费7/7清理工抢死节奏，劣势靠地狱烈焰返场。",
                "pitfalls": ["非临近疲劳时别因烧牌库底错过4费7/7节奏点。"],
            }
            return {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(body, ensure_ascii=False)}]}]}

        with tempfile.TemporaryDirectory(dir=p.ROOT / "local") as tmp:
            cache_dir = Path(tmp) / "gameplans"
            # 1. Generate and cache once; second call hits disk cache with 0 extra LLM calls.
            gp1 = deck_gameplan.ensure_deck_gameplan(
                deck, deck_class="WARLOCK", mode="underground",
                transport=fake_gp_transport, cache_dir=cache_dir,
            )
            gp2 = deck_gameplan.ensure_deck_gameplan(
                deck, deck_class="WARLOCK", mode="underground",
                transport=fake_gp_transport, cache_dir=cache_dir,
            )
            self.assertIsNotNone(gp1)
            self.assertEqual(gp1, gp2)
            self.assertEqual(gp_calls, 1)

            # 2. ArenaPlayPolicy loads cached deck_gameplan + injects universal board_tactics + confirmed next_turn_plan.
            seen_views = []

            def fake_play_transport(payload, _timeout):
                view = json.loads(payload["input"][1]["content"][0]["text"])
                llm_contract.validate_input(view)
                seen_views.append(view)
                ans = {"picks": [0], "reason": "按计划施压", "next_turn_plan": "下回合继续拍7/7施压"}
                return {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(ans, ensure_ascii=False)}]}]}

            policy = arena_play.ArenaPlayPolicy(
                model="o4-mini", reasoning_effort="low",
                transport=fake_play_transport,
                gameplan_cache_dir=cache_dir,
                evidence_provider=lambda _: _evidence(),
            )
            req_t5 = _arena_request(deck)
            req_t5["payload"]["snapshot"]["state"]["observation"]["turn"] = 5
            req_t5["payload"]["snapshot"]["state"]["observation"]["state_hash"] = p.state_hash(req_t5["payload"]["snapshot"]["state"]["observation"])
            req_t5["payload"]["snapshot"]["context"]["decision_fingerprint"] = wire.snapshot_fingerprint(req_t5["payload"]["snapshot"])
            for row in req_t5["payload"]["snapshot"]["legal_actions"]:
                row["candidate_id"] = wire.candidate_id(req_t5["payload"]["snapshot"]["context"], row["action"])
            inp_t5 = sp.PolicyInput.from_request(req_t5)
            d1 = policy.decide(inp_t5)
            self.assertEqual(d1.status, "act")
            ex1 = seen_views[0]["extra_info"]
            self.assertIn("board_tactics", ex1)
            self.assertNotIn("deck_tactics", ex1)
            self.assertEqual(ex1["deck_context"]["deck_gameplan"]["archetype"], "中速节奏淤泥术")
            self.assertNotIn("match_plan_context", ex1)

            # Confirm execution report -> next own turn (turn 7) receives match_plan_context once!
            policy.observe_plan_report(inp_t5.contract_id, inp_t5.request_id, confirmed=True)
            req_t7 = deepcopy(req_t5)
            req_t7["request_id"] = "req-arena-t7"
            req_t7["payload"]["snapshot"]["state"]["observation"]["turn"] = 7
            req_t7["payload"]["snapshot"]["state"]["observation"]["state_hash"] = p.state_hash(req_t7["payload"]["snapshot"]["state"]["observation"])
            req_t7["payload"]["snapshot"]["context"]["decision_fingerprint"] = wire.snapshot_fingerprint(req_t7["payload"]["snapshot"])
            for row in req_t7["payload"]["snapshot"]["legal_actions"]:
                row["candidate_id"] = wire.candidate_id(req_t7["payload"]["snapshot"]["context"], row["action"])
            policy.decide(sp.PolicyInput.from_request(req_t7))
            self.assertEqual(
                seen_views[1]["extra_info"]["match_plan_context"],
                {"source_turn": 5, "next_turn_plan": "下回合继续拍7/7施压"},
            )

            # 3. Fail-open when gameplan LLM fails.
            bad_deck = [{**deck[0], "count": 30}]
            self.assertIsNone(deck_gameplan.ensure_deck_gameplan(
                bad_deck, deck_class="WARLOCK",
                transport=lambda *_: (_ for _ in ()).throw(TimeoutError("boom")),
                cache_dir=cache_dir,
            ))

    def test_custom_pluggable_policy_extension_reuses_unified_llm_policy_without_duplication(self):
        from mono_gameplay.policies import general_llm, llm_contract, llm_core

        class CustomDeckExtension(llm_core.PolicyExtension):
            policy_name = "custom_sludge_test"
            version = "custom-sludge-v1"
            route = "custom_sludge"
            guidance_id = "custom_sludge_guidance_v1"

            def system_prompts(self):
                return general_llm.SINGLE_SYSTEM_PROMPT, general_llm.PLAN_SYSTEM_PROMPT, None

            def extra_features(self):
                return ("custom_plugin_slot",)

        seen = []

        def transport(payload, _timeout):
            view = json.loads(payload["input"][1]["content"][0]["text"])
            llm_contract.validate_input(view)
            seen.append(view)
            return {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps({"picks": [0], "reason": "ok", "next_turn_plan": None})}]}]}

        pol = llm_core.UnifiedLLMPolicy(CustomDeckExtension(), transport=transport, evidence_provider=lambda _: _evidence())
        desc = pol.descriptor()
        self.assertEqual(desc.name, "custom_sludge_test")
        self.assertIn("board_tactics_projection", desc.config["features"])
        self.assertIn("confirmed_next_turn_plan", desc.config["features"])
        self.assertIn("custom_plugin_slot", desc.config["features"])
        decision = pol.decide(sp.PolicyInput.from_request(_non_warrior_request()))
        self.assertEqual(decision.metadata["generator_kind"], "llm")
        self.assertIn("board_tactics", seen[0]["extra_info"])

    def test_board_tactics_handles_windfury_frozen_cant_attack_inactive_taunts_and_hero_weapon_durability(self):
        from mono_gameplay.policies import llm_core
        from tests.test_warrior_beam_policy import _entity

        obs = {
            "turn": 8,
            "observation_id": "obs-bt-edge",
            "self": {
                "hero_entity_id": 1,
                "weapon_entity_id": 3,
                "board_entity_ids": [],
                "max_board_slots": 7,
            },
            "opponent": {
                "hero_entity_id": 2,
                "board_entity_ids": [10, 11, 12, 13, 14, 15],
            },
            "entities": [
                # Friendly Windfury hero with 3/1 weapon (hero attack=3, attacks_remaining=2 -> only 1 weapon swing = 3 dmg!)
                _entity(1, "HERO_01", "play", 0, "self", "hero", atk=3, hp=10, attacks_remaining=2),
                _entity(3, "SYN_WEP", "play", 0, "self", "weapon", atk=3, durability=1),
                _entity(2, "HERO_02", "play", 0, "opponent", "hero", atk=0, hp=5),
                # Enemy 6/6 Windfury -> 12 threat
                _entity(10, "E_WF", "play", 0, "opponent", "minion", atk=6, hp=6, keywords=["windfury"]),
                # Enemy 8/8 Frozen -> 0 threat
                _entity(11, "E_FRZ", "play", 1, "opponent", "minion", atk=8, hp=8, keywords=["frozen"]),
                # Enemy 4/5 cant_attack_raw=1 -> 0 threat
                _entity(12, "E_CA", "play", 2, "opponent", "minion", atk=4, hp=5, counters={"cant_attack_raw": 1}),
                # Enemy dormant taunt -> excluded from active taunt_targets and threat
                {**_entity(13, "E_DT", "play", 3, "opponent", "minion", atk=5, hp=5, keywords=["taunt"]),
                 "attributes": {**_entity(13, "E_DT", "play", 3, "opponent", "minion", atk=5, hp=5)["attributes"], "dormant": True}},
                # Enemy stealthed taunt -> excluded from active taunt_targets, still 2 threat
                _entity(14, "E_ST", "play", 4, "opponent", "minion", atk=2, hp=2, keywords=["taunt", "stealth"]),
                # Active enemy taunt -> included in taunt_targets and 1 threat
                _entity(15, "E_AT", "play", 5, "opponent", "minion", atk=1, hp=4, keywords=["taunt"]),
            ],
        }
        legal_actions = [
            {"candidate_id": "c-face", "action": {"kind": "attack", "source_entity_id": 1, "target_entity_id": 2}},
            {"candidate_id": "c-taunt", "action": {"kind": "attack", "source_entity_id": 1, "target_entity_id": 15}},
        ]
        bt = llm_core.build_board_tactics(obs, legal_actions)
        # Weapon breaks after 1 swing -> 3 dmg, NOT 6, so NOT lethal vs 5 HP opponent!
        self.assertEqual(bt["confirmed_face_attack_damage"], 3)
        self.assertFalse(bt["confirmed_lethal_visible"])
        # Enemy threat: 6*2 (windfury) + 2 (stealth) + 1 (active taunt) = 15 >= 10 HP -> enemy_lethal_visible=True
        self.assertEqual(bt["enemy_board_attack"], 15)
        self.assertTrue(bt["enemy_lethal_visible"])
        # Only active taunt (15) appears in combined_attack_on_enemy_taunts (dormant 13 and stealthed 14 excluded)
        self.assertEqual([t["entity"] for t in bt["combined_attack_on_enemy_taunts"]], [15])
        self.assertEqual(bt["combined_attack_on_enemy_taunts"][0]["combined_attack"], 3)

    def test_gameplan_validation_errors_are_fail_open_and_transient_failure_is_not_permanently_memoized(self):
        from mono_gameplay.policies import arena_play, deck_gameplan

        deck = [{"card_id": "WW_041", "count": 30, "name": "排污助理", "kind": "MINION", "cost": 2, "text": ""}]
        with tempfile.TemporaryDirectory(dir=p.ROOT / "local") as tmp:
            cache_dir = Path(tmp) / "gp"
            # 1. Invalid (model, effort) fails open (returns None, does not raise).
            self.assertIsNone(deck_gameplan.ensure_deck_gameplan(
                deck, deck_class="WARLOCK", model="o4-mini", effort="none", cache_dir=cache_dir,
            ))
            # 2. Truncated response (status=incomplete) fails open cleanly instead of silently misparsing.
            self.assertIsNone(deck_gameplan.ensure_deck_gameplan(
                deck, deck_class="WARLOCK", model="o4-mini", effort="low", cache_dir=cache_dir,
                transport=lambda _p, _t: {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": []},
            ))
            # 3. ArenaExtension does not permanently memoize a transient None failure; picks up disk cache later!
            ext = arena_play.ArenaExtension(
                gameplan_cache_dir=cache_dir,
                auto_generate_gameplan=True,
                gameplan_transport=lambda *_: (_ for _ in ()).throw(TimeoutError("transient")),
            )
            self.assertIsNone(ext._resolve_gameplan(deck, "WARLOCK"))
            good = {
                "archetype": "测试淤泥术", "mulligan": "留低费", "gameplan": "中期压制", "pitfalls": ["别空过"],
            }
            saved = deck_gameplan.ensure_deck_gameplan(
                deck, deck_class="WARLOCK", model="o4-mini", effort="low", cache_dir=cache_dir,
                transport=lambda _p, _t: {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(good, ensure_ascii=False)}]}]},
            )
            self.assertIsNotNone(saved)
            self.assertEqual(ext._resolve_gameplan(deck, "WARLOCK"), saved)


def _arena_rewind_sands_of_time_request(*, match_id: str = "match-arena-rewind-1") -> dict:
    """Live-modeled Arena Match 5 Step 32: Mage threatens 13 board attack + Spell Damage +2;
    DK played Sands of Time (1 mana, 8 mana left), got weak 0-mana Shaman spell Static Shock,
    and must choose Keep Timeline (TIME_000ta, entity 183) vs Rewind Timeline (TIME_000tb, entity 184).
    """
    from tests.test_warrior_llm_policy import _card_def, _entity as _e, _make_v2_request

    entities = [
        _e(10, "HERO_11", "hero", None, "self", "hero", atk=0, hp=17, max_hp=30, armor=0, attacks_remaining=0, counters={"attacks_this_turn": 0, "cant_attack_raw": 0, "extra_attacks_this_turn": 0}),
        _e(11, "HERO_11bp", "hero_power", None, "self", "hero_power", cost=2, counters={"uses_this_turn": 0}),
        _e(20, "HERO_08", "hero", None, "opponent", "hero", atk=0, hp=26, max_hp=30, armor=0),
        _e(21, "HERO_08bp", "hero_power", None, "opponent", "hero_power", cost=2, counters={"uses_this_turn": 0}),
        # Self board
        _e(54, "BE_861", "play", 0, "self", "minion", cost=4, atk=2, hp=3, max_hp=5, keywords=["taunt", "reborn", "deathrattle"]),
        # Self hand (including 181 Static Shock just discovered from Sands of Time)
        _e(50, "BE_044", "hand", 0, "self", "minion", cost=3, atk=3, hp=3, max_hp=3),
        _e(42, "BE_298", "hand", 1, "self", "minion", cost=2, atk=2, hp=2, max_hp=2),
        _e(132, "BE_861", "hand", 2, "self", "minion", cost=4, atk=2, hp=5, max_hp=5, keywords=["taunt", "reborn", "deathrattle"]),
        _e(133, "VAC_427", "hand", 3, "self", "spell", cost=2),
        _e(149, "CORE_RLK_042", "hand", 4, "self", "spell", cost=2),
        _e(48, "VAC_425", "hand", 5, "self", "location", cost=4, hp=3, max_hp=3, counters={"location_cooldown": 0}),
        _e(181, "EDR_001", "hand", 6, "self", "spell", cost=0),
        # Opponent board: 13 attack + Spell Damage +2 + 5/5 Stealth + 2/4 DS Taunt
        _e(138, "VAC_933", "play", 0, "opponent", "minion", cost=3, atk=2, hp=2, max_hp=4, tribes=["pirate"]),
        _e(101, "WW_001t", "play", 1, "opponent", "minion", cost=1, atk=2, hp=1, max_hp=3, keywords=["rush"]),
        _e(153, "TIME_711", "play", 2, "opponent", "minion", cost=3, atk=2, hp=4, max_hp=4, keywords=["spell_power"]),
        _e(157, "CORE_EX1_028", "play", 3, "opponent", "minion", cost=5, atk=5, hp=5, max_hp=5, keywords=["stealth"], tribes=["beast"]),
        _e(169, "VAC_404", "play", 4, "opponent", "minion", cost=3, atk=2, hp=4, max_hp=4, keywords=["taunt", "divine_shield", "deathrattle"]),
        # Rewind choice entities
        _e(183, "TIME_000ta", "choice", 0, "self", "spell", cost=0),
        _e(184, "TIME_000tb", "choice", 1, "self", "spell", cost=0),
    ]
    names = {
        "HERO_11": ("巫妖王", ["deathknight"]),
        "HERO_11bp": ("食尸鬼冲锋", ["deathknight"]),
        "HERO_08": ("吉安娜", ["mage"]),
        "HERO_08bp": ("火焰冲击", ["mage"]),
        "BE_861": ("晶石魔像", ["neutral"]),
        "BE_044": ("F3TCH3R寻回机", ["neutral"]),
        "BE_298": ("洞见之子", ["deathknight"]),
        "VAC_427": ("甜筒殡淇淋", ["deathknight"]),
        "CORE_RLK_042": ("死亡脚步", ["deathknight"]),
        "VAC_425": ("大地之末号", ["deathknight"]),
        "EDR_001": ("静电震击", ["shaman"]),
        "TIME_EVENT_999": ("时间之沙", ["neutral"]),
        "VAC_933": ("粗暴的猢狲", ["neutral"]),
        "WW_001t": ("脱逃的穴居人", ["neutral"]),
        "TIME_711": ("烙欧克", ["neutral"]),
        "CORE_EX1_028": ("荆棘谷猛虎", ["neutral"]),
        "VAC_404": ("呓语魔橱", ["mage"]),
        "TIME_000ta": ("维持时间线", ["neutral"]),
        "TIME_000tb": ("回溯时间线", ["neutral"]),
    }
    cards = [
        _card_def("HERO_11", "hero", cost=0, hp=30, text=""),
        _card_def("HERO_11bp", "hero_power", cost=2, text="召唤一个1/1并具有冲锋的食尸鬼。它在回合结束时死亡。"),
        _card_def("HERO_08", "hero", cost=0, hp=30, text=""),
        _card_def("HERO_08bp", "hero_power", cost=2, text="造成1点伤害。"),
        _card_def("BE_861", "minion", cost=4, atk=2, hp=5, keywords=["taunt", "reborn", "deathrattle"], text="<b>嘲讽</b>。<b>复生</b>。<b>亡语：</b>为你的英雄恢复3点生命值。"),
        _card_def("BE_044", "minion", cost=3, atk=3, hp=3, text="<b>战吼：</b><b>拼装</b>一张法力值消耗为（4）的随从牌。"),
        _card_def("BE_298", "minion", cost=2, atk=2, hp=2, text="<b>战吼：</b><b>发现</b>一张鲜血，冰霜或邪恶符文牌。并对应获得<b>吸血</b>，<b>复生</b>或<b>突袭</b>。"),
        _card_def("VAC_427", "spell", cost=2, text="造成3点伤害。消耗3份<b>残骸</b>，在你的回合结束时将本牌移回你的手牌。"),
        _card_def("CORE_RLK_042", "spell", cost=2, text="<b>冻结</b>一个角色。<b>发现</b>一张法术牌。"),
        _card_def("VAC_425", "location", cost=4, hp=3, text="造成3点伤害，随机分配到所有敌人身上。在一个友方随从死亡后，重新开启本地标。"),
        _card_def("EDR_001", "spell", cost=0, text="对一个随从造成1点伤害。在本回合中，使你的英雄获得+1攻击力。"),
        _card_def("TIME_EVENT_999", "spell", cost=1, text="<b>回溯</b>。<b>发现</b>一张任意职业的法术牌。<i>（在<b>回溯</b>后改为你的职业！）</i>"),
        _card_def("VAC_933", "minion", cost=3, atk=2, hp=4, tribes=["pirate"], text="每当其他友方海盗攻击时，使其获得+1/+1。"),
        _card_def("WW_001t", "minion", cost=1, atk=2, hp=3, keywords=["rush"], text="<b>突袭</b>"),
        _card_def("TIME_711", "minion", cost=3, atk=2, hp=4, keywords=["spell_power"], text="<b>法术伤害+2</b>"),
        _card_def("CORE_EX1_028", "minion", cost=5, atk=5, hp=5, keywords=["stealth"], tribes=["beast"], text="<b>潜行</b>"),
        _card_def("VAC_404", "minion", cost=3, atk=2, hp=4, keywords=["taunt", "divine_shield", "deathrattle"], text="<b>嘲讽</b>。<b>圣盾</b>。<b>亡语：</b>随机将2张法师法术牌置入你的手牌。"),
        _card_def("TIME_000ta", "spell", cost=0, text="什么都不做。<i>这条时间线很完美！</i>"),
        _card_def("TIME_000tb", "spell", cost=0, text="<b>回溯</b>这张牌的效果。"),
    ]
    for c in cards:
        nm, clss = names[c["card_id"]]
        c["name"] = nm
        c["classes"] = clss
    for ent in entities:
        nm, clss = names[ent["card_id"]]
        ent["effective_name"] = nm
        if ent["card_type"] == "hero":
            ent["effective_classes"] = clss
    actions = [
        {"kind": "choose", "choice_id": 13, "entity_ids": [183]},
        {"kind": "choose", "choice_id": 13, "entity_ids": [184]},
    ]
    req = _make_v2_request(
        phase="choice",
        mana=8,
        entities=entities,
        self_board=[54],
        opp_board=[138, 101, 153, 157, 169],
        self_hand=[50, 42, 132, 133, 149, 48, 181],
        actions=actions,
        catalog_cards=cards,
        choice={
            "choice_id": 13,
            "kind": "general_single",
            "source_entity_id": None,
            "min_selections": 1,
            "max_selections": 1,
            "candidate_entity_ids": [183, 184],
        },
        decision_seq=32,
    )
    snap = req["payload"]["snapshot"]
    snap["context"]["match_id"] = match_id
    snap["control"]["match_id"] = match_id
    snap["context"]["mode"] = "arena"
    obs = snap["state"]["observation"]
    obs["turn"] = 17
    obs["entities"].append(_e(52, "TIME_EVENT_999", "graveyard", None, "self", "spell", cost=1))
    obs["entities"][-1]["effective_name"] = "时间之沙"
    obs["entities"].sort(key=lambda row: row["entity_id"])
    obs["self"]["graveyard_entity_ids"] = [52]
    obs["self"]["resources"]["mana_max"] = 9
    obs["self"]["resources"]["mana_used"] = 1
    obs["self"]["resources"]["counters"] = {"corpses_available": 8, "corpses_spent": 3}
    snap["history"] = {
        "from_seq": 1,
        "to_seq": 3,
        "events": [
            {"seq": 1, "turn": 17, "observed_at_ms": 1000, "observation_id": "obs-0", "kind": "turn_started", "actor": "self", "entity_ids": [], "card_ids": [], "action": None, "changes": []},
            {"seq": 2, "turn": 17, "observed_at_ms": 1100, "observation_id": "obs-1", "kind": "public_change", "actor": "self", "entity_ids": [52], "card_ids": ["TIME_EVENT_999"], "action": None, "changes": [{"entity_id": 52, "field": "zone", "before": "hand", "after": None}]},
            {"seq": 3, "turn": 17, "observed_at_ms": 1200, "observation_id": "obs-2", "kind": "public_change", "actor": "self", "entity_ids": [181], "card_ids": ["EDR_001"], "action": None, "changes": [{"entity_id": 181, "field": "zone", "before": "choice", "after": "hand"}]},
        ],
    }
    obs["state_hash"] = p.state_hash(obs)
    snap["context"]["decision_fingerprint"] = wire.snapshot_fingerprint(snap)
    snap["legal_actions"] = [
        {"candidate_id": wire.candidate_id(snap["context"], act), "action": deepcopy(act)}
        for act in actions
    ]
    wire.validate(req, "decision_request")
    return req


@unittest.skipUnless(
    os.environ.get("RUN_LIVE_LLM_TESTS") == "1",
    "Set RUN_LIVE_LLM_TESTS=1 to run live LLM regression cases against http://127.0.0.1:5001/v1/responses.",
)
class LiveArenaPlayRegressionTests(unittest.TestCase):
    """Live LLM regression cases captured from real Underground Arena matches."""

    def test_arena_sands_of_time_chooses_rewind_when_facing_lethal_board_with_weak_shaman_spell(self):
        from mono_gameplay.policies import arena_play

        req = _arena_rewind_sands_of_time_request()
        inp = sp.PolicyInput.from_request(req)
        by_cid = {row["candidate_id"]: row["action"] for row in inp.legal_actions}
        results = []
        for trial in range(3):
            policy = arena_play.ArenaPlayPolicy(
                model="o4-mini",
                reasoning_effort="low",
                evidence_provider=lambda _: _evidence(),
            )
            decision = policy.decide(inp)
            self.assertEqual(decision.status, "act", f"trial {trial}: {decision}")
            action = by_cid[decision.steps[0].candidate_id]
            results.append((action["entity_ids"], decision.reason))
        rewind_hits = sum(1 for eids, _ in results if eids == [184])
        self.assertEqual(
            rewind_hits,
            3,
            f"Expected Rewind Timeline [184] in 3/3 trials, got {rewind_hits}/3: {results}",
        )


if __name__ == "__main__":
    unittest.main()
