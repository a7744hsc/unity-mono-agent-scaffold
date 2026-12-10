"""Focused unit, protocol, sequence_change, and replay tests for warrior_llm_v6."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mono_gameplay import (
    action_execution,
    decision_loop as loop,
    decision_protocol_v1 as p,
    decision_protocol_v2 as wire,
    game_adapter as adapters,
    game_observation as observations,
    policy_api as sp,
    policy_client as clients,
    policy_service,
    service_stack,
)
from mono_gameplay.policies import compact_player_view_v2 as v2
from mono_gameplay.policies.cannon_warrior import beam
from mono_gameplay.policies.cannon_warrior import llm_tactical as tactical_v5
from tests.test_decision_runtime import fixture, running_service
from tests.test_warrior_compact_llm_policy import _evidence
from tests.test_warrior_llm_policy import _choice_request
from tests.test_warrior_tactical_llm_policy import V5_DESCRIPTOR_SHA256, V5_PROMPT_SHA256
from tools import evaluate_policy_benchmark as bench


def _responses_plan(picks: list[int], reason: str = "多步计划") -> dict:
    return {
        "status": "completed",
        "output": [{
            "type": "message",
            "content": [{
                "type": "output_text",
                "text": p.canonical({"picks": picks, "reason": reason}).decode(),
            }],
        }],
    }


def _responses_pick(pick: int, reason: str = "单步选择") -> dict:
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


def _chat_tool_plan(picks: list[int], reason: str = "tool_choice 多步计划") -> dict:
    return {
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "content": "",
                "tool_calls": [{
                    "id": "call_plan_1",
                    "type": "function",
                    "function": {
                        "name": "hearthstone_compact_plan",
                        "arguments": p.canonical({"picks": picks, "reason": reason}).decode(),
                    },
                }],
            },
        }],
    }


def _entity(
    entity_id: int,
    *,
    card_id: str,
    card_type: str,
    controller: str,
    zone: str,
    position: int | None = None,
    attack: int | None = None,
    health: int | None = None,
    max_health: int | None = None,
    armor: int | None = None,
    cost: int | None = None,
    cost_currency: str | None = None,
    durability: int | None = None,
    charges: int | None = None,
    attacks_remaining: int | None = None,
    exhausted: bool | None = None,
    silenced: bool | None = False,
    dormant: bool | None = False,
    keywords: list[str] | None = None,
    effects: list[dict] | None = None,
    counters: dict | None = None,
) -> dict:
    return {
        "entity_id": entity_id,
        "card_id": card_id,
        "card_type": card_type,
        "controller": controller,
        "visibility": "self" if (controller == "self" and zone == "hand") else "public",
        "zone": zone,
        "position": position,
        "attributes": {
            "attack": attack,
            "health": health,
            "max_health": max_health,
            "armor": armor,
            "cost": cost,
            "cost_currency": cost_currency,
            "durability": durability,
            "attacks_remaining": attacks_remaining,
            "exhausted": exhausted,
            "silenced": silenced,
            "dormant": dormant,
            "charges": charges,
        },
        "keywords": list(keywords or []),
        "effects": list(effects or []),
        "counters": dict(counters or {}),
    }


def _main_action_frame_and_request(
    *,
    mana_available: int = 5,
    max_actions: int = 8,
    remaining_time_ms: int | None = 45000,
    self_board_extra: list[dict] | None = None,
    attacker_attacks_remaining: int = 1,
) -> tuple[observations.Frame, dict]:
    """Build a valid traditional main_action Frame + v2 decision_request with rich candidates."""
    entities = [
        _entity(1, card_id="HERO_01", card_type="hero", controller="self", zone="hero",
                attack=2, health=30, max_health=30, armor=0, attacks_remaining=1, exhausted=False,
                counters={"attacks_this_turn": 0}),
        _entity(2, card_id="HERO_01bp", card_type="hero_power", controller="self", zone="hero_power",
                cost=2, cost_currency="mana", exhausted=False),
        _entity(3, card_id="WPN_CANNON", card_type="weapon", controller="self", zone="weapon",
                attack=2, durability=2, cost=3, cost_currency="mana"),
        _entity(10, card_id="CAP_104", card_type="minion", controller="self", zone="hand", position=0,
                attack=2, health=3, max_health=3, cost=2, cost_currency="mana"),
        _entity(11, card_id="SPELL_RIFT", card_type="spell", controller="self", zone="hand", position=1,
                cost=1, cost_currency="mana"),
        _entity(12, card_id="LOC_DEPTHS", card_type="location", controller="self", zone="hand", position=2,
                cost=1, cost_currency="mana", charges=2, counters={"location_cooldown": 0}),
        _entity(13, card_id="CAP_101", card_type="minion", controller="self", zone="hand", position=3,
                attack=3, health=1, max_health=1, cost=3, cost_currency="mana"),
        _entity(20, card_id="DUCK_1", card_type="minion", controller="self", zone="play", position=0,
                attack=1, health=1, max_health=1, cost=1, cost_currency="mana",
                attacks_remaining=attacker_attacks_remaining, exhausted=False, keywords=["rush"],
                counters={"attacks_this_turn": 0}),
        _entity(21, card_id="PIRATE_1", card_type="minion", controller="self", zone="play", position=1,
                attack=2, health=2, max_health=2, cost=1, cost_currency="mana",
                attacks_remaining=1, exhausted=False, counters={"attacks_this_turn": 0}),
        _entity(22, card_id="LOC_ACTIVE", card_type="location", controller="self", zone="play", position=2,
                cost=1, cost_currency="mana", charges=2, exhausted=False,
                counters={"location_cooldown": 0}),
        _entity(50, card_id="HERO_08", card_type="hero", controller="opponent", zone="hero",
                attack=0, health=25, max_health=30, armor=0, counters={"attacks_this_turn": 0}),
        _entity(51, card_id="HERO_08bp", card_type="hero_power", controller="opponent", zone="hero_power",
                cost=2, cost_currency="mana", exhausted=False),
        _entity(60, card_id="OPP_TAUNT", card_type="minion", controller="opponent", zone="play", position=0,
                attack=2, health=3, max_health=3, cost=3, cost_currency="mana",
                attacks_remaining=0, exhausted=True, keywords=["taunt"],
                counters={"attacks_this_turn": 0}),
    ]
    self_board_ids = [20, 21, 22]
    if self_board_extra:
        for idx, extra in enumerate(self_board_extra, start=len(self_board_ids)):
            item = deepcopy(extra)
            item["position"] = idx
            entities.append(item)
            self_board_ids.append(item["entity_id"])
    entities.sort(key=lambda row: row["entity_id"])

    obs = {
        "observation_id": "obs-main-1",
        "observed_at_ms": 1000,
        "state_hash": "0" * 64,
        "turn": 5,
        "phase": "main_action",
        "active_side": "self",
        "remaining_time_ms": remaining_time_ms,
        "self": {
            "hero_entity_id": 1,
            "hero_power_entity_ids": [2],
            "weapon_entity_id": 3,
            "board_entity_ids": self_board_ids,
            "hand_entity_ids": [10, 11, 12, 13],
            "secret_entity_ids": [],
            "graveyard_entity_ids": [],
            "resources": {
                "mana_available": mana_available,
                "mana_max": 5,
                "mana_used": max(0, 5 - mana_available),
                "temporary_mana": 0,
                "overload_locked": 0,
                "overload_next_turn": 0,
                "counters": {},
            },
            "deck_count": 20,
            "initial_deck": None,
            "max_board_slots": 7,
            "max_hand_slots": 10,
            "fatigue": 0,
            "counters": {
                "cards_played_this_turn": 0,
                "minions_played_this_turn": 0,
                "spells_played_this_turn": 0,
                "hero_power_uses_this_turn": 0,
                "rope_active": 0,
                "rope_remaining_ms": None,
            },
        },
        "opponent": {
            "hero_entity_id": 50,
            "hero_power_entity_ids": [51],
            "weapon_entity_id": None,
            "board_entity_ids": [60],
            "graveyard_entity_ids": [],
            "resources": {
                "mana_available": 4,
                "mana_max": 4,
                "mana_used": 0,
                "temporary_mana": 0,
                "overload_locked": 0,
                "overload_next_turn": 0,
                "counters": {},
            },
            "hand_count": 4,
            "deck_count": 21,
            "secret_count": 0,
            "fatigue": 0,
            "counters": {},
        },
        "entities": entities,
        "choice": None,
    }
    obs["state_hash"] = p.state_hash(obs)

    catalog = {
        "version": "synthetic-v6",
        "locale": "zhCN",
        "cards": [
            {"card_id": "HERO_01", "name": "加尔鲁什", "text": "", "card_type": "hero",
             "classes": ["warrior"], "tribes": [], "base_cost": None, "base_attack": 0,
             "base_health": 30, "base_durability": None, "keywords": []},
            {"card_id": "HERO_01bp", "name": "全副武装", "text": "获得2点护甲值。", "card_type": "hero_power",
             "classes": ["warrior"], "tribes": [], "base_cost": 2, "base_attack": None,
             "base_health": None, "base_durability": None, "keywords": []},
            {"card_id": "WPN_CANNON", "name": "手持火炮", "text": "在你的英雄攻击后，触发火炮手。", "card_type": "weapon",
             "classes": ["warrior"], "tribes": [], "base_cost": 3, "base_attack": 2,
             "base_health": None, "base_durability": 2, "keywords": []},
            {"card_id": "CAP_104", "name": "炸药工程师", "text": "你的海盗造成额外1点伤害。", "card_type": "minion",
             "classes": ["warrior"], "tribes": ["pirate"], "base_cost": 2, "base_attack": 2,
             "base_health": 3, "base_durability": None, "keywords": []},
            {"card_id": "SPELL_RIFT", "name": "灼热裂隙", "text": "对所有随从造成1点伤害。", "card_type": "spell",
             "classes": ["warrior"], "tribes": [], "base_cost": 1, "base_attack": None,
             "base_health": None, "base_durability": None, "keywords": []},
            {"card_id": "LOC_DEPTHS", "name": "赤红深渊", "text": "造成1点伤害并获得+2攻击力。", "card_type": "location",
             "classes": ["warrior"], "tribes": [], "base_cost": 1, "base_attack": None,
             "base_health": None, "base_durability": 2, "keywords": []},
            {"card_id": "CAP_101", "name": "火炮长", "text": "海盗。", "card_type": "minion",
             "classes": ["warrior"], "tribes": ["pirate"], "base_cost": 3, "base_attack": 3,
             "base_health": 1, "base_durability": None, "keywords": []},
            {"card_id": "DUCK_1", "name": "小鸭子", "text": "突袭", "card_type": "minion",
             "classes": ["neutral"], "tribes": ["beast"], "base_cost": 1, "base_attack": 1,
             "base_health": 1, "base_durability": None, "keywords": ["rush"]},
            {"card_id": "PIRATE_1", "name": "海盗水手", "text": "", "card_type": "minion",
             "classes": ["neutral"], "tribes": ["pirate"], "base_cost": 1, "base_attack": 2,
             "base_health": 2, "base_durability": None, "keywords": []},
            {"card_id": "LOC_ACTIVE", "name": "赤红深渊", "text": "造成1点伤害并获得+2攻击力。", "card_type": "location",
             "classes": ["warrior"], "tribes": [], "base_cost": 1, "base_attack": None,
             "base_health": None, "base_durability": 2, "keywords": []},
            {"card_id": "HERO_08", "name": "吉安娜", "text": "", "card_type": "hero",
             "classes": ["mage"], "tribes": [], "base_cost": None, "base_attack": 0,
             "base_health": 30, "base_durability": None, "keywords": []},
            {"card_id": "HERO_08bp", "name": "火焰冲击", "text": "造成1点伤害。", "card_type": "hero_power",
             "classes": ["mage"], "tribes": [], "base_cost": 2, "base_attack": None,
             "base_health": None, "base_durability": None, "keywords": []},
            {"card_id": "OPP_TAUNT", "name": "嘲讽怪", "text": "嘲讽", "card_type": "minion",
             "classes": ["neutral"], "tribes": [], "base_cost": 3, "base_attack": 2,
             "base_health": 3, "base_durability": None, "keywords": ["taunt"]},
        ],
    }
    capabilities = {
        "action_kinds": ["play_minion", "play_location", "play_weapon", "cast_spell", "activate_location", "attack", "hero_power", "end_turn"],
        "placement_modes": ["rightmost", "before_entity"],
        "placement_sides": ["self"],
        "mulligan_modes": ["replace_subset"],
        "choice_kinds": ["general_single"],
        "attack_sources": ["minion", "hero"],
        "sequence_supported": True,
        "targeted_minion_supported": True,
    }
    candidates = [
        {"kind": "play_minion", "source_entity_id": 10, "placement": {"mode": "rightmost", "side": "self"}},      # 0: 2 mana
        {"kind": "cast_spell", "source_entity_id": 11, "target_entity_id": None},                                 # 1: 1 mana
        {"kind": "play_location", "source_entity_id": 12, "placement": {"mode": "rightmost", "side": "self"}},    # 2: 1 mana
        {"kind": "play_minion", "source_entity_id": 13, "placement": {"mode": "rightmost", "side": "self"}},      # 3: 3 mana
        {"kind": "activate_location", "source_entity_id": 22, "target_entity_id": 21},                            # 4: 0 mana
        {"kind": "attack", "source_entity_id": 20, "target_entity_id": 60},                                       # 5: duck -> taunt
        {"kind": "attack", "source_entity_id": 21, "target_entity_id": 60},                                       # 6: pirate -> taunt
        {"kind": "attack", "source_entity_id": 1, "target_entity_id": 60},                                        # 7: hero -> taunt
        {"kind": "hero_power", "source_entity_id": 2, "target_entity_id": None},                                  # 8: 2 mana
        {"kind": "end_turn"},                                                                                     # 9: end_turn
    ]
    frame = observations.Frame(
        binding={"client_build": "synthetic-v6", "source": "synthetic", "match": "v6-test-match"},
        observation=obs,
        catalog=catalog,
        capabilities=capabilities,
        candidates=candidates,
        actor_bindings={"options": {}},
        observation_complete=True,
        outcome=None,
    )
    control = loop.synthetic_binding()
    context = {
        "contract_id": "contract-v6-test",
        "snapshot_id": "snapshot-v6-1",
        "decision_context_id": "context-v6-1",
        "observed_game_id": control["observed_game_id"],
        "match_id": control["match_id"],
        "controller_session_id": control["controller_session_id"],
        "connection_generation": control["connection_generation"],
        "client_build": "synthetic-v6",
        "mode": "constructed",
        "rules_version": "client-synthetic-v6",
        "decision_fingerprint": "0" * 64,
    }
    snapshot = {
        "context": context,
        "state": {"kind": "traditional", "observation": obs, "card_catalog": catalog, "interaction_rules": capabilities},
        "legal_actions": [{"candidate_id": "unbound", "action": deepcopy(act)} for act in candidates],
        "history": {"from_seq": 0, "to_seq": 0, "events": []},
        "quality": {"state": "sufficient", "legal_actions": "complete", "adapter": "ready", "decision": "required", "gaps": []},
        "consistency": {
            "method": "guarded",
            "status": "coherent",
            "observation_refs": ["obs-main-1"],
            "checks": {
                "match": "verified",
                "connection": "verified",
                "phase": "verified",
                "interaction": "verified",
                "state": "verified",
                "legal_actions": "verified",
            },
        },
        "control": control,
    }
    context["decision_fingerprint"] = wire.snapshot_fingerprint(snapshot)
    snapshot["legal_actions"] = [
        {"candidate_id": wire.candidate_id(context, act), "action": deepcopy(act)}
        for act in candidates
    ]
    req = {
        "schema_version": wire.VERSION,
        "message_type": "decision_request",
        "request_id": "req-v6-1",
        "contract_id": "contract-v6-test",
        "decision_seq": 1,
        "decision_budget_ms": 20000,
        "plan_budget_ms": 30000,
        "max_actions": max_actions,
        "payload": {
            "result": "decision",
            "snapshot": snapshot,
            "error_code": None,
        },
    }
    wire.validate(req, "decision_request")
    return frame, req


class WarriorPlannerLLMPolicyTests(unittest.TestCase):
    def test_v6_registration_descriptor_and_v5_identity_untouched(self):
        from mono_gameplay.policies.cannon_warrior import llm_planner as planner_v6

        # v5 identity MUST stay byte-for-byte pinned!
        d5 = tactical_v5.WarriorTacticalLLMPolicy(transport=lambda _p, _t: {}).descriptor()
        self.assertEqual(d5.artifact_sha256, V5_DESCRIPTOR_SHA256)
        self.assertEqual(tactical_v5.SYSTEM_PROMPT_SHA256, V5_PROMPT_SHA256)

        self.assertIn("warrior_llm_v6", sp.POLICY_NAMES)
        self.assertIn("warrior_llm_v6", sp.REASONING_EFFORT_POLICIES)
        self.assertIn("warrior_llm_v6", sp.MAX_OUTPUT_TOKENS_POLICIES)

        pol, _ = sp.resolve_policy("warrior_llm_v6")
        self.assertIsInstance(pol, planner_v6.WarriorPlannerLLMPolicy)
        d6 = pol.descriptor()
        self.assertEqual(d6.name, "warrior_llm_v6")
        self.assertEqual(d6.backend_kind, "llm")
        self.assertEqual(d6.config["deck_family"], "cannon_warrior")
        self.assertTrue(d6.config["requires_expected_deck_id"])
        self.assertEqual(d6.config["input_schema"], "compact_player_view_v2")
        self.assertEqual(d6.config["guidance"], "cannon_warrior_static_v5")
        self.assertEqual(v2.DEFAULT_TIMEOUT_MS, 15000)
        self.assertEqual(d6.config["timeout_ms"], 15000)
        self.assertEqual(d6.config["timeout_ms"], planner_v6.DEFAULT_TIMEOUT_MS)
        self.assertNotEqual(d6.artifact_sha256, d5.artifact_sha256)

        # CLI parsers accept warrior_llm_v6
        parsed_stack = service_stack.build_parser().parse_args(
            ["start", "--default-policy", "warrior_llm_v6", "--llm-model", "gemini-2.5-pro"]
        )
        self.assertEqual(parsed_stack.policy, "warrior_llm_v6")
        self.assertEqual(service_stack.effective_reasoning_effort(parsed_stack), "low")

        # PolicyCatalog selection + reopen roundtrip
        with tempfile.TemporaryDirectory(dir="local") as tmp:
            cat_dir = Path(tmp).resolve()
            catalog = policy_service.PolicyCatalog(
                cat_dir,
                default_backend="warrior_llm_v6",
                llm_model="gpt-synthetic",
                llm_reasoning_effort="low",
                llm_max_output_tokens=1536,
            )
            v6_state = catalog.select("warrior_llm_v6")
            self.assertEqual(v6_state.marker["name"], "warrior_llm_v6")
            self.assertEqual(v6_state.marker["config"]["reasoning_effort"], "low")
            self.assertEqual(v6_state.marker["config"]["max_output_tokens"], 1536)
            _, reopened = catalog.reopen(v6_state.store.directory, v6_state.marker)
            self.assertEqual(reopened.marker, v6_state.marker)

    def test_main_action_multi_step_responses_and_chat_completions_dual_channel(self):
        from mono_gameplay.policies.cannon_warrior import llm_planner as planner_v6

        _, req = _main_action_frame_and_request(mana_available=5, max_actions=8)
        seen_resp: list[dict] = []
        seen_chat: list[dict] = []

        pol_resp = planner_v6.WarriorPlannerLLMPolicy(
            model="gpt-5-mini",
            transport=lambda payload, _t: (seen_resp.append(payload) or _responses_plan([0, 4, 5, 6], "先工程师后地标双攻")),
            evidence_provider=lambda _inp: _evidence(),
        )
        pol_chat = planner_v6.WarriorPlannerLLMPolicy(
            model="gemini-2.5-pro",
            transport=lambda payload, _t: (seen_chat.append(payload) or _chat_tool_plan([0, 4, 5, 6], "先工程师后地标双攻")),
            evidence_provider=lambda _inp: _evidence(),
        )

        resp_wire = sp.execute_policy_request(pol_resp, req)
        chat_wire = sp.execute_policy_request(pol_chat, req)
        wire.validate_response(resp_wire, req)
        wire.validate_response(chat_wire, req)

        for out in (resp_wire, chat_wire):
            self.assertEqual(out["status"], "act")
            self.assertEqual(len(out["actions"]), 4)
            # Step 0 binds candidate_id; steps 1..N-1 are semantic intents (candidate_id=None)
            self.assertIsNotNone(out["actions"][0]["candidate_id"])
            self.assertTrue(all(step["candidate_id"] is None for step in out["actions"][1:]))
            self.assertEqual(
                [step["action"]["kind"] for step in out["actions"]],
                ["play_minion", "activate_location", "attack", "attack"],
            )

        # Prompt & JSON schema parity across /v1/responses and /v1/chat/completions
        resp_sys = seen_resp[0]["input"][0]["content"][0]["text"]
        resp_usr = seen_resp[0]["input"][1]["content"][0]["text"]
        chat_sys = seen_chat[0]["messages"][0]["content"]
        chat_usr = seen_chat[0]["messages"][1]["content"]
        self.assertEqual(resp_sys, chat_sys)
        self.assertEqual(resp_usr, chat_usr)
        resp_schema = seen_resp[0]["text"]["format"]["schema"]
        chat_tool = seen_chat[0]["tools"][0]["function"]
        self.assertEqual(seen_resp[0]["text"]["format"]["name"], "hearthstone_compact_plan")
        self.assertTrue(seen_resp[0]["text"]["format"]["strict"])
        self.assertEqual(chat_tool["name"], "hearthstone_compact_plan")
        self.assertEqual(chat_tool["parameters"], resp_schema)
        self.assertEqual(
            seen_chat[0]["tool_choice"],
            {"type": "function", "function": {"name": "hearthstone_compact_plan"}},
        )

    def test_non_main_action_phase_and_max_actions_1_use_single_step_pick_schema(self):
        from mono_gameplay.policies.cannon_warrior import llm_planner as planner_v6

        choice_req, _ = _choice_request()
        seen: list[dict] = []
        pol = planner_v6.WarriorPlannerLLMPolicy(
            model="gpt-5-mini",
            transport=lambda payload, _t: (seen.append(payload) or _responses_pick(1, "发现选1")),
            evidence_provider=lambda _inp: _evidence(),
        )
        out = sp.execute_policy_request(pol, choice_req)
        self.assertEqual(len(out["actions"]), 1)
        self.assertEqual(seen[0]["text"]["format"]["name"], "hearthstone_compact_pick")
        self.assertIn("pick", seen[0]["text"]["format"]["schema"]["properties"])
        self.assertNotIn("picks", seen[0]["text"]["format"]["schema"]["properties"])

        # main_action with max_actions=1 also stays single-step
        _, main_req = _main_action_frame_and_request(max_actions=1)
        seen.clear()
        out_single = sp.execute_policy_request(pol, main_req)
        self.assertEqual(len(out_single["actions"]), 1)
        self.assertEqual(seen[0]["text"]["format"]["name"], "hearthstone_compact_pick")

    def test_hard_safety_gate_strips_end_turn_from_multi_step_but_allows_single_end_turn(self):
        from mono_gameplay.policies.cannon_warrior import llm_planner as planner_v6

        _, req = _main_action_frame_and_request(mana_available=5)
        inp = sp.PolicyInput.from_request(req)

        # [play_minion(0), attack(5), end_turn(9)] -> truncated to [0, 5]
        pol_tail_end = planner_v6.WarriorPlannerLLMPolicy(
            transport=lambda _p, _t: _responses_plan([0, 5, 9], "出牌攻击结束"),
            evidence_provider=lambda _inp: _evidence(),
        )
        d_tail = pol_tail_end.decide(inp)
        self.assertEqual(len(d_tail.steps), 2)
        self.assertEqual([s.action["kind"] for s in d_tail.steps], ["play_minion", "attack"])
        self.assertIn("stripped_end_turn", d_tail.metadata["trim_reasons"])

        # [play_minion(0), end_turn(9), attack(5)] -> truncated before end_turn -> [0]
        pol_mid_end = planner_v6.WarriorPlannerLLMPolicy(
            transport=lambda _p, _t: _responses_plan([0, 9, 5], "误插end_turn"),
            evidence_provider=lambda _inp: _evidence(),
        )
        d_mid = pol_mid_end.decide(inp)
        self.assertEqual(len(d_mid.steps), 1)
        self.assertEqual(d_mid.steps[0].action["kind"], "play_minion")
        self.assertIn("stripped_end_turn", d_mid.metadata["trim_reasons"])

        # [end_turn(9), attack(5)] -> multi-step starting with end_turn falls back to beam!
        fallback_cid = req["payload"]["snapshot"]["legal_actions"][5]["candidate_id"]
        beam_dec = sp.PolicyDecision.act(fallback_cid, reason="beam", metadata={"generator_kind": "beam_search"})
        pol_head_end = planner_v6.WarriorPlannerLLMPolicy(
            transport=lambda _p, _t: _responses_plan([9, 5], "错误以end_turn开头"),
            evidence_provider=lambda _inp: _evidence(),
        )
        with patch.object(beam.WarriorBeamPolicy, "decide", return_value=beam_dec):
            d_head = pol_head_end.decide(inp)
        self.assertEqual(d_head.metadata["generator_kind"], "beam_fallback")

        # Single-step [end_turn(9)] -> allowed!
        pol_single_end = planner_v6.WarriorPlannerLLMPolicy(
            transport=lambda _p, _t: _responses_plan([9], "无事可做结束回合"),
            evidence_provider=lambda _inp: _evidence(),
        )
        d_single = pol_single_end.decide(inp)
        self.assertEqual(d_single.metadata["generator_kind"], "llm")
        self.assertEqual(len(d_single.steps), 1)
        self.assertEqual(d_single.steps[0].action["kind"], "end_turn")

    def test_deterministic_prevalidation_trims_duplicate_hand_mana_attacks_and_invalid_tail(self):
        from mono_gameplay.policies.cannon_warrior import llm_planner as planner_v6

        # 1) Duplicate hand card: [0 (id=10, 2m), 0 (id=10, 2m), 5 (attack)] -> [0]
        _, req = _main_action_frame_and_request(mana_available=5)
        inp = sp.PolicyInput.from_request(req)
        pol_dup = planner_v6.WarriorPlannerLLMPolicy(
            transport=lambda _p, _t: _responses_plan([0, 0, 5], "重复手牌"),
            evidence_provider=lambda _inp: _evidence(),
        )
        d_dup = pol_dup.decide(inp)
        self.assertEqual(len(d_dup.steps), 1)
        self.assertIn("duplicate_hand_card", d_dup.metadata["trim_reasons"])

        # 2) Exceeds mana_available: mana=3, [0 (2m), 3 (3m), 1 (1m)] -> [0]
        _, req_low_mana = _main_action_frame_and_request(mana_available=3)
        pol_mana = planner_v6.WarriorPlannerLLMPolicy(
            transport=lambda _p, _t: _responses_plan([0, 3, 1], "超费序列"),
            evidence_provider=lambda _inp: _evidence(),
        )
        d_mana = pol_mana.decide(sp.PolicyInput.from_request(req_low_mana))
        self.assertEqual(len(d_mana.steps), 1)
        self.assertIn("exceeded_mana", d_mana.metadata["trim_reasons"])

        # 3) Exceeds attacks_remaining: duck(20) has attacks_remaining=1 -> [5, 5] trims to [5]
        pol_atk1 = planner_v6.WarriorPlannerLLMPolicy(
            transport=lambda _p, _t: _responses_plan([5, 5], "超攻次"),
            evidence_provider=lambda _inp: _evidence(),
        )
        d_atk1 = pol_atk1.decide(inp)
        self.assertEqual(len(d_atk1.steps), 1)
        self.assertIn("exceeded_attacks_remaining", d_atk1.metadata["trim_reasons"])

        # 4) Windfury attacks_remaining=2 allows 2 attacks and trims 3rd!
        _, req_wf = _main_action_frame_and_request(mana_available=5, attacker_attacks_remaining=2)
        pol_wf = planner_v6.WarriorPlannerLLMPolicy(
            transport=lambda _p, _t: _responses_plan([5, 5, 5], "风怒连攻"),
            evidence_provider=lambda _inp: _evidence(),
        )
        d_wf = pol_wf.decide(sp.PolicyInput.from_request(req_wf))
        self.assertEqual(len(d_wf.steps), 2)
        self.assertIn("exceeded_attacks_remaining", d_wf.metadata["trim_reasons"])

        # 5) Duplicate hero_power or activate_location trimmed
        pol_hp = planner_v6.WarriorPlannerLLMPolicy(
            transport=lambda _p, _t: _responses_plan([8, 8], "重复技能"),
            evidence_provider=lambda _inp: _evidence(),
        )
        d_hp = pol_hp.decide(inp)
        self.assertEqual(len(d_hp.steps), 1)
        self.assertIn("duplicate_hero_power", d_hp.metadata["trim_reasons"])

        pol_loc = planner_v6.WarriorPlannerLLMPolicy(
            transport=lambda _p, _t: _responses_plan([4, 4], "重复地标"),
            evidence_provider=lambda _inp: _evidence(),
        )
        d_loc = pol_loc.decide(inp)
        self.assertEqual(len(d_loc.steps), 1)
        self.assertIn("duplicate_location_activation", d_loc.metadata["trim_reasons"])

        # 6) Invalid tail index [0, 99] trims to [0]; invalid step 0 [99] falls back to beam
        pol_tail_oob = planner_v6.WarriorPlannerLLMPolicy(
            transport=lambda _p, _t: _responses_plan([0, 99], "尾部越界"),
            evidence_provider=lambda _inp: _evidence(),
        )
        d_tail_oob = pol_tail_oob.decide(inp)
        self.assertEqual(len(d_tail_oob.steps), 1)
        self.assertIn("invalid_tail_index", d_tail_oob.metadata["trim_reasons"])

        fallback_cid = req["payload"]["snapshot"]["legal_actions"][0]["candidate_id"]
        beam_dec = sp.PolicyDecision.act(fallback_cid, reason="beam", metadata={"generator_kind": "beam_search"})
        pol_head_oob = planner_v6.WarriorPlannerLLMPolicy(
            transport=lambda _p, _t: _responses_plan([99, 0], "首步越界"),
            evidence_provider=lambda _inp: _evidence(),
        )
        with patch.object(beam.WarriorBeamPolicy, "decide", return_value=beam_dec):
            d_head_oob = pol_head_oob.decide(inp)
        self.assertEqual(d_head_oob.metadata["generator_kind"], "beam_fallback")
        self.assertEqual(d_head_oob.metadata["failure"], "candidate_not_offered")

        # 7) Board full truncation: 6 minions on board (1 slot left) -> [play_minion(0), play_minion(3)] trims to [0]
        extra = [
            _entity(30 + i, card_id="DUCK_1", card_type="minion", controller="self", zone="play",
                    attack=1, health=1, max_health=1, cost=1, cost_currency="mana",
                    attacks_remaining=0, exhausted=True)
            for i in range(3)
        ]
        _, req_almost_full = _main_action_frame_and_request(mana_available=5, self_board_extra=extra)
        pol_full = planner_v6.WarriorPlannerLLMPolicy(
            transport=lambda _p, _t: _responses_plan([0, 3], "满场截断"),
            evidence_provider=lambda _inp: _evidence(),
        )
        d_full = pol_full.decide(sp.PolicyInput.from_request(req_almost_full))
        self.assertEqual(len(d_full.steps), 1)
        self.assertIn("board_full", d_full.metadata["trim_reasons"])

    def test_chat_completions_fenced_fallback_malformed_envelopes_and_preflight_guards(self):
        from mono_gameplay.policies.cannon_warrior import llm_planner as planner_v6

        _, req = _main_action_frame_and_request(mana_available=5)
        inp = sp.PolicyInput.from_request(req)
        fallback_cid = req["payload"]["snapshot"]["legal_actions"][0]["candidate_id"]
        beam_dec = sp.PolicyDecision.act(fallback_cid, reason="beam", metadata={"generator_kind": "beam_search"})

        # Fenced plain content fallback on /v1/chat/completions
        fenced_env = {
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": '```json\n{"picks":[0,4]}\n```'},
            }],
        }
        pol_fenced = planner_v6.WarriorPlannerLLMPolicy(
            model="gemini-2.5-pro",
            transport=lambda _p, _t: fenced_env,
            evidence_provider=lambda _inp: _evidence(),
        )
        d_fenced = pol_fenced.decide(inp)
        self.assertEqual(d_fenced.metadata["generator_kind"], "llm")
        self.assertEqual([s.action["kind"] for s in d_fenced.steps], ["play_minion", "activate_location"])

        # Malformed chat envelopes fall back cleanly to beam
        bad_cases = (
            ({"choices": [{"finish_reason": "length", "message": {"tool_calls": []}}]}, "incomplete_max_output_tokens"),
            ({"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                {"function": {"name": "wrong_tool", "arguments": '{"picks":[0],"reason":"x"}'}},
            ]}}]}, "invalid_output"),
            ({"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                {"function": {"name": "hearthstone_compact_plan", "arguments": '{"picks":[],"reason":"empty"}'}},
            ]}}]}, "invalid_output"),
        )
        for env, expected_code in bad_cases:
            with self.subTest(failure=expected_code):
                pol_bad = planner_v6.WarriorPlannerLLMPolicy(
                    model="gemini-2.5-pro",
                    transport=lambda _p, _t, e=env: e,
                    evidence_provider=lambda _inp: _evidence(),
                )
                with patch.object(beam.WarriorBeamPolicy, "decide", return_value=beam_dec):
                    d_bad = pol_bad.decide(inp)
                self.assertEqual(d_bad.metadata["generator_kind"], "beam_fallback")
                self.assertEqual(d_bad.metadata["failure"], expected_code)

        # Preflight rejects unsupported effort and respects explicit timeout_ms override
        with self.assertRaises(p.DecisionError) as err:
            sp.resolve_policy("warrior_llm_v6", llm_model="gemini-2.5-pro", llm_reasoning_effort="none")
        self.assertEqual(err.exception.code, "INVALID_REQUEST")
        pol_custom, _ = sp.resolve_policy("warrior_llm_v6", llm_timeout_ms=18000)
        self.assertEqual(pol_custom.timeout_ms, 18000)

    def test_timeout_budget_rope_protection_and_beam_fallback(self):
        from mono_gameplay.policies.cannon_warrior import llm_planner as planner_v6

        _, req = _main_action_frame_and_request(remaining_time_ms=4000)
        seen_timeouts: list[float] = []
        pol = planner_v6.WarriorPlannerLLMPolicy(
            transport=lambda _p, t: (seen_timeouts.append(t) or _responses_plan([0], "rope ok")),
            evidence_provider=lambda _inp: _evidence(),
        )
        pol.decide(sp.PolicyInput.from_request(req))
        # min(12000, 20000-1600, 4000-1600) == 2400ms
        self.assertAlmostEqual(seen_timeouts[0], 2.4, places=2)

        # Severe rope: remaining_time_ms=1700 -> call_budget=100 < 250 -> immediate beam fallback
        _, req_rope = _main_action_frame_and_request(remaining_time_ms=1700)
        fallback_cid = req_rope["payload"]["snapshot"]["legal_actions"][0]["candidate_id"]
        beam_dec = sp.PolicyDecision.act(fallback_cid, reason="beam", metadata={"generator_kind": "beam_search"})
        called = False

        def fail_if_called(_p, _t):
            nonlocal called
            called = True
            return _responses_plan([0])

        pol_rope = planner_v6.WarriorPlannerLLMPolicy(
            transport=fail_if_called,
            evidence_provider=lambda _inp: _evidence(),
        )
        with patch.object(beam.WarriorBeamPolicy, "decide", return_value=beam_dec):
            d_rope = pol_rope.decide(sp.PolicyInput.from_request(req_rope))
        self.assertFalse(called)
        self.assertEqual(d_rope.metadata["generator_kind"], "beam_fallback")

        # Transport TimeoutError falls back cleanly to beam
        def raise_timeout(_p, _t):
            raise TimeoutError("timed out")

        pol_to = planner_v6.WarriorPlannerLLMPolicy(
            transport=raise_timeout,
            evidence_provider=lambda _inp: _evidence(),
        )
        with patch.object(beam.WarriorBeamPolicy, "decide", return_value=beam_dec):
            d_to = pol_to.decide(sp.PolicyInput.from_request(req))
        self.assertEqual(d_to.metadata["generator_kind"], "beam_fallback")
        self.assertEqual(d_to.metadata["failure"], "timeout")

    def test_offline_benchmark_all_38_cases_produce_valid_v2_responses(self):
        from mono_gameplay.policies.cannon_warrior import llm_planner as planner_v6

        cases = bench.load_benchmark_cases()
        self.assertEqual(len(cases), 38)
        for row in cases:
            req = row["request"]
            inp = sp.PolicyInput.from_request(req)
            phase = inp.state["observation"]["phase"]
            good_cid = row["acceptable_candidate_ids"][0]
            offered = [c["candidate_id"] for c in inp.legal_actions]
            good_idx = offered.index(good_cid)

            def transport(payload, _t, idx=good_idx, ph=phase, max_a=inp.max_actions):
                if ph == "main_action" and max_a >= 2:
                    return _responses_plan([idx], "benchmark replay")
                return _responses_pick(idx, "benchmark replay")

            pol = planner_v6.WarriorPlannerLLMPolicy(transport=transport)
            resp = sp.execute_policy_request(pol, req)
            wire.validate_response(resp, req)
            self.assertEqual(resp["actions"][0]["candidate_id"], good_cid)


class SequenceChangeOptimizationTests(unittest.TestCase):
    def _clone(self, frame: observations.Frame) -> observations.Frame:
        return deepcopy(frame)

    def _by_id(self, obs: dict) -> dict[int, dict]:
        return {row["entity_id"]: row for row in obs["entities"]}

    def test_deterministic_actions_continue_without_false_new_information(self):
        base, _ = _main_action_frame_and_request(mana_available=5)

        # 1) play_minion with aura buff on friendly pirate + self counters + rope tick
        after = self._clone(base)
        obs = after.observation
        ents = self._by_id(obs)
        obs["self"]["hand_entity_ids"].remove(10)
        obs["self"]["board_entity_ids"].append(10)
        ents[10].update(zone="play", visibility="public", position=3)
        ents[10]["attributes"].update(exhausted=True, attacks_remaining=0)
        # Aura buffs existing pirate 21 (+1/+1 and adds effect)
        ents[21]["attributes"]["attack"] = 3
        ents[21]["attributes"]["health"] = 3
        ents[21]["attributes"]["max_health"] = 3
        ents[21]["effects"].append({"card_id": "CAP_104e", "source_entity_id": 10, "text": "+1/+1", "counters": {}})
        obs["self"]["resources"]["mana_available"] = 3
        obs["self"]["resources"]["mana_used"] = 2
        obs["self"]["counters"]["cards_played_this_turn"] = 1
        obs["self"]["counters"]["minions_played_this_turn"] = 1
        obs["self"]["counters"]["rope_active"] = 1
        obs["self"]["counters"]["rope_remaining_ms"] = 12345
        action = {"kind": "play_minion", "source_entity_id": 10, "placement": {"mode": "rightmost"}}
        self.assertIsNone(action_execution.sequence_change(base, after, action))

        # 2) cast_spell (AOE like 灼热裂隙): kills 1-hp duck -> graveyard, damages taunt & pirate, buffs hero atk
        after_spell = self._clone(base)
        obs = after_spell.observation
        ents = self._by_id(obs)
        obs["self"]["hand_entity_ids"].remove(11)
        obs["self"]["graveyard_entity_ids"].append(11)
        ents[11].update(zone="graveyard", visibility="public", position=None)
        obs["self"]["board_entity_ids"].remove(20)
        obs["self"]["graveyard_entity_ids"].append(20)
        ents[20].update(zone="graveyard", position=None)
        ents[20]["attributes"]["health"] = 0
        ents[21]["attributes"]["health"] = 1
        ents[60]["attributes"]["health"] = 2
        ents[1]["attributes"]["attack"] = 4
        obs["self"]["resources"]["mana_available"] = 4
        obs["self"]["resources"]["mana_used"] = 1
        obs["self"]["counters"]["cards_played_this_turn"] = 1
        obs["self"]["counters"]["spells_played_this_turn"] = 1
        spell_act = {"kind": "cast_spell", "source_entity_id": 11, "target_entity_id": None}
        self.assertIsNone(action_execution.sequence_change(base, after_spell, spell_act))

        # 3) play_location: hand -> play, mana spent
        after_ploc = self._clone(base)
        obs = after_ploc.observation
        ents = self._by_id(obs)
        obs["self"]["hand_entity_ids"].remove(12)
        obs["self"]["board_entity_ids"].append(12)
        ents[12].update(zone="play", visibility="public", position=3)
        obs["self"]["resources"]["mana_available"] = 4
        obs["self"]["resources"]["mana_used"] = 1
        obs["self"]["counters"]["cards_played_this_turn"] = 1
        ploc_act = {"kind": "play_location", "source_entity_id": 12, "placement": {"mode": "rightmost"}}
        self.assertIsNone(action_execution.sequence_change(base, after_ploc, ploc_act))

        # 4) activate_location: target takes 1 dmg & gains +2 atk + effect; location cooldown & charges update
        after_aloc = self._clone(base)
        obs = after_aloc.observation
        ents = self._by_id(obs)
        ents[22]["attributes"]["charges"] = 1
        ents[22]["attributes"]["exhausted"] = True
        ents[22]["counters"]["location_cooldown"] = 1
        ents[21]["attributes"]["health"] = 1
        ents[21]["attributes"]["attack"] = 4
        ents[21]["effects"].append({"card_id": "LOC_e", "source_entity_id": 22, "text": "+2攻击力", "counters": {}})
        aloc_act = {"kind": "activate_location", "source_entity_id": 22, "target_entity_id": 21}
        self.assertIsNone(action_execution.sequence_change(base, after_aloc, aloc_act))

        # 5) hero_power: hero gains +2 armor, hero power exhausted, mana -2
        after_hp = self._clone(base)
        obs = after_hp.observation
        ents = self._by_id(obs)
        ents[1]["attributes"]["armor"] = 2
        ents[2]["attributes"]["exhausted"] = True
        obs["self"]["resources"]["mana_available"] = 3
        obs["self"]["resources"]["mana_used"] = 2
        obs["self"]["counters"]["hero_power_uses_this_turn"] = 1
        hp_act = {"kind": "hero_power", "source_entity_id": 2, "target_entity_id": None}
        self.assertIsNone(action_execution.sequence_change(base, after_hp, hp_act))

        # 6) attack: duck dies (play -> graveyard), taunt drops 3 -> 2
        after_atk = self._clone(base)
        obs = after_atk.observation
        ents = self._by_id(obs)
        obs["self"]["board_entity_ids"].remove(20)
        obs["self"]["graveyard_entity_ids"].append(20)
        ents[20].update(zone="graveyard", position=None)
        ents[20]["attributes"].update(health=0, exhausted=True, attacks_remaining=0)
        ents[20]["counters"]["attacks_this_turn"] = 1
        ents[60]["attributes"]["health"] = 2
        atk_act = {"kind": "attack", "source_entity_id": 20, "target_entity_id": 60}
        self.assertIsNone(action_execution.sequence_change(base, after_atk, atk_act))

        # 7) hero attack breaking weapon (weapon -> graveyard, weapon_entity_id -> None)
        after_hatk = self._clone(base)
        obs = after_hatk.observation
        ents = self._by_id(obs)
        obs["self"]["weapon_entity_id"] = None
        obs["self"]["graveyard_entity_ids"].append(3)
        ents[3].update(zone="graveyard", position=None)
        ents[3]["attributes"]["durability"] = 0
        ents[1]["attributes"].update(attack=0, health=28, exhausted=True, attacks_remaining=0)
        ents[1]["counters"]["attacks_this_turn"] = 1
        ents[60]["attributes"]["health"] = 1
        hatk_act = {"kind": "attack", "source_entity_id": 1, "target_entity_id": 60}
        self.assertIsNone(action_execution.sequence_change(base, after_hatk, hatk_act))

        # 8) play_weapon replacing existing weapon (old weapon -> graveyard, new weapon hand -> weapon)
        with_wpn = self._clone(base)
        with_wpn.observation["self"]["hand_entity_ids"].append(14)
        with_wpn.observation["entities"].append(
            _entity(14, card_id="WPN_CANNON", card_type="weapon", controller="self", zone="hand", position=4,
                    attack=2, durability=2, cost=3, cost_currency="mana")
        )
        after_wpn = self._clone(with_wpn)
        obs = after_wpn.observation
        ents = self._by_id(obs)
        obs["self"]["hand_entity_ids"].remove(14)
        obs["self"]["weapon_entity_id"] = 14
        obs["self"]["graveyard_entity_ids"].append(3)
        ents[3].update(zone="graveyard", position=None)
        ents[14].update(zone="weapon", visibility="public", position=None)
        obs["self"]["resources"]["mana_available"] = 2
        obs["self"]["resources"]["mana_used"] = 3
        obs["self"]["counters"]["cards_played_this_turn"] = 1
        wpn_act = {"kind": "play_weapon", "source_entity_id": 14}
        self.assertIsNone(action_execution.sequence_change(with_wpn, after_wpn, wpn_act))

        # 9) death-driven corpses_available +1 on opponent or self continues cleanly
        dk_base = self._clone(base)
        dk_base.observation["self"]["resources"]["counters"] = {"corpses_available": 5, "corpses_spent": 0}
        dk_base.observation["opponent"]["resources"]["counters"] = {"corpses_available": 2, "corpses_spent": 0}
        dk_after = self._clone(dk_base)
        obs = dk_after.observation
        ents = self._by_id(obs)
        obs["self"]["board_entity_ids"].remove(20)
        obs["self"]["graveyard_entity_ids"].append(20)
        ents[20].update(zone="graveyard", position=None)
        obs["opponent"]["board_entity_ids"].remove(60)
        obs["opponent"]["graveyard_entity_ids"].append(60)
        ents[60].update(zone="graveyard", position=None)
        obs["self"]["resources"]["counters"]["corpses_available"] = 6
        obs["opponent"]["resources"]["counters"]["corpses_available"] = 3
        self.assertIsNone(action_execution.sequence_change(dk_base, dk_after, atk_act))
        # Unexpected corpse spend or non-death corpse gain still interrupts
        dk_bad = self._clone(dk_base)
        dk_bad.observation["opponent"]["resources"]["counters"]["corpses_available"] = 3
        self.assertEqual(action_execution.sequence_change(dk_base, dk_bad, atk_act), "NEW_INFORMATION")
        dk_spent = self._clone(dk_after)
        dk_spent.observation["self"]["resources"]["counters"]["corpses_spent"] = 1
        self.assertEqual(action_execution.sequence_change(dk_base, dk_spent, atk_act), "NEW_INFORMATION")

    def test_genuine_new_information_still_interrupts(self):
        base, _ = _main_action_frame_and_request(mana_available=5)
        play_act = {"kind": "play_minion", "source_entity_id": 10, "placement": {"mode": "rightmost"}}
        atk_act = {"kind": "attack", "source_entity_id": 20, "target_entity_id": 60}

        # 1) Turn changed
        f_turn = self._clone(base)
        f_turn.observation["turn"] = 6
        self.assertEqual(action_execution.sequence_change(base, f_turn, play_act), "TURN_CHANGED")

        # 2) Phase changed to choice
        f_choice = self._clone(base)
        f_choice.observation["phase"] = "choice"
        self.assertEqual(action_execution.sequence_change(base, f_choice, play_act), "PHASE_INTERRUPTED")

        # 3) New card drawn / added to self hand (e.g. draw or overflow return-to-hand)
        f_draw = self._clone(base)
        f_draw.observation["self"]["hand_entity_ids"].append(99)
        f_draw.observation["self"]["deck_count"] = 19
        f_draw.observation["entities"].append(
            _entity(99, card_id="CAP_101", card_type="minion", controller="self", zone="hand", position=4,
                    attack=3, health=1, max_health=1, cost=1, cost_currency="mana")
        )
        self.assertEqual(action_execution.sequence_change(base, f_draw, atk_act), "NEW_INFORMATION")

        # 4) Unexpected new minion summoned on opponent board (Deathrattle / Reborn)
        f_dr = self._clone(base)
        f_dr.observation["opponent"]["board_entity_ids"].append(88)
        f_dr.observation["entities"].append(
            _entity(88, card_id="OPP_TAUNT", card_type="minion", controller="opponent", zone="play", position=1,
                    attack=2, health=2, max_health=2, cost=2, cost_currency="mana")
        )
        self.assertEqual(action_execution.sequence_change(base, f_dr, atk_act), "NEW_INFORMATION")

        # 5) Unexpected new token summoned on self board (e.g. Battlecry summoned Cannoneer)
        f_tok = self._clone(base)
        obs = f_tok.observation
        ents = self._by_id(obs)
        obs["self"]["hand_entity_ids"].remove(10)
        obs["self"]["board_entity_ids"].extend([10, 77])
        ents[10].update(zone="play", visibility="public", position=3)
        obs["entities"].append(
            _entity(77, card_id="CAP_101", card_type="minion", controller="self", zone="play", position=4,
                    attack=1, health=1, max_health=1, cost=1, cost_currency="mana")
        )
        obs["self"]["resources"]["mana_available"] = 3
        self.assertEqual(action_execution.sequence_change(base, f_tok, play_act), "NEW_INFORMATION")

        # 6) Opponent secret triggered
        f_sec = self._clone(base)
        f_sec.observation["opponent"]["secret_count"] = 1
        f_sec_after = self._clone(f_sec)
        f_sec_after.observation["opponent"]["secret_count"] = 0
        self.assertEqual(action_execution.sequence_change(f_sec, f_sec_after, atk_act), "NEW_INFORMATION")

        # 7) Entity transformed (card_id changed) or stolen (controller changed)
        f_poly = self._clone(base)
        self._by_id(f_poly.observation)[21]["card_id"] = "SHEEP_1"
        self.assertEqual(action_execution.sequence_change(base, f_poly, atk_act), "NEW_INFORMATION")

        f_steal = self._clone(base)
        self._by_id(f_steal.observation)[21]["controller"] = "opponent"
        self.assertEqual(action_execution.sequence_change(base, f_steal, atk_act), "NEW_INFORMATION")

        # 8) Opponent unexpectedly gains taunt/immune, or self minion becomes frozen/silenced
        f_opp_imm = self._clone(base)
        self._by_id(f_opp_imm.observation)[60]["keywords"].append("immune")
        self.assertEqual(action_execution.sequence_change(base, f_opp_imm, atk_act), "NEW_INFORMATION")

        f_self_frz = self._clone(base)
        self._by_id(f_self_frz.observation)[21]["keywords"].append("frozen")
        self.assertEqual(action_execution.sequence_change(base, f_self_frz, atk_act), "NEW_INFORMATION")

        # 9) Unexpected mana gain (e.g. Coin / mana refresh)
        f_coin = self._clone(base)
        f_coin.observation["self"]["hand_entity_ids"].remove(11)
        f_coin.observation["self"]["graveyard_entity_ids"].append(11)
        self._by_id(f_coin.observation)[11].update(zone="graveyard", position=None)
        f_coin.observation["self"]["resources"]["mana_available"] = 6
        f_coin.observation["self"]["resources"]["temporary_mana"] = 1
        spell_act = {"kind": "cast_spell", "source_entity_id": 11, "target_entity_id": None}
        self.assertEqual(action_execution.sequence_change(base, f_coin, spell_act), "NEW_INFORMATION")

    def test_decision_loop_multi_step_executes_deterministic_chain_and_stops_on_illegal_or_new_info(self):
        from mono_gameplay.policies.cannon_warrior import llm_planner as planner_v6

        class MultiStepScenarioDriver:
            scope = "synthetic_v6"

            def __init__(self, *, spawn_deathrattle_after_step2: bool = False):
                self.frame, _ = _main_action_frame_and_request(mana_available=5)
                self.dispatches: list[dict] = []
                self.captures = 0
                self.spawn_deathrattle_after_step2 = spawn_deathrattle_after_step2

            def capture(self):
                self.captures += 1
                obs = p.new_observation(self.frame.observation, f"v6-obs-{self.captures}", 1000 + self.captures)
                return replace(self.frame, observation=obs)

            def dispatch(self, action, frame):
                p.require(action in self.frame.candidates, "ACTION_NO_LONGER_LEGAL", "Not offered.")
                self.dispatches.append(deepcopy(action))
                obs = deepcopy(self.frame.observation)
                ents = {e["entity_id"]: e for e in obs["entities"]}
                cands = [c for c in self.frame.candidates if c != action]
                kind = action["kind"]
                if kind == "play_minion" and action["source_entity_id"] == 10:
                    obs["self"]["hand_entity_ids"].remove(10)
                    obs["self"]["board_entity_ids"].append(10)
                    ents[10].update(zone="play", visibility="public", position=3)
                    ents[10]["attributes"].update(exhausted=True, attacks_remaining=0)
                    # Aura buffs pirate 21
                    ents[21]["attributes"]["attack"] = 3
                    ents[21]["effects"].append({"card_id": "CAP_104e", "source_entity_id": 10, "text": "+1攻", "counters": {}})
                    obs["self"]["resources"]["mana_available"] -= 2
                    obs["self"]["resources"]["mana_used"] += 2
                    obs["self"]["counters"]["cards_played_this_turn"] += 1
                    obs["self"]["counters"]["minions_played_this_turn"] += 1
                elif kind == "activate_location" and action["source_entity_id"] == 22:
                    ents[22]["attributes"].update(charges=1, exhausted=True)
                    ents[22]["counters"]["location_cooldown"] = 1
                    ents[21]["attributes"]["health"] -= 1
                    ents[21]["attributes"]["attack"] += 2
                elif kind == "attack" and action["source_entity_id"] == 21:
                    ents[21]["attributes"].update(exhausted=True, attacks_remaining=0)
                    ents[21]["counters"]["attacks_this_turn"] = 1
                    # Pirate has 5 atk now -> kills 3-hp taunt 60!
                    obs["opponent"]["board_entity_ids"].remove(60)
                    obs["opponent"]["graveyard_entity_ids"].append(60)
                    ents[60].update(zone="graveyard", position=None)
                    ents[60]["attributes"]["health"] = 0
                    # Remove attacks targeting dead taunt 60
                    cands = [c for c in cands if c.get("target_entity_id") != 60]
                    if self.spawn_deathrattle_after_step2:
                        obs["opponent"]["board_entity_ids"].append(88)
                        obs["entities"].append(
                            _entity(88, card_id="OPP_TAUNT", card_type="minion", controller="opponent",
                                    zone="play", position=0, attack=2, health=2, max_health=2,
                                    cost=2, cost_currency="mana")
                        )
                        obs["entities"].sort(key=lambda r: r["entity_id"])
                for idx, eid in enumerate(obs["self"]["hand_entity_ids"]):
                    ents[eid]["position"] = idx
                self.frame = replace(
                    self.frame,
                    observation=p.new_observation(obs, f"v6-after-{len(self.dispatches)}", 2000 + len(self.dispatches)),
                    candidates=cands,
                )
                return action_execution.ActionResult("effect_confirmed", "OK", {"synthetic": True})

        # Case A: [play_minion(0), activate_location(4), attack pirate->taunt(6), attack duck->taunt(5)]
        # Steps 0, 1, 2 execute in 1 LLM call; step 3 (duck->dead taunt) is cleanly interrupted by bind_intent!
        llm_calls = 0

        def plan_transport(_payload, _timeout):
            nonlocal llm_calls
            llm_calls += 1
            return _responses_plan([0, 4, 6, 5], "工程师+地标+海盗击杀嘲讽+小鸭补刀")

        policy = planner_v6.WarriorPlannerLLMPolicy(
            transport=plan_transport,
            evidence_provider=lambda _inp: _evidence(),
        )
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            driver = MultiStepScenarioDriver()
            journal, adapter = fixture(path / "controller", driver=driver)
            with running_service(path / "service", policy) as (_, url):
                session = loop.DecisionSession(clients.PolicyClient(url, journal), adapter)
                session.open()
                result = adapter.observe()
                outcome = session.decide_once(result)

            self.assertEqual(llm_calls, 1)
            self.assertEqual(len(driver.dispatches), 3)
            self.assertEqual(
                [a["kind"] for a in driver.dispatches],
                ["play_minion", "activate_location", "attack"],
            )
            self.assertEqual(outcome["status"], "interrupted")
            self.assertEqual(outcome["code"], "ACTION_NO_LONGER_LEGAL")

        # Case B: Deathrattle spawns new opponent minion after step 2 -> interrupts with NEW_INFORMATION!
        policy_dr = planner_v6.WarriorPlannerLLMPolicy(
            transport=lambda _p, _t: _responses_plan([0, 4, 6, 8], "工程师+地标+海盗+叠甲"),
            evidence_provider=lambda _inp: _evidence(),
        )
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            driver_dr = MultiStepScenarioDriver(spawn_deathrattle_after_step2=True)
            journal, adapter = fixture(path / "controller", driver=driver_dr)
            with running_service(path / "service", policy_dr) as (_, url):
                session = loop.DecisionSession(clients.PolicyClient(url, journal), adapter)
                session.open()
                result = adapter.observe()
                outcome_dr = session.decide_once(result)

            self.assertEqual(len(driver_dr.dispatches), 3)
            self.assertEqual(outcome_dr["status"], "interrupted")
            self.assertEqual(outcome_dr["code"], "NEW_INFORMATION")


if __name__ == "__main__":
    unittest.main()
