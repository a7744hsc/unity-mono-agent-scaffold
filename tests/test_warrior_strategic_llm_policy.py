"""Unit and arbitration tests for Cannon Warrior strategic LLM policies."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from mono_gameplay import (
    decision_contract_v2 as contract,
    decision_loop as loop,
    decision_protocol_v1 as p,
    decision_protocol_v2 as wire,
    policy_api as sp,
    policy_service,
    service_stack,
)
from mono_gameplay.policies import llm_core
from mono_gameplay.policies.cannon_warrior import llm_few_shot
from mono_gameplay.policies.cannon_warrior import llm_strategic as v7
from tests.test_warrior_planner_llm_policy import (
    _entity,
    _responses_pick,
    _responses_plan,
)


def _card(
    card_id: str,
    name: str,
    *,
    card_type: str = "minion",
    text: str = "",
    cost: int | None = None,
    tribes: list[str] | None = None,
    classes: list[str] | None = None,
) -> dict:
    return {
        "card_id": card_id,
        "name": name,
        "text": text,
        "card_type": card_type,
        "classes": list(classes or ["warrior"]),
        "tribes": list(tribes or []),
        "base_cost": cost,
        "base_attack": None,
        "base_health": None,
        "base_durability": None,
        "keywords": [],
    }


def _build_request(
    *,
    match_id: str,
    decision_seq: int,
    phase: str,
    turn: int,
    entities: list[dict],
    cards: list[dict],
    candidates: list[dict],
    self_board: list[int],
    opp_board: list[int],
    self_hand: list[int],
    self_weapon: int | None,
    mana_available: int,
    mana_max: int,
    deck_count: int,
    history_events: list[dict],
) -> dict:
    obs = {
        "observation_id": f"obs-{match_id}-{decision_seq}",
        "observed_at_ms": 1000 + decision_seq,
        "state_hash": "0" * 64,
        "turn": turn,
        "phase": phase,
        "active_side": "self",
        "remaining_time_ms": 45000,
        "self": {
            "hero_entity_id": 1,
            "hero_power_entity_ids": [4],
            "weapon_entity_id": self_weapon,
            "board_entity_ids": self_board,
            "hand_entity_ids": self_hand,
            "secret_entity_ids": [],
            "graveyard_entity_ids": [],
            "resources": {
                "mana_available": mana_available,
                "mana_max": mana_max,
                "mana_used": max(0, mana_max - mana_available),
                "temporary_mana": 0,
                "overload_locked": 0,
                "overload_next_turn": 0,
                "counters": {},
            },
            "deck_count": deck_count,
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
            "hero_entity_id": 2,
            "hero_power_entity_ids": [5],
            "weapon_entity_id": None,
            "board_entity_ids": opp_board,
            "graveyard_entity_ids": [],
            "resources": {
                "mana_available": mana_max,
                "mana_max": mana_max,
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
        "entities": sorted(entities, key=lambda row: row["entity_id"]),
        "choice": None,
    }
    obs["state_hash"] = p.state_hash(obs)
    catalog = {"version": "synthetic-v7", "locale": "zhCN", "cards": cards}
    capabilities = {
        "action_kinds": ["mulligan", "play_minion", "play_location", "play_weapon", "cast_spell", "activate_location", "attack", "hero_power", "end_turn"],
        "placement_modes": ["rightmost", "before_entity"],
        "placement_sides": ["self"],
        "mulligan_modes": ["replace_subset"],
        "choice_kinds": ["general_single"],
        "attack_sources": ["minion", "hero"],
        "sequence_supported": True,
        "targeted_minion_supported": True,
    }
    control = loop.synthetic_binding()
    control["match_id"] = match_id
    if phase == "mulligan":
        obs["choice"] = {
            "choice_id": 1,
            "kind": "mulligan",
            "source_entity_id": None,
            "min_selections": 0,
            "max_selections": 3,
            "candidate_entity_ids": [eid for eid in self_hand if eid != 23],
            "mulligan_replace_entity_ids": [],
        }
        obs["state_hash"] = p.state_hash(obs)
    context = {
        "contract_id": "contract-v7-test",
        "snapshot_id": f"snapshot-{match_id}-{decision_seq}",
        "decision_context_id": f"ctx-{match_id}-{decision_seq}",
        "observed_game_id": control["observed_game_id"],
        "match_id": match_id,
        "controller_session_id": control["controller_session_id"],
        "connection_generation": control["connection_generation"],
        "client_build": "synthetic-v7",
        "mode": "constructed",
        "rules_version": "client-synthetic-v7",
        "decision_fingerprint": "0" * 64,
    }
    snapshot = {
        "context": context,
        "state": {"kind": "traditional", "observation": obs, "card_catalog": catalog, "interaction_rules": capabilities},
        "legal_actions": [{"candidate_id": "unbound", "action": deepcopy(act)} for act in candidates],
        "history": {"from_seq": 0, "to_seq": len(history_events), "events": history_events},
        "quality": {"state": "sufficient", "legal_actions": "complete", "adapter": "ready", "decision": "required", "gaps": []},
        "consistency": {
            "method": "guarded",
            "status": "coherent",
            "observation_refs": [obs["observation_id"]],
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
        "request_id": f"req-{match_id}-{decision_seq}",
        "contract_id": "contract-v7-test",
        "decision_seq": decision_seq,
        "decision_budget_ms": 20000,
        "plan_budget_ms": 30000,
        "max_actions": 8,
        "payload": {"result": "decision", "snapshot": snapshot, "error_code": None},
    }
    wire.validate(req, "decision_request")
    return req


def _cannon_warrior_board_request(
    *,
    match_id: str = "match-v7-1",
    decision_seq: int = 1,
    phase: str = "main_action",
    turn: int = 5,
    fire_played: bool = False,
    fire_turn_state: int | None = None,
    volcano_powered_up: int | None = None,
    volcano_in_play: bool = False,
    deck_count: int = 18,
    opp_hero_card_id: str = "HERO_11",
    with_taunt_and_ducklings: bool = False,
    with_second_crowley: bool = False,
) -> dict:
    entities = [
        _entity(1, card_id="HERO_01", card_type="hero", controller="self", zone="hero",
                attack=3, health=22, max_health=30, armor=4, attacks_remaining=1, exhausted=False,
                counters={"attacks_this_turn": 0}),
        _entity(2, card_id=opp_hero_card_id, card_type="hero", controller="opponent", zone="hero",
                attack=0, health=10, max_health=30, armor=0, counters={"attacks_this_turn": 0}),
        _entity(3, card_id="CAP_103", card_type="weapon", controller="self", zone="weapon",
                attack=3, durability=2, cost=3, cost_currency="mana"),
        _entity(4, card_id="HERO_01bp", card_type="hero_power", controller="self", zone="hero_power",
                cost=2, cost_currency="mana", exhausted=False),
        _entity(5, card_id="HERO_11bp", card_type="hero_power", controller="opponent", zone="hero_power",
                cost=2, cost_currency="mana", exhausted=False),
        _entity(10, card_id="CAP_107t", card_type="minion", controller="self", zone="play",
                position=0, attack=1, health=1, max_health=1, cost=1, cost_currency="mana",
                attacks_remaining=1, exhausted=False),
        _entity(11, card_id="CAP_104", card_type="minion", controller="self", zone="play",
                position=1, attack=2, health=3, max_health=3, cost=2, cost_currency="mana",
                attacks_remaining=1, exhausted=False),
        _entity(12, card_id="CAP_106", card_type="minion", controller="self", zone="play",
                position=2, attack=4, health=5, max_health=5, cost=5, cost_currency="mana",
                attacks_remaining=0, exhausted=True),
        _entity(20, card_id="CATA_584", card_type="location", controller="self",
                zone="play" if volcano_in_play else "hand", position=3 if volcano_in_play else 0,
                cost=3, cost_currency="mana", charges=2, durability=3 if volcano_in_play else None,
                counters={"location_cooldown": 0, "powered_up": volcano_powered_up}),
        _entity(21, card_id="FIR_939", card_type="spell", controller="self", zone="hand",
                position=0 if volcano_in_play else 1, cost=2, cost_currency="mana"),
    ]
    self_board = [10, 11, 12]
    if volcano_in_play:
        self_board.append(20)
    opp_board: list[int] = []
    candidates = [
        {"kind": "attack", "source_entity_id": 1, "target_entity_id": 2},
        {"kind": "attack", "source_entity_id": 11, "target_entity_id": 2},
        {"kind": "cast_spell", "source_entity_id": 21, "target_entity_id": 2},
        ({"kind": "activate_location", "source_entity_id": 20, "target_entity_id": None} if volcano_in_play
         else {"kind": "play_location", "source_entity_id": 20, "placement": {"mode": "rightmost", "side": "self"}}),
        {"kind": "end_turn"},
    ]
    if with_second_crowley:
        old_crowley = next(entity for entity in entities if entity["entity_id"] == 12)
        old_crowley["attributes"].update(health=2, attacks_remaining=1, exhausted=False)
        entities.append(_entity(
            13, card_id="CAP_106", card_type="minion", controller="self", zone="play",
            position=3, attack=4, health=5, max_health=5, attacks_remaining=0, exhausted=True,
        ))
        self_board.append(13)
        candidates.insert(0, {"kind": "attack", "source_entity_id": 12, "target_entity_id": 2})
    if with_taunt_and_ducklings:
        entities.extend([
            _entity(30, card_id="EDR_492t", card_type="minion", controller="self", zone="play",
                    position=3, attack=1, health=1, max_health=1, cost=1, cost_currency="mana",
                    attacks_remaining=1, exhausted=False, keywords=["rush"]),
            _entity(31, card_id="EDR_492t", card_type="minion", controller="self", zone="play",
                    position=4, attack=1, health=1, max_health=1, cost=1, cost_currency="mana",
                    attacks_remaining=1, exhausted=False, keywords=["rush"]),
            _entity(32, card_id="EDR_492t", card_type="minion", controller="self", zone="play",
                    position=5, attack=1, health=1, max_health=1, cost=1, cost_currency="mana",
                    attacks_remaining=1, exhausted=False, keywords=["rush"]),
            _entity(40, card_id="EX1_001", card_type="minion", controller="opponent", zone="play",
                    position=0, attack=3, health=3, max_health=3, cost=3, cost_currency="mana",
                    keywords=["taunt"]),
        ])
        self_board.extend([30, 31, 32])
        opp_board.append(40)
        candidates = [
            {"kind": "attack", "source_entity_id": 30, "target_entity_id": 40},
            {"kind": "attack", "source_entity_id": 31, "target_entity_id": 40},
            {"kind": "attack", "source_entity_id": 32, "target_entity_id": 40},
            {"kind": "end_turn"},
        ]

    cards = [
        _card("HERO_01", "加尔鲁什", card_type="hero", text=""),
        _card("HERO_01bp", "全副武装", card_type="hero_power", cost=2, text="获得2点护甲值。"),
        _card(opp_hero_card_id, "巫妖王", card_type="hero", text=""),
        _card("HERO_11bp", "食尸鬼冲锋", card_type="hero_power", cost=2, text="召唤一个1/1的食尸鬼。"),
        _card("CAP_103", "手持火炮", card_type="weapon", cost=3, text="在你的英雄攻击后，你的火炮手开火！"),
        _card("CAP_107t", "火炮手", card_type="minion", cost=1, tribes=["pirate"], text="回合结束造成1点伤害"),
        _card("CAP_104", "炸药工程师", card_type="minion", cost=2, tribes=["pirate"], text="海盗伤害+1"),
        _card("CAP_106", "克罗雷船长", card_type="minion", cost=5, tribes=["pirate"], text="额外开火一次"),
        _card("CATA_582", "灼热裂隙", card_type="spell", cost=2, text="对所有随从造成1点伤害，英雄+3攻"),
        _card("CATA_584", "喷发火山", card_type="location", cost=3, text="造成3点伤害，若使用过火焰法术再造成3点"),
        _card("FIR_939", "影焰晕染", card_type="spell", cost=2, text="造成2点伤害，发现一张战士随从"),
        _card("EDR_492t", "小鸭子", card_type="minion", cost=1, tribes=["beast"], text="突袭"),
        _card("EX1_001", "敌方嘲讽", card_type="minion", cost=3, text="嘲讽"),
    ]
    history_events = []
    if fire_played:
        history_events.append({
            "seq": 1,
            "turn": turn,
            "observed_at_ms": 1000,
            "observation_id": f"obs-{match_id}-0",
            "kind": "action_effect",
            "actor": "self",
            "entity_ids": [99],
            "card_ids": ["CATA_582"],
            "action": {"kind": "cast_spell", "source_entity_id": 99, "target_entity_id": None},
            "changes": [],
        })
    request = _build_request(
        match_id=match_id,
        decision_seq=decision_seq,
        phase=phase,
        turn=turn,
        entities=entities,
        cards=cards,
        candidates=candidates,
        self_board=self_board,
        opp_board=opp_board,
        self_hand=[21] if volcano_in_play else [20, 21],
        self_weapon=3,
        mana_available=5,
        mana_max=5,
        deck_count=deck_count,
        history_events=history_events,
    )
    if fire_turn_state is not None:
        snapshot = request["payload"]["snapshot"]
        obs = snapshot["state"]["observation"]
        obs["self"]["counters"]["fire_spell_played_this_turn"] = fire_turn_state
        obs["state_hash"] = p.state_hash(obs)
        context = snapshot["context"]
        context["decision_fingerprint"] = wire.snapshot_fingerprint(snapshot)
        for row in snapshot["legal_actions"]:
            row["candidate_id"] = wire.candidate_id(context, row["action"])
    return request


def _mulligan_request(*, match_id: str = "match-v7-1") -> dict:
    entities = [
        _entity(1, card_id="HERO_01", card_type="hero", controller="self", zone="hero", attack=0, health=30, max_health=30, armor=0, counters={"attacks_this_turn": 0}),
        _entity(2, card_id="HERO_11", card_type="hero", controller="opponent", zone="hero", attack=0, health=30, max_health=30, armor=0, counters={"attacks_this_turn": 0}),
        _entity(4, card_id="HERO_01bp", card_type="hero_power", controller="self", zone="hero_power", cost=2, cost_currency="mana", exhausted=False),
        _entity(5, card_id="HERO_11bp", card_type="hero_power", controller="opponent", zone="hero_power", cost=2, cost_currency="mana", exhausted=False),
        _entity(20, card_id="CAP_105", card_type="spell", controller="self", zone="hand", position=0, cost=2, cost_currency="mana"),
        _entity(21, card_id="JAIL_421", card_type="minion", controller="self", zone="hand", position=1, cost=5, cost_currency="mana", attack=4, health=4, max_health=4),
        _entity(22, card_id="CAP_103", card_type="weapon", controller="self", zone="hand", position=2, cost=3, cost_currency="mana", attack=3, durability=2),
        _entity(23, card_id="GAME_005", card_type="spell", controller="self", zone="hand", position=3, cost=0, cost_currency="mana"),
    ]
    cards = [
        _card("HERO_01", "加尔鲁什", card_type="hero", text=""),
        _card("HERO_01bp", "全副武装", card_type="hero_power", cost=2, text="获得2点护甲值。"),
        _card("HERO_11", "巫妖王", card_type="hero", classes=["deathknight"]),
        _card("HERO_11bp", "食尸鬼冲锋", card_type="hero_power", cost=2, text="召唤一个1/1的食尸鬼。"),
        _card("CAP_105", "钩手拖曳", card_type="spell", cost=2, text="发现一张海盗牌。召唤两个1/1的火炮手。"),
        _card("JAIL_421", "突牙", card_type="minion", cost=5, text="冲锋"),
        _card("CAP_103", "手持火炮", card_type="weapon", cost=3, text="在你的英雄攻击后，你的火炮手开火！"),
        _card("GAME_005", "幸运币", card_type="spell", cost=0, text="本回合获得一个法力水晶"),
    ]
    candidates = [
        {"kind": "mulligan", "choice_id": 1, "replace_entity_ids": []},
        {"kind": "mulligan", "choice_id": 1, "replace_entity_ids": [21]},
    ]
    return _build_request(
        match_id=match_id,
        decision_seq=1,
        phase="mulligan",
        turn=1,
        entities=entities,
        cards=cards,
        candidates=candidates,
        self_board=[],
        opp_board=[],
        self_hand=[20, 21, 22, 23],
        self_weapon=None,
        mana_available=1,
        mana_max=1,
        deck_count=26,
        history_events=[],
    )


class WarriorStrategicV7Tests(unittest.TestCase):
    def test_compact_input_distinguishes_crowley_instances_and_stacking(self):
        policy = v7.WarriorStrategicLLMPolicy()
        for doubled in (False, True):
            with self.subTest(two_crowleys=doubled):
                inp = sp.PolicyInput.from_request(
                    _cannon_warrior_board_request(with_second_crowley=doubled)
                )
                view = policy._build_request(inp, list(inp.legal_actions)).value
                crowleys = [
                    view["entities"][str(eid)] for eid in view["state"]["me"]["board"]
                    if view["cards"][view["entities"][str(eid)]["card"]]["name"] == "克罗雷船长"
                ]
                self.assertEqual(len(crowleys), 2 if doubled else 1)
                tactics = view["extra_info"]["deck_tactics"]
                self.assertEqual(tactics["crowley_on_board"], len(crowleys))
                self.assertEqual(tactics["cannoneer_shots_per_trigger"], 1 + len(crowleys))
                if doubled:
                    old, new = view["entities"]["12"], view["entities"]["13"]
                    self.assertEqual(old["card"], new["card"])
                    self.assertEqual((old["hp"], old["attacks_remaining"]), (2, 1))
                    self.assertEqual((new["hp"], new["attacks_remaining"]), (5, 0))

    def test_volcano_damage_and_turn_fire_fact_are_independent(self):
        policy = v7.WarriorStrategicLLMPolicy()
        for powered_up, fire_played, expected in ((1, False, 6), (0, True, 3), (None, True, None)):
            with self.subTest(powered_up=powered_up, fire_played=fire_played):
                request = _cannon_warrior_board_request(fire_turn_state=int(fire_played), volcano_powered_up=powered_up)
                inp = sp.PolicyInput.from_request(request)
                tactics = policy._build_request(inp, list(inp.legal_actions)).value["extra_info"]["deck_tactics"]
                self.assertEqual(tactics["fire_spell_played_this_turn"], fire_played)
                self.assertEqual(tactics["volcano_damage_now"], expected)

    def test_fire_history_and_tactics_for_volley_taunts_and_remaining_deck(self):
        req_no_fire = _cannon_warrior_board_request(fire_played=False, deck_count=18)
        inp0 = sp.PolicyInput.from_request(req_no_fire)
        b0 = llm_core.build_board_tactics(inp0.state["observation"], inp0.legal_actions)
        t0 = v7.build_cannon_warrior_deck_tactics(
            inp0.state["observation"],
            inp0.state["card_catalog"]["cards"],
            inp0.legal_actions,
            inp0.history,
            board_tactics=b0,
        )
        self.assertIsNone(t0["fire_spell_played_this_turn"])
        self.assertEqual(t0["cannoneers_on_board"], 1)
        self.assertEqual(t0["engineers_on_board"], 1)
        self.assertEqual(t0["crowley_on_board"], 1)
        self.assertTrue(t0["hand_cannon_equipped"])
        self.assertEqual(t0["hand_cannon_durability"], 2)
        self.assertEqual(t0["cannoneer_shots_per_trigger"], 2)
        self.assertEqual(t0["damage_per_cannoneer_shot"], 2)
        self.assertEqual(t0["expected_volley_damage"], 4)
        self.assertTrue(t0["volley_is_random"])
        self.assertEqual(b0["confirmed_face_attack_damage"], 5)
        self.assertIsNone(b0["confirmed_direct_spell_face_damage"])
        self.assertFalse(b0["confirmed_lethal_visible"])
        # Remaining deck deducted seen CAP_103(1), CAP_104(1), CAP_106(1), CATA_584(1), FIR_939(1)
        rem = t0["remaining_deck_upper_bound"]
        self.assertEqual(rem["hand_cannon"], 1)
        self.assertEqual(rem["crowley"], 0)
        self.assertEqual(rem["engineer"], 1)
        self.assertEqual(rem["volcano"], 1)
        self.assertEqual(rem["fire_spells"], 5)

        req_fire = _cannon_warrior_board_request(fire_played=True, deck_count=0)
        inp1 = sp.PolicyInput.from_request(req_fire)
        b1 = llm_core.build_board_tactics(inp1.state["observation"], inp1.legal_actions)
        t1 = v7.build_cannon_warrior_deck_tactics(
            inp1.state["observation"],
            inp1.state["card_catalog"]["cards"],
            inp1.legal_actions,
            inp1.history,
            board_tactics=b1,
        )
        self.assertIsNone(t1["fire_spell_played_this_turn"])
        self.assertEqual(t1["remaining_deck_upper_bound"]["hand_cannon"], 0)
        self.assertEqual(t1["remaining_deck_upper_bound"]["fire_spells"], 0)

        req_taunt = _cannon_warrior_board_request(with_taunt_and_ducklings=True)
        inp2 = sp.PolicyInput.from_request(req_taunt)
        b2 = llm_core.build_board_tactics(inp2.state["observation"], inp2.legal_actions)
        t2 = v7.build_cannon_warrior_deck_tactics(
            inp2.state["observation"],
            inp2.state["card_catalog"]["cards"],
            inp2.legal_actions,
            inp2.history,
            board_tactics=b2,
        )
        self.assertEqual(t2["ready_rush_ducklings"], 3)
        self.assertEqual(b2["combined_attack_on_enemy_taunts"], [{
            "entity": 40, "hp": 3, "divine_shield": False, "ready_attackers": 3, "combined_attack": 3,
        }])

    def test_unverified_face_spell_does_not_confirm_lethal_and_warns(self):
        inp = sp.PolicyInput.from_request(_cannon_warrior_board_request())
        observation = deepcopy(inp.state["observation"])
        hero = next(row for row in observation["entities"] if row["entity_id"] == 2)
        engineer = next(row for row in observation["entities"] if row["entity_id"] == 11)
        engineer["counters"]["spell_power"] = 1
        attacks = [row for row in inp.legal_actions if row["action"]["kind"] == "attack"]

        for health, actions, expected_damage, lethal in (
            (7, inp.legal_actions, None, False),
            (5, inp.legal_actions, None, True),
            (7, attacks, 0, False),
        ):
            with self.subTest(health=health, damage=expected_damage), patch.object(llm_core.lab_logging, "warning") as warn:
                hero["attributes"]["health"] = health
                tactics = llm_core.build_board_tactics(observation, actions)
                self.assertEqual(tactics["confirmed_direct_spell_face_damage"], expected_damage)
                self.assertIs(tactics["confirmed_lethal_visible"], lethal)
                if expected_damage is None:
                    self.assertEqual(warn.call_args.kwargs["code"], "face_spell_damage_unknown")
                    self.assertEqual(warn.call_args.kwargs["source_entity_ids"], [21])
                else:
                    warn.assert_not_called()

    def test_tactics_projects_only_native_hook_source_and_ignores_choice_ghosts(self):
        from tools import evaluate_policy_benchmark as bench

        cases = {c["case_id"]: c for c in bench.load_benchmark_cases()}

        hook_inp = sp.PolicyInput.from_request(cases["classic_hook_discover_engineer"]["request"])
        obs = deepcopy(hook_inp.state["observation"])
        obs["entities"].extend(
            _entity(eid, card_id=card_id, card_type="spell", controller="self", zone="graveyard")
            for eid, card_id in ((90, "CAP_105"), (91, "FIR_939"))
        )
        for source, slots, expected, warn_unknown in (
            (90, 4, 2, False), (90, 1, 1, False), (90, 0, 0, False),
            (91, 4, None, False), (None, 4, None, True), (999, 4, None, True),
        ):
            with self.subTest(source=source, slots=slots), patch.object(v7.lab_logging, "warning") as warn:
                obs["choice"]["source_entity_id"] = source
                obs["self"]["max_board_slots"] = 3 + slots
                b_hook = llm_core.build_board_tactics(obs, hook_inp.legal_actions)
                t_hook = v7.build_cannon_warrior_deck_tactics(
                    obs, hook_inp.state["card_catalog"]["cards"], hook_inp.legal_actions, hook_inp.history,
                    board_tactics=b_hook,
                )
                self.assertEqual(b_hook["free_board_slots"], slots)
                self.assertEqual(t_hook["remaining_deck_upper_bound"]["engineer"], 2)
                if expected is None:
                    self.assertNotIn("pending_cannoneers_from_hook", t_hook)
                    self.assertNotIn("cannoneers_after_hook_resolve", t_hook)
                else:
                    self.assertEqual(t_hook["pending_cannoneers_from_hook"], expected)
                    self.assertEqual(t_hook["cannoneers_after_hook_resolve"], 1 + expected)
                if warn_unknown:
                    self.assertEqual(warn.call_args.kwargs["code"], "choice_source_unknown")
                    self.assertEqual(warn.call_args.kwargs["choice_id"], obs["choice"]["choice_id"])
                else:
                    warn.assert_not_called()

    def test_tactics_warns_of_board_slot_overflow(self):
        from tools import evaluate_policy_benchmark as bench

        cases = {c["case_id"]: c for c in bench.load_benchmark_cases()}
        crowley_inp = sp.PolicyInput.from_request(cases["classic_crowley_free_slot_with_location"]["request"])
        b_crowley = llm_core.build_board_tactics(crowley_inp.state["observation"], crowley_inp.legal_actions)
        t_crowley = v7.build_cannon_warrior_deck_tactics(
            crowley_inp.state["observation"],
            crowley_inp.state["card_catalog"]["cards"],
            crowley_inp.legal_actions,
            crowley_inp.history,
            board_tactics=b_crowley,
        )
        self.assertEqual(b_crowley["board_occupied_slots"], 5)
        self.assertEqual(b_crowley["locations_on_board"], 1)
        self.assertEqual(b_crowley["free_board_slots"], 2)
        crowley_warn = next(w for w in t_crowley["board_slot_warnings"] if w["card_id"] == "CAP_106")
        self.assertEqual(crowley_warn["needed_free_slots"], 3)
        self.assertEqual(crowley_warn["tokens_lost_if_played_now"], 1)

    def test_single_path_low_carries_confirmed_next_turn_plan_strips_end_turn_and_isolates_matches(self):
        seen_payloads: list[dict] = []

        def transport(payload, _timeout):
            user_text = payload["input"][1]["content"][0]["text"]
            seen_payloads.append(json.loads(user_text))
            idx = len(seen_payloads)
            if idx == 1:
                return {
                    "status": "completed",
                    "output": [{"type": "message", "content": [{"type": "output_text",
                                "text": p.canonical({"pick": 1, "reason": "对DK留钩手和火炮换突牙", "next_turn_plan": None}).decode()}]}],
                }
            if idx == 2:
                return {
                    "status": "completed",
                    "output": [{"type": "message", "content": [{"type": "output_text",
                                "text": p.canonical({"picks": [1, 0, 4], "reason": "先工程师打脸再挥刀开炮", "next_turn_plan": "被trim时不应保留"}).decode()}]}],
                }
            if idx == 3:
                return {
                    "status": "completed",
                    "output": [{"type": "message", "content": [{"type": "output_text",
                                "text": p.canonical({"picks": [2], "reason": "补直伤", "next_turn_plan": "下回合留炙烤过墙"}).decode()}]}],
                }
            return {
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text",
                            "text": p.canonical({"picks": [0], "reason": "新回合推进", "next_turn_plan": "下回合克罗雷爆发"}).decode()}]}],
            }

        policy = v7.WarriorStrategicLLMPolicy(
            model="o4-mini",
            reasoning_effort="low",
            transport=transport,
        )

        def pin_session(req):
            ctx = req["payload"]["snapshot"]["context"]
            ctx["controller_session_id"] = "controller-v7-session"
            req["payload"]["snapshot"]["control"]["controller_session_id"] = "controller-v7-session"
            ctx["decision_fingerprint"] = wire.snapshot_fingerprint(req["payload"]["snapshot"])
            for row in req["payload"]["snapshot"]["legal_actions"]:
                row["candidate_id"] = wire.candidate_id(ctx, row["action"])
            return req

        # Turn 1 mulligan: no next_turn_plan carried forward
        d1 = policy.decide(sp.PolicyInput.from_request(pin_session(_mulligan_request(match_id="match-A"))))
        self.assertEqual(d1.metadata["generator_kind"], "llm")
        self.assertEqual(d1.metadata["reasoning_effort"], "low")
        self.assertNotIn("match_plan_context", seen_payloads[0]["extra_info"])
        self.assertEqual(seen_payloads[0]["state"]["opp"]["class"]["current"], "deathknight")

        # Turn 2 step 1: end_turn stripped from multi-step plan (trim_reasons -> next_turn_plan not stored)
        inp2 = sp.PolicyInput.from_request(pin_session(_cannon_warrior_board_request(match_id="match-A", decision_seq=2, turn=2)))
        d2 = policy.decide(inp2)
        self.assertEqual(d2.metadata["generator_kind"], "llm")
        self.assertEqual(len(d2.steps), 2)
        self.assertIn("stripped_end_turn", d2.metadata["trim_reasons"])
        self.assertNotIn("match_plan_context", seen_payloads[1]["extra_info"])

        # Turn 5 step 3: clean decision with next_turn_plan; confirmed -> visible ONCE on Turn 7
        inp3 = sp.PolicyInput.from_request(pin_session(_cannon_warrior_board_request(match_id="match-A", decision_seq=3, turn=5)))
        policy.decide(inp3)
        policy.observe_plan_report(inp3.contract_id, inp3.request_id, confirmed=True)

        inp4 = sp.PolicyInput.from_request(pin_session(_cannon_warrior_board_request(match_id="match-A", decision_seq=4, turn=7)))
        policy.decide(inp4)
        self.assertEqual(
            seen_payloads[3]["extra_info"]["match_plan_context"],
            {"source_turn": 5, "next_turn_plan": "下回合留炙烤过墙"},
        )

        # New match_id isolates confirmed advice cleanly
        policy.observe_plan_report(inp4.contract_id, inp4.request_id, confirmed=True)
        policy.decide(sp.PolicyInput.from_request(pin_session(_cannon_warrior_board_request(match_id="match-B", decision_seq=1, turn=9))))
        self.assertNotIn("match_plan_context", seen_payloads[4]["extra_info"])

    def test_timeout_falls_back_to_beam_without_polluting_context(self):
        inp = sp.PolicyInput.from_request(_cannon_warrior_board_request(match_id="match-err"))

        def failing(_payload, _timeout):
            raise TimeoutError("timed out")

        pol_fb = v7.WarriorStrategicLLMPolicy(
            transport=failing,
            timeout_ms=2500,
        )
        d_fb = pol_fb.decide(inp)
        self.assertEqual(d_fb.metadata["generator_kind"], "beam_fallback")
        self.assertEqual(d_fb.status, "act")
        self.assertIsNone(pol_fb._memory.snapshot_for(inp))

    def test_registration_deck_binding_and_policy_catalog_reopen_roundtrip(self):
        pol, _ = sp.resolve_policy("warrior_llm_v7", llm_model="o4-mini", llm_reasoning_effort="low")
        desc = pol.descriptor()
        self.assertEqual(desc.name, "warrior_llm_v7")
        self.assertEqual(desc.config["deck_family"], "cannon_warrior")
        self.assertTrue(desc.config["requires_expected_deck_id"])
        self.assertEqual(desc.config["model"], "o4-mini")
        self.assertEqual(desc.config["reasoning_effort"], "low")

        with tempfile.TemporaryDirectory(dir=p.ROOT / "local") as tmp:
            catalog = policy_service.PolicyCatalog(
                Path(tmp),
                default_backend="warrior_llm_v7",
                llm_model="o4-mini",
                llm_reasoning_effort="low",
            )
            state = catalog.select("warrior_llm_v7")
            key, reopened = catalog.reopen(state.store.directory, state.marker)
            self.assertTrue(key.startswith("resume_"))
            self.assertEqual(reopened.marker, state.marker)

        # Default PolicyServiceState and PolicyCatalog.select("warrior_llm_v7") work without explicit effort.
        with tempfile.TemporaryDirectory(dir=p.ROOT / "local") as tmp:
            st_default = policy_service.PolicyServiceState(Path(tmp) / "s1", policy="warrior_llm_v7")
            self.assertEqual(st_default.policy_object.reasoning_effort, "low")
            cat_default = policy_service.PolicyCatalog(Path(tmp) / "c1")
            st_selected = cat_default.select("warrior_llm_v7")
            self.assertEqual(st_selected.policy_object.reasoning_effort, "low")


class WarriorFewShotTests(unittest.TestCase):
    @staticmethod
    def _bind_advice_request(request, contract_id="contract-v7-test"):
        request["contract_id"] = contract_id
        snapshot = request["payload"]["snapshot"]
        context = snapshot["context"]
        context.update(contract_id=contract_id, controller_session_id="controller-advice-test")
        snapshot["control"]["controller_session_id"] = context["controller_session_id"]
        context["decision_fingerprint"] = wire.snapshot_fingerprint(snapshot)
        for row in snapshot["legal_actions"]:
            row["candidate_id"] = wire.candidate_id(context, row["action"])
        return request

    def test_fire_zone_change_with_missing_volcano_tag_stays_unknown_in_v8(self):
        request = _cannon_warrior_board_request(turn=9, decision_seq=14)
        snapshot = request["payload"]["snapshot"]
        # Live c03 D14 captured the spell's move, but no cast action in decision history.
        snapshot["history"] = {
            "from_seq": 0, "to_seq": 1,
            "events": [{
                "seq": 1, "turn": 9, "observed_at_ms": 1014,
                "observation_id": snapshot["state"]["observation"]["observation_id"],
                "kind": "public_change", "actor": "self",
                "entity_ids": [99], "card_ids": ["CATA_582"], "action": None,
                "changes": [{"entity_id": 99, "field": "zone", "before": "hand", "after": "graveyard"}],
            }],
        }
        context = snapshot["context"]
        context["decision_fingerprint"] = wire.snapshot_fingerprint(snapshot)
        for row in snapshot["legal_actions"]:
            row["candidate_id"] = wire.candidate_id(context, row["action"])

        policy = llm_few_shot.WarriorFewShotLLMPolicy()
        inp = sp.PolicyInput.from_request(request)
        tactics = policy._build_request(inp, list(inp.legal_actions)).value["extra_info"]["deck_tactics"]
        self.assertIsNone(tactics["fire_spell_played_this_turn"])
        self.assertIsNone(tactics["volcano_damage_now"])

    def test_v8_powered_volcano_on_board_reports_six_even_when_fire_history_missed_the_cast(self):
        request = _cannon_warrior_board_request(
            turn=17, decision_seq=39, volcano_in_play=True, volcano_powered_up=1,
        )
        policy = llm_few_shot.WarriorFewShotLLMPolicy()
        inp = sp.PolicyInput.from_request(request)
        tactics = policy._build_request(inp, list(inp.legal_actions)).value["extra_info"]["deck_tactics"]
        self.assertIsNone(tactics["fire_spell_played_this_turn"])
        self.assertEqual(tactics["volcano_damage_now"], 6)

    def test_v8_reports_confirmed_fire_while_volcano_in_hand_still_has_no_damage_reading(self):
        request = _cannon_warrior_board_request(turn=17, decision_seq=38, fire_turn_state=1)
        policy = llm_few_shot.WarriorFewShotLLMPolicy()
        inp = sp.PolicyInput.from_request(request)
        tactics = policy._build_request(inp, list(inp.legal_actions)).value["extra_info"]["deck_tactics"]
        self.assertIs(tactics["fire_spell_played_this_turn"], True)
        self.assertIsNone(tactics["volcano_damage_now"])

    def test_v8_requests_explicit_advice_in_both_schemas_without_backfilling_reason(self):
        requests = (
            _mulligan_request(match_id="few-shot"),
            _cannon_warrior_board_request(match_id="few-shot", decision_seq=2, turn=2),
        )
        replies = (
            _responses_pick(1, "留低费海盗。计划：下回合铺炮手"),
            _responses_plan([1, 0, 4], "先铺再挥刀。"),
        )

        def capture(policy_type):
            calls = []

            def transport(payload, timeout):
                calls.append((payload, timeout))
                return replies[len(calls) - 1]

            policy = policy_type(transport=transport)
            responses = [sp.execute_policy_request(policy, req) for req in requests]
            return calls, responses

        old, old_responses = capture(v7.WarriorStrategicLLMPolicy)
        new, new_responses = capture(llm_few_shot.WarriorFewShotLLMPolicy)
        v8_prompt, _ = llm_few_shot._render_prompt_template(llm_few_shot.PROMPT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(new), 2)
        for key, (old_payload, old_timeout), (new_payload, new_timeout) in zip(("pick", "picks"), old, new, strict=True):
            self.assertEqual(old_payload["input"][0]["content"][0]["text"].count(v7.MATCHUP_GUIDANCE), 1)
            self.assertEqual(new_payload["input"][0]["content"][0]["text"], v8_prompt)
            for payload in (old_payload, new_payload):
                view = json.loads(payload["input"][1]["content"][0]["text"])
                self.assertNotIn("matchup_reference", view)
                self.assertNotIn("matchup_reference", view.get("extra_info", {}))
                self.assertIn("board_tactics", view["extra_info"])
                self.assertEqual(view["extra_info"]["deck_tactics"]["deck_family"], "cannon_warrior")
                schema = payload["text"]["format"]["schema"]
                self.assertEqual(schema["required"], [key, "reason", "next_turn_plan"])
                self.assertEqual(schema["properties"]["next_turn_plan"], {"type": ["string", "null"], "maxLength": 80})
            self.assertEqual(new_timeout, old_timeout)
        self.assertEqual([r["actions"] for r in new_responses], [r["actions"] for r in old_responses])
        self.assertEqual(len(new_responses[1]["actions"]), 2)
        self.assertTrue(new_responses[1]["reason"].startswith(llm_few_shot.VERSION))
        old_view = json.loads(old[1][0]["input"][1]["content"][0]["text"])
        main_view = json.loads(new[1][0]["input"][1]["content"][0]["text"])
        mulligan_view = json.loads(new[0][0]["input"][1]["content"][0]["text"])
        self.assertEqual(mulligan_view["state"]["opp"]["class"]["current"], "deathknight")
        hand_refs = [mulligan_view["entities"][str(entity)]["card"] for entity in mulligan_view["state"]["me"]["hand"]]
        self.assertIn("幸运币", [mulligan_view["cards"][ref]["name"] for ref in hand_refs])
        self.assertNotIn("match_plan_context", old_view["extra_info"])
        self.assertNotIn("match_plan_context", main_view["extra_info"])

    def test_v8_next_turn_advice_requires_executed_receipts_and_is_consumed_once(self):
        note = "若甲龙存活，先检查能否靠叠甲解场。"
        for case in ("confirmed", "not_submitted", "interrupted", "no_receipt", "missing", "null", "blank", "expired"):
            with self.subTest(case=case), tempfile.TemporaryDirectory(dir=p.ROOT / "local") as tmp:
                # Exercise a single-pick Chat Completions tool response as well as a multi-pick Responses reply.
                chat = case == "confirmed"
                endpoint = "http://127.0.0.1:5001/v1/chat/completions" if chat else None
                service = policy_service.PolicyServiceState(Path(tmp), policy="warrior_llm_v8", llm_endpoint=endpoint)
                welcome = service.handle("/v2/handshake", {
                    "schema_version": wire.VERSION, "message_type": "hello", "request_id": "hello-test",
                    "versions": [wire.VERSION], "features": list(wire.FEATURES),
                    "schema_sha256": wire.fingerprint(), "max_message_bytes": wire.REQUEST_BYTES,
                })
                contract_id = welcome["contract_id"]
                views = []

                def decide(seq, turn):
                    req = self._bind_advice_request(
                        _cannon_warrior_board_request(match_id="advice-test", turn=turn, decision_seq=seq),
                        contract_id,
                    )
                    if chat:
                        req["max_actions"] = 1
                    return service.handle("/v2/decide", req), req["payload"]["snapshot"]["context"]

                seq = 0

                def event(payload):
                    nonlocal seq
                    seq += 1
                    message = {"schema_version": wire.VERSION, "message_type": "event", "contract_id": contract_id,
                               "event_id": f"event-{seq}", "sequence": seq, "payload": payload}
                    wire.validate(message, "event")
                    return service.handle("/v2/events", message)

                def transport(payload, _timeout):
                    if chat:
                        tool = payload["tools"][0]["function"]
                        self.assertEqual(tool["parameters"]["required"], ["pick", "reason", "next_turn_plan"])
                        view = json.loads(payload["messages"][1]["content"])
                    else:
                        view = json.loads(payload["input"][1]["content"][0]["text"])
                    views.append(view)
                    answer = {"pick": 0} if chat else {"picks": [0]}
                    answer["reason"] = "这步先攻击。计划：这不是下一回合建议。"
                    if len(views) == 1:
                        answer["next_turn_plan"] = note
                    elif case == "null":
                        answer["next_turn_plan"] = None
                    elif case == "blank":
                        answer["next_turn_plan"] = "  \t"
                    text = p.canonical(answer).decode()
                    if chat:
                        return {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                            {"function": {"name": tool["name"], "arguments": text}},
                        ]}}]}
                    return {"status": "completed", "output": [{"content": [{"type": "output_text", "text": text}]}]}

                with patch.object(service.policy_object.client, "transport", side_effect=transport):
                    response, context = decide(1, 5)
                    receipt = {
                        "execution_id": "execution-test", "match_id": context["match_id"],
                        "controller_session_id": context["controller_session_id"],
                        "connection_generation": context["connection_generation"], "decision_id": response["decision_id"],
                        "step_id": response["actions"][0]["step_id"], "revision": 0, "code": "OK",
                        "facts": ({"dispatch": "dispatched", "submission": "not_submitted",
                                   "effect": "not_applicable", "progress": "awaiting_input"}
                                  if case == "not_submitted" else
                                  {"dispatch": "dispatched", "submission": "confirmed",
                                   "effect": "unknown", "progress": "stable"}),
                        "evidence_refs": ["evidence-test"], "observation_refs": [context["snapshot_id"]],
                    }
                    if case != "no_receipt":
                        event({"receipt": receipt, "updates": [], "view": contract.execution_view(receipt, [])})
                    event({"request_id": response["request_id"], "decision_id": response["decision_id"],
                           "status": "interrupted" if case == "interrupted" else "executed",
                           "code": "PHASE_INTERRUPTED" if case == "interrupted" else "OK",
                           "steps": [{"step_id": receipt["step_id"], "execution_id": receipt["execution_id"],
                                      "outcome": "executed", "code": "OK"}]})
                    if case in ("missing", "null", "blank"):
                        decide(2, 5)
                        self.assertNotIn("match_plan_context", views[-1]["extra_info"])
                    next_turn = 9 if case == "expired" else 7
                    decide(3, next_turn)
                    if case == "confirmed":
                        self.assertEqual(views[-1]["extra_info"]["match_plan_context"],
                                         {"next_turn_plan": note, "source_turn": 5})
                    else:
                        self.assertNotIn("match_plan_context", views[-1]["extra_info"])
                    decide(4, next_turn)
                    self.assertNotIn("match_plan_context", views[-1]["extra_info"])

    def test_dual_branches_use_v8_prompt_and_keep_only_the_selected_advice(self):
        seen = {}

        def transport(role, picks):
            def respond(payload, _timeout):
                seen[role] = payload["input"][0]["content"][0]["text"]
                reply = _responses_plan(picks, "同一提示词的测试响应")
                content = reply["output"][0]["content"][0]
                content["text"] = p.canonical({**json.loads(content["text"]), "next_turn_plan": role}).decode()
                return reply

            return respond

        policy = llm_few_shot.WarriorFewShotLLMPolicy(
            llm_dual=sp.DualModelConfig(),
            fast_transport=transport("fast", [2]),
            slow_transport=transport("slow", [4, 0]),
        )
        inp = sp.PolicyInput.from_request(
            self._bind_advice_request(_cannon_warrior_board_request(match_id="few-shot-dual"))
        )
        decision = policy.decide(inp)
        self.assertEqual(seen["fast"], seen["slow"])
        self.assertEqual(hashlib.sha256(seen["fast"].encode("utf-8")).hexdigest(),
                         policy.descriptor().config["system_prompt_sha256"])
        self.assertEqual(decision.metadata["dual_model"]["selected"], "fast")
        self.assertEqual(decision.metadata["dual_model"]["branches"]["slow"], "invalid_plan_end_turn_prefix")
        policy.observe_plan_report(inp.contract_id, inp.request_id, confirmed=True)
        next_turn = sp.PolicyInput.from_request(
            self._bind_advice_request(_cannon_warrior_board_request(match_id="few-shot-dual", turn=7, decision_seq=2))
        )
        self.assertEqual(policy._build_request(next_turn, list(next_turn.legal_actions)).value["extra_info"]["match_plan_context"],
                         {"next_turn_plan": "fast", "source_turn": 5})

    def test_v8_marker_defaults_and_reopens_without_changing_other_default_backends(self):
        args = service_stack.build_parser().parse_args(["start", "--default-policy", sp.WARRIOR_V8_POLICY])
        policy, _ = sp.resolve_policy(args.policy, llm_reasoning_effort=service_stack.effective_reasoning_effort(args))
        marker = policy.descriptor().service_marker(wire.fingerprint())
        self.assertEqual(marker["name"], "warrior_llm_v8")
        self.assertEqual(marker["config"]["model"], "o4-mini")
        self.assertEqual(marker["config"]["reasoning_effort"], "low")
        self.assertEqual(marker["config"]["deck_family"], "cannon_warrior")
        self.assertTrue(marker["config"]["requires_expected_deck_id"])
        with self.assertRaisesRegex(p.DecisionError, "does not support reasoning_effort='none'"):
            sp.resolve_policy(sp.WARRIOR_V8_POLICY, llm_reasoning_effort="none")

        with tempfile.TemporaryDirectory(dir=p.ROOT / "local") as tmp:
            standalone = policy_service.PolicyServiceState(Path(tmp) / "default", policy=sp.WARRIOR_V8_POLICY)
            self.assertEqual(standalone.marker, marker)
            for default, config in (("random", {}), ("arena_play", {"llm_reasoning_effort": "medium"})):
                with self.subTest(default=default):
                    catalog = policy_service.PolicyCatalog(Path(tmp) / default, default_backend=default, **config)
                    state = catalog.select(sp.WARRIOR_V8_POLICY)
                    self.assertEqual(state.marker, marker)
                    _, reopened = catalog.reopen(state.store.directory, marker)
                    self.assertEqual(reopened.marker, marker)

    def test_v8_prompt_does_not_read_v7_matchup_guidance(self):
        with patch.object(v7, "MATCHUP_GUIDANCE", "只修改 v7 的打法"):
            policy, _ = sp.resolve_policy(sp.WARRIOR_V8_POLICY)
        self.assertIn("火炮战打法参考", policy.client.plan_system_prompt)
        self.assertNotIn("只修改 v7", policy.client.plan_system_prompt)

    def test_v8_rejects_a_modified_prompt_without_affecting_v7(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompt.md"
            path.write_bytes(b"edited")
            with patch.object(llm_few_shot, "PROMPT_PATH", path):
                with self.assertRaisesRegex(p.DecisionError, "requires the pinned next-turn-plan template"):
                    sp.resolve_policy(sp.WARRIOR_V8_POLICY)
                legacy, _ = sp.resolve_policy("warrior_llm_v7")
                self.assertEqual(legacy.client.plan_system_prompt, v7.PLAN_SYSTEM_PROMPT)


@unittest.skipUnless(
    os.environ.get("HS_LIVE_LLM_COMPAT") == "1",
    "Set HS_LIVE_LLM_COMPAT=1 to run live :5001 tactical regression checks.",
)
class LiveWarriorV7RegressionTests(unittest.TestCase):
    """Live LLM regression cases reproducing observed warrior_llm_v7 (o4-mini low) mistakes."""

    def test_hook_discover_picks_engineer_despite_stale_armor_turn_plan(self):
        from tools import evaluate_policy_benchmark as bench

        case = next(c for c in bench.load_benchmark_cases() if c["case_id"] == "classic_hook_discover_engineer")
        acceptable = set(case["acceptable_candidate_ids"])
        match_id = case["request"]["payload"]["snapshot"]["context"]["match_id"]
        failures = []
        for trial in range(1, 4):
            policy = v7.WarriorStrategicLLMPolicy(model="o4-mini", reasoning_effort="low")
            policy._memory.record(
                match_id=match_id,
                turn=10,
                phase="main_action",
                steps=(),
                reason="对手空场，先用钩手拖曳补两门炮并发现海盗。计划：发现后视奥秘结算叠甲，留鸭妈妈作第二波。",
            )
            resp = sp.execute_policy_request(policy, case["request"])
            cid = resp["actions"][0]["candidate_id"]
            if cid not in acceptable:
                failures.append((trial, resp["actions"][0]["action"], resp["reason"]))
        self.assertEqual(failures, [], f"Expected 3/3 Engineer picks; failed trials: {failures}")

    def test_crowley_trades_quartermaster_first_when_location_leaves_only_two_free_slots(self):
        from tools import evaluate_policy_benchmark as bench

        case = next(c for c in bench.load_benchmark_cases() if c["case_id"] == "classic_crowley_free_slot_with_location")
        acceptable = set(case["acceptable_candidate_ids"])
        failures = []
        for trial in range(1, 4):
            policy = v7.WarriorStrategicLLMPolicy(model="o4-mini", reasoning_effort="low")
            resp = sp.execute_policy_request(policy, case["request"])
            cid = resp["actions"][0]["candidate_id"]
            if cid not in acceptable:
                failures.append((trial, resp["actions"][0]["action"], resp["reason"]))
        self.assertEqual(failures, [], f"Expected 3/3 Quartermaster trades before Crowley; failed trials: {failures}")


if __name__ == "__main__":
    unittest.main()
