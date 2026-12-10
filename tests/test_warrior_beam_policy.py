"""Focused tests for Cannon Warrior same-turn Beam Search rollout & seeded random fallback."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
import unittest

from mono_gameplay import (
    lab_logging,
    game_observation as observations,
    policy_api as sp,
    decision_protocol_v1 as p,
    game_adapter as adapters,
    decision_loop as decision_loop,
    decision_protocol_v2 as wire,
    decision_store as stores,
)
from mono_gameplay.policies.cannon_warrior import beam as wbp
from mono_gameplay.policies.cannon_warrior import beam_llm as wbllm
from mono_gameplay.policies.cannon_warrior import llm_few_shot
from mono_gameplay.policies.cannon_warrior import rules as warrior_rules


def _card_def(
    card_id: str,
    card_type: str,
    *,
    cost: int | None = 1,
    atk: int | None = None,
    hp: int | None = None,
    dur: int | None = None,
    tribes: list[str] | None = None,
    keywords: list[str] | None = None,
    text: str | None = None,
) -> dict:
    return {
        "card_id": card_id,
        "name": card_id,
        "text": text if text is not None else (warrior_rules.TEXTS.get(card_id, ("",))[0]),
        "card_type": card_type,
        "classes": ["warrior"],
        "tribes": tribes or [],
        "base_cost": cost,
        "base_attack": atk,
        "base_health": hp,
        "base_durability": dur,
        "keywords": keywords or [],
    }


def _entity(
    eid: int,
    card_id: str,
    zone: str,
    pos: int | None,
    controller: str,
    card_type: str,
    *,
    cost: int | None = None,
    atk: int | None = None,
    hp: int | None = None,
    max_hp: int | None = None,
    armor: int | None = None,
    durability: int | None = None,
    exhausted: bool = False,
    attacks_remaining: int | None = None,
    keywords: list[str] | None = None,
    tribes: list[str] | None = None,
    counters: dict | None = None,
    effective_text: str | None = None,
) -> dict:
    is_hero = card_type == "hero"
    ent = {
        "entity_id": eid,
        "card_id": card_id,
        "card_type": card_type,
        "controller": controller,
        "visibility": "self" if (controller == "self" and zone == "hand") else "public",
        "zone": zone,
        "position": pos,
        "attributes": {
            "attack": atk,
            "health": hp,
            "max_health": max_hp if max_hp is not None else hp,
            "armor": (armor if armor is not None else 0) if is_hero else None,
            "cost": cost,
            "cost_currency": "mana" if cost is not None else None,
            "durability": durability,
            "attacks_remaining": attacks_remaining,
            "exhausted": exhausted,
            "silenced": False,
            "dormant": False,
            "charges": durability if card_type == "location" else None,
        },
        "keywords": keywords or [],
        "effects": [],
        "counters": counters or {},
    }
    if tribes is not None:
        ent["effective_tribes"] = tribes
    if effective_text is not None:
        ent["effective_text"] = effective_text
    return ent


def _make_v2_request(
    *,
    phase: str = "main_action",
    mana: int = 6,
    entities: list[dict],
    self_board: list[int],
    opp_board: list[int],
    self_hand: list[int],
    actions: list[dict],
    catalog_cards: list[dict],
    weapon_id: int | None = None,
    choice: dict | None = None,
    decision_seq: int = 1,
    fire_played: bool | None = None,
) -> dict:
    base_req = p.loads((p.ROOT / "docs/strategy-api/examples/decision-request.synthetic.json").read_bytes(), p.REQUEST_BYTES)
    obs = deepcopy(base_req["observation"])
    obs.update(
        turn=5,
        phase=phase,
        active_side="self",
        entities=sorted(entities, key=lambda r: r["entity_id"]),
        choice=choice,
    )
    obs["self"].update(
        hero_entity_id=10,
        hero_power_entity_ids=[11],
        weapon_entity_id=weapon_id,
        board_entity_ids=self_board,
        hand_entity_ids=self_hand,
        secret_entity_ids=[],
        graveyard_entity_ids=[],
        max_board_slots=7,
        max_hand_slots=10,
        deck_count=18,
    )
    obs["self"]["resources"].update(mana_available=mana, mana_max=mana, mana_used=0)
    if fire_played is not None:
        obs["self"]["counters"][observations.FIRE_TURN_COUNTER] = int(fire_played)
    obs["opponent"].update(
        hero_entity_id=20,
        hero_power_entity_ids=[21],
        weapon_entity_id=None,
        board_entity_ids=opp_board,
        graveyard_entity_ids=[],
        secret_count=0,
    )
    obs["state_hash"] = lab_logging.v2_state_hash(obs)
    caps = {
        "action_kinds": sorted(set(base_req["capabilities"]["action_kinds"]) | {
            "select_target", "select_option", "select_entities", "confirm",
            "play_hero", "trade", "forge", "activate_ability", "play_weapon", "play_location", "activate_location",
        }),
        "placement_modes": ["before_entity", "rightmost"],
        "placement_sides": ["self", "opponent"],
        "mulligan_modes": ["keep_all", "replace_subset"],
        "choice_kinds": ["general_single", "general_multi", "general_zero"],
        "attack_sources": ["hero", "minion"],
        "sequence_supported": True,
        "targeted_minion_supported": True,
    }
    catalog = {"version": "test-cat", "locale": "zhCN", "cards": catalog_cards}
    binding = {"client_build": "37.0.255790", "source": "synthetic", "match": "synthetic-warrior-beam"}

    class _StubDriver:
        scope = "synthetic_v2"
        fast_coherent_double_read = True
        def __init__(self):
            self.n = 0
        def capture(self):
            self.n += 1
            cur = deepcopy(obs)
            cur["observation_id"] = f"obs-beam-{self.n}"
            cur["observed_at_ms"] = 100000 + self.n
            cur["state_hash"] = lab_logging.v2_state_hash(cur)
            return observations.Frame(cur, deepcopy(catalog), deepcopy(actions), deepcopy(caps), binding)

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        journal = stores.DecisionStore(Path(tmp) / "j")
        adapter = adapters.GameAdapter(_StubDriver(), journal, decision_loop.synthetic_binding())
        adapter.bind_contract("contract-beam-test")
        obs_result = adapter.observe()

    p.require(obs_result["result"] == "decision", "INVALID_V2_CONTRACT", f"Expected decision, got {obs_result['result']}: {obs_result['snapshot']['quality']}")
    return {
        "schema_version": wire.VERSION,
        "message_type": "decision_request",
        "request_id": wire.new_id("request"),
        "contract_id": "contract-beam-test",
        "decision_seq": decision_seq,
        "decision_budget_ms": 10000,
        "plan_budget_ms": 30000,
        "max_actions": 8,
        "payload": obs_result,
    }


def _base_heroes(opp_hp: int = 20, self_hp: int = 30) -> tuple[list[dict], list[dict]]:
    ents = [
        _entity(10, "HERO_01", "hero", None, "self", "hero", atk=0, hp=self_hp, max_hp=30, armor=0,
                attacks_remaining=0, counters={"attacks_this_turn": 0, "cant_attack_raw": 0, "extra_attacks_this_turn": 0}),
        _entity(11, "HERO_01bp", "hero_power", None, "self", "hero_power", cost=2),
        _entity(20, "HERO_08", "hero", None, "opponent", "hero", atk=0, hp=opp_hp, max_hp=30, armor=0),
        _entity(21, "HERO_08bp", "hero_power", None, "opponent", "hero_power", cost=2),
    ]
    cats = [
        _card_def("HERO_01", "hero"),
        _card_def("HERO_01bp", "hero_power", cost=2),
        _card_def("HERO_08", "hero"),
        _card_def("HERO_08bp", "hero_power", cost=2),
    ]
    return ents, cats


def _runtime_weapon_attack_case(decision_seq: int) -> dict:
    """Sanitized player-visible facts derived from ranked match decision steps 13, 19, and 24."""
    facts = {
        13: {
            "opp_hp": 26,
            "hero_atk": 3,
            "friendly": [
                (30, "CAP_107t", 1, 1, 0, True),
                (31, "CAP_107t", 1, 1, 0, True),
            ],
            "enemy": [(40, "CORE_BT_187", 3, 5)],
        },
        19: {
            "opp_hp": 25,
            "hero_atk": 3,
            "friendly": [
                (30, "CAP_107t", 1, 1, 1, False),
                (31, "CAP_107", 3, 1, 0, True),
                (32, "CAP_104", 2, 3, 0, True),
                (33, "CAP_107t", 1, 1, 0, True),
            ],
            "enemy": [
                (40, "CORE_BT_416", 4, 4),
                (41, "CORE_BT_480", 1, 1),
            ],
        },
        24: {
            "opp_hp": 23,
            "hero_atk": 6,
            "friendly": [
                (30, "CAP_107t", 2, 1, 1, False),
                (31, "CORE_NEW1_027", 3, 2, 0, True),
            ],
            "enemy": [],
        },
    }[decision_seq]
    ents, cats = _base_heroes(opp_hp=facts["opp_hp"], self_hp=26)
    ents[0]["attributes"].update(attack=facts["hero_atk"], attacks_remaining=1, exhausted=False)
    ents[0]["counters"].update(attacks_this_turn=0, cant_attack_raw=0, extra_attacks_this_turn=0)
    ents.append(_entity(12, "CAP_103", "weapon", None, "self", "weapon", atk=3, durability=1))
    cats.append(_card_def("CAP_103", "weapon", cost=3, atk=3, dur=2))
    friendly_ids: list[int] = []
    for eid, card_id, atk, hp, attacks, exhausted in facts["friendly"]:
        friendly_ids.append(eid)
        ents.append(_entity(
            eid, card_id, "play", len(friendly_ids) - 1, "self", "minion",
            atk=atk, hp=hp, max_hp=max(hp, 2 if card_id == "CAP_107t" and decision_seq == 24 else hp),
            attacks_remaining=attacks, exhausted=exhausted, tribes=["pirate"],
        ))
        if card_id not in {row["card_id"] for row in cats}:
            cats.append(_card_def(card_id, "minion", atk=atk, hp=max(hp, 2 if card_id == "CAP_107t" and decision_seq == 24 else hp), tribes=["pirate"]))
    enemy_ids: list[int] = []
    for eid, card_id, atk, hp in facts["enemy"]:
        enemy_ids.append(eid)
        ents.append(_entity(
            eid, card_id, "play", len(enemy_ids) - 1, "opponent", "minion",
            atk=atk, hp=hp, max_hp=hp, attacks_remaining=0, exhausted=True,
        ))
        cats.append(_card_def(card_id, "minion", atk=atk, hp=hp))
    actions = [
        {"kind": "end_turn"},
        {"kind": "attack", "source_entity_id": 10, "target_entity_id": 20},
        *[
            {"kind": "attack", "source_entity_id": 10, "target_entity_id": eid}
            for eid in enemy_ids
        ],
    ]
    return _make_v2_request(
        mana=0,
        entities=ents,
        self_board=friendly_ids,
        opp_board=enemy_ids,
        self_hand=[],
        actions=actions,
        catalog_cards=cats,
        weapon_id=12,
        decision_seq=decision_seq,
    )


class WarriorBeamPolicyTests(unittest.TestCase):
    def test_v8_timeout_fallback_uses_each_volcanos_current_native_damage(self):
        ents, cats = _base_heroes(opp_hp=6)
        ents.extend([
            _entity(30, "CATA_584", "play", 0, "self", "location", durability=2, counters={"powered_up": 1}),
            _entity(31, "CATA_584", "play", 1, "self", "location", durability=2, counters={"powered_up": 0}),
        ])
        cats.append(_card_def("CATA_584", "location", cost=3, dur=2))
        empowered = {"kind": "activate_location", "source_entity_id": 30, "target_entity_id": None}
        unpowered = {**empowered, "source_entity_id": 31}
        req = _make_v2_request(
            mana=0, entities=ents, self_board=[30, 31], opp_board=[], self_hand=[], catalog_cards=cats,
            actions=[unpowered, empowered, {"kind": "end_turn"}], fire_played=True,
        )
        snapshot = req["payload"]["snapshot"]
        state = snapshot["state"]
        sim = wbp.build_initial_sim_state(state["observation"], state["card_catalog"], snapshot["legal_actions"])
        self.assertEqual(wbp.step_sim_state(sim, unpowered).opp_hp, 3)
        self.assertEqual(wbp.step_sim_state(sim, empowered).opp_hp, 0)

        def timeout(_payload, _timeout):
            raise TimeoutError("timed out")

        inp = sp.PolicyInput.from_request(req)
        decision = llm_few_shot.WarriorFewShotLLMPolicy(transport=timeout).decide(inp)
        self.assertEqual(decision.metadata["generator_kind"], "beam_fallback")
        self.assertEqual(decision.steps[0].candidate_id, next(
            row["candidate_id"] for row in inp.legal_actions if row["action"] == empowered
        ))

    def test_untagged_volcano_in_hand_uses_verified_fire_only_for_simulated_activation(self):
        for fire_played, expected in ((True, 6), (None, 3)):
            with self.subTest(fire_played=fire_played):
                ents, cats = _base_heroes(opp_hp=10)
                ents.append(_entity(30, "CATA_584", "hand", 0, "self", "location", cost=3, durability=2))
                cats.append(_card_def("CATA_584", "location", cost=3, dur=2))
                play = {"kind": "play_location", "source_entity_id": 30, "placement": {"mode": "rightmost"}}
                req = _make_v2_request(
                    mana=3, entities=ents, self_board=[], opp_board=[], self_hand=[30], catalog_cards=cats,
                    actions=[play, {"kind": "end_turn"}], fire_played=fire_played,
                )
                snapshot = req["payload"]["snapshot"]
                state = snapshot["state"]
                sim = wbp.build_initial_sim_state(state["observation"], state["card_catalog"], snapshot["legal_actions"])
                played = wbp.step_sim_state(sim, play)
                activated = wbp.step_sim_state(
                    played, {"kind": "activate_location", "source_entity_id": 30, "target_entity_id": None}
                )
                self.assertEqual(activated.opp_hp, 10 - expected)
                self.assertIs(sim.fire_spell_played, fire_played)

    def test_plays_fire_spell_before_activating_volcano_location(self):
        ents, cats = _base_heroes(opp_hp=8)
        ents.extend([
            _entity(30, "CATA_584", "play", 0, "self", "location", durability=2, counters={"powered_up": 0}),
            _entity(50, "FIR_939", "hand", 0, "self", "spell", cost=2),
        ])
        cats.extend([
            _card_def("CATA_584", "location", cost=3, dur=2),
            _card_def("FIR_939", "spell", cost=2),
        ])
        # Notice: FIR_939 (2) + Volcano empowered (6) = exact 8 lethal ONLY if FIR_939 is cast BEFORE Volcano!
        actions = [
            {"kind": "activate_location", "source_entity_id": 30, "target_entity_id": None},
            {"kind": "cast_spell", "source_entity_id": 50, "target_entity_id": 20},
            {"kind": "end_turn"},
        ]
        req = _make_v2_request(mana=2, entities=ents, self_board=[30], opp_board=[], self_hand=[50], actions=actions, catalog_cards=cats)
        pol = wbp.WarriorBeamPolicy(seed=42)
        resp = sp.execute_policy_request(pol, req)
        self.assertEqual(resp["actions"][0]["action"], {"kind": "cast_spell", "source_entity_id": 50, "target_entity_id": 20})

        snapshot = req["payload"]["snapshot"]
        state = snapshot["state"]
        spell = next(row for row in state["observation"]["entities"] if row["entity_id"] == 50)
        spell["counters"]["is_fire_spell"] = 0
        nonfire = wbp.build_initial_sim_state(state["observation"], state["card_catalog"], snapshot["legal_actions"])
        cast = wbp.step_sim_state(nonfire, actions[1])
        self.assertEqual(wbp.step_sim_state(cast, actions[0]).opp_hp, 3)

    def test_plays_captain_before_fissure_and_pirate_attacks_to_protect_cannoneers_and_find_lethal(self):
        # 2x 1/1 Cannoneers ready on board + Hand Cannon equipped (3/2) + Southsea Captain (3 mana) + Fissure (2 mana).
        # Enemy hero at 14 HP!
        # Optimal sequence (5 mana):
        # 1) Play Southsea Captain (3 mana) -> Cannoneers become 2/2!
        # 2) Cast Fissure (2 mana) -> Cannoneers survive at 2/1, Hero gets +3 Attack (total 6 Attack)!
        # 3) Cannoneers attack for 2+2 = 4, Hero swings Hand Cannon for 6 + 2 Cannoneer shots = 8 -> 12 + 2 EOT = 14 LETHAL!
        # Greedy Fissure-first would kill both 1/1 Cannoneers!
        ents, cats = _base_heroes(opp_hp=12)
        ents[0]["attributes"].update(attack=3, attacks_remaining=1)
        ents.extend([
            _entity(12, "CAP_103", "weapon", None, "self", "weapon", cost=3, atk=3, durability=2),
            _entity(30, "CAP_107t", "play", 0, "self", "minion", cost=1, atk=1, hp=1, attacks_remaining=1, tribes=["pirate"]),
            _entity(31, "CAP_107t", "play", 1, "self", "minion", cost=1, atk=1, hp=1, attacks_remaining=1, tribes=["pirate"]),
            _entity(50, "CORE_NEW1_027", "hand", 0, "self", "minion", cost=3, atk=3, hp=3, tribes=["pirate"]),
            _entity(51, "CATA_582", "hand", 1, "self", "spell", cost=2),
        ])
        cats.extend([
            _card_def("CAP_103", "weapon", cost=3, atk=3, dur=2),
            _card_def("CAP_107t", "minion", cost=1, atk=1, hp=1, tribes=["pirate"]),
            _card_def("CORE_NEW1_027", "minion", cost=3, atk=3, hp=3, tribes=["pirate"]),
            _card_def("CATA_582", "spell", cost=2),
        ])
        actions = [
            {"kind": "cast_spell", "source_entity_id": 51, "target_entity_id": None},
            {"kind": "attack", "source_entity_id": 10, "target_entity_id": 20},
            {"kind": "attack", "source_entity_id": 30, "target_entity_id": 20},
            {"kind": "attack", "source_entity_id": 31, "target_entity_id": 20},
            {"kind": "play_minion", "source_entity_id": 50, "placement": {"mode": "rightmost"}},
            {"kind": "end_turn"},
        ]
        req = _make_v2_request(
            mana=5, entities=ents, self_board=[30, 31], opp_board=[], self_hand=[50, 51],
            actions=actions, catalog_cards=cats, weapon_id=12,
        )
        pol = wbp.WarriorBeamPolicy(seed=42)
        resp = sp.execute_policy_request(pol, req)
        self.assertEqual(resp["actions"][0]["action"]["kind"], "play_minion")
        self.assertEqual(resp["actions"][0]["action"]["source_entity_id"], 50)

    def test_equips_hand_cannon_from_unarmed_hero_after_spawning_cannoneers(self):
        # Unarmed hero (attacks_remaining=0 in raw component read because ATK=0, attacks_this_turn=0).
        # Hand has CAP_105 (2 mana: summon two 1/1 Cannoneers) + CAP_103 Hand Cannon (3 mana: 3/2).
        # Enemy hero at 5 HP -> playing CAP_105 THEN equipping CAP_103 and swinging deals 3 + 2 = 5 guaranteed lethal!
        ents, cats = _base_heroes(opp_hp=5)
        ents.extend([
            _entity(50, "CAP_105", "hand", 0, "self", "spell", cost=2),
            _entity(51, "CAP_103", "hand", 1, "self", "weapon", cost=3, atk=3, durability=2),
        ])
        cats.extend([
            _card_def("CAP_105", "spell", cost=2),
            _card_def("CAP_103", "weapon", cost=3, atk=3, dur=2),
        ])
        actions = [
            {"kind": "play_weapon", "source_entity_id": 51},
            {"kind": "cast_spell", "source_entity_id": 50, "target_entity_id": None},
            {"kind": "end_turn"},
        ]
        req = _make_v2_request(mana=5, entities=ents, self_board=[], opp_board=[], self_hand=[50, 51], actions=actions, catalog_cards=cats)
        pol = wbp.WarriorBeamPolicy(seed=7)
        resp = sp.execute_policy_request(pol, req)
        self.assertEqual(resp["actions"][0]["action"]["source_entity_id"], 50)
        self.assertIn("beam_best=999970.0", resp["reason"])
        self.assertIn("play_weapon -> attack", resp["reason"])

    def test_fissure_unlocks_double_torch_bounce_to_clear_two_giants(self):
        # Enemy has two undamaged 8/5 Taunts threatening lethal (self_hp=6).
        # Hand has CATA_582 Fissure (2 mana, 1 AOE -> both become 8/4 damaged) + ONE CATA_585 Torch (1 mana, deals 8 -> kills 1st 8/4, bounces with 4 excess damage -> kills 2nd 8/4!).
        ents, cats = _base_heroes(opp_hp=30, self_hp=6)
        ents.extend([
            _entity(40, "ENEMY_GIANT_A", "play", 0, "opponent", "minion", cost=5, atk=8, hp=5, max_hp=5, keywords=["taunt"]),
            _entity(41, "ENEMY_GIANT_B", "play", 1, "opponent", "minion", cost=5, atk=8, hp=5, max_hp=5, keywords=["taunt"]),
            _entity(50, "CATA_582", "hand", 0, "self", "spell", cost=2),
            _entity(51, "CATA_585", "hand", 1, "self", "spell", cost=1),
        ])
        cats.extend([
            _card_def("ENEMY_GIANT_A", "minion", cost=5, atk=8, hp=5, keywords=["taunt"]),
            _card_def("ENEMY_GIANT_B", "minion", cost=5, atk=8, hp=5, keywords=["taunt"]),
            _card_def("CATA_582", "spell", cost=2),
            _card_def("CATA_585", "spell", cost=1),
        ])
        # Note: before Fissure, Giants are undamaged so CATA_585 has no valid target yet!
        # Single-step warrior_rules scored Fissure on two 5-HP minions as 3*(1+1) - 3 = +3 (barely positive), whereas Beam Search sees full double-giant wipe!
        actions = [
            {"kind": "cast_spell", "source_entity_id": 50, "target_entity_id": None},
            {"kind": "hero_power", "source_entity_id": 11, "target_entity_id": None},
            {"kind": "end_turn"},
        ]
        req = _make_v2_request(
            mana=4, entities=ents, self_board=[], opp_board=[40, 41], self_hand=[50, 51], actions=actions, catalog_cards=cats,
        )
        pol = wbp.WarriorBeamPolicy(seed=99)
        resp = sp.execute_policy_request(pol, req)
        self.assertEqual(resp["actions"][0]["action"], {"kind": "cast_spell", "source_entity_id": 50, "target_entity_id": None})

    def test_runtime_ranked_attack_is_good_and_ending_turn_is_bad(self):
        for decision_seq in (13, 19, 24):
            with self.subTest(decision_seq=decision_seq):
                req = _runtime_weapon_attack_case(decision_seq)
                snapshot = req["payload"]["snapshot"]
                state = snapshot["state"]
                sim = wbp.build_initial_sim_state(
                    state["observation"],
                    state["card_catalog"],
                    snapshot["legal_actions"],
                )
                attack = {"kind": "attack", "source_entity_id": 10, "target_entity_id": 20}
                attacked = wbp.step_sim_state(sim, attack)
                self.assertIsNotNone(attacked)
                self.assertGreater(
                    wbp.evaluate_sim_state(attacked, steps_taken=1),
                    wbp.evaluate_sim_state(sim),
                )
                resp = sp.execute_policy_request(wbp.WarriorBeamPolicy(seed=20261120), req)
                self.assertEqual(resp["actions"][0]["action"], attack)

    def test_native_valid_attack_pair_can_bypass_visible_taunt(self):
        ents, cats = _base_heroes(opp_hp=3)
        ents.extend([
            _entity(30, "CAP_107", "play", 0, "self", "minion", atk=3, hp=1,
                    attacks_remaining=1, exhausted=False, tribes=["pirate"]),
            _entity(40, "CORE_UNG_928", "play", 0, "opponent", "minion", atk=3, hp=5,
                    max_hp=5, attacks_remaining=0, exhausted=True, keywords=["taunt"]),
        ])
        cats.extend([
            _card_def("CAP_107", "minion", atk=3, hp=1, tribes=["pirate"]),
            _card_def("CORE_UNG_928", "minion", atk=3, hp=5, keywords=["taunt"]),
        ])
        face = {"kind": "attack", "source_entity_id": 30, "target_entity_id": 20}
        req = _make_v2_request(
            mana=0,
            entities=ents,
            self_board=[30],
            opp_board=[40],
            self_hand=[],
            actions=[
                face,
                {"kind": "attack", "source_entity_id": 30, "target_entity_id": 40},
                {"kind": "end_turn"},
            ],
            catalog_cards=cats,
        )
        snapshot = req["payload"]["snapshot"]
        state = snapshot["state"]
        sim = wbp.build_initial_sim_state(
            state["observation"],
            state["card_catalog"],
            snapshot["legal_actions"],
        )
        self.assertEqual(sim.taunt_ignoring_attackers, frozenset({30}))
        attacked = wbp.step_sim_state(sim, face)
        self.assertIsNotNone(attacked)
        self.assertLessEqual(attacked.opp_hp, 0)
        resp = sp.execute_policy_request(wbp.WarriorBeamPolicy(seed=20261120), req)
        self.assertEqual(resp["actions"][0]["action"], face)

    def test_visible_taunt_still_blocks_attackers_without_native_bypass_pair(self):
        ents, cats = _base_heroes(opp_hp=3)
        ents.extend([
            _entity(30, "CAP_107", "play", 0, "self", "minion", atk=3, hp=1,
                    attacks_remaining=1, exhausted=False, tribes=["pirate"]),
            _entity(40, "CORE_UNG_928", "play", 0, "opponent", "minion", atk=3, hp=5,
                    max_hp=5, attacks_remaining=0, exhausted=True, keywords=["taunt"]),
        ])
        cats.extend([
            _card_def("CAP_107", "minion", atk=3, hp=1, tribes=["pirate"]),
            _card_def("CORE_UNG_928", "minion", atk=3, hp=5, keywords=["taunt"]),
        ])
        req = _make_v2_request(
            mana=0,
            entities=ents,
            self_board=[30],
            opp_board=[40],
            self_hand=[],
            actions=[
                {"kind": "attack", "source_entity_id": 30, "target_entity_id": 40},
                {"kind": "end_turn"},
            ],
            catalog_cards=cats,
        )
        snapshot = req["payload"]["snapshot"]
        state = snapshot["state"]
        sim = wbp.build_initial_sim_state(
            state["observation"],
            state["card_catalog"],
            snapshot["legal_actions"],
        )
        self.assertEqual(sim.taunt_ignoring_attackers, frozenset())
        self.assertIsNone(
            wbp.step_sim_state(
                sim,
                {"kind": "attack", "source_entity_id": 30, "target_entity_id": 20},
            )
        )

    def test_runtime_ranked_turn_six_location_has_better_setup_score_than_untriggered_weapon(self):
        ents, cats = _base_heroes(opp_hp=29)
        ents.extend([
            _entity(34, "CAP_102", "hand", 0, "self", "minion", cost=4, atk=3, hp=4, tribes=["pirate"]),
            _entity(37, "CATA_584", "hand", 1, "self", "location", cost=3, durability=2),
            _entity(38, "CATA_585", "hand", 2, "self", "spell", cost=1),
            _entity(52, "CATA_582", "hand", 3, "self", "spell", cost=2),
            _entity(53, "CAP_103", "hand", 4, "self", "weapon", cost=3, atk=3, durability=2),
        ])
        cats.extend([
            _card_def("CAP_102", "minion", cost=4, atk=3, hp=4, tribes=["pirate"]),
            _card_def("CATA_584", "location", cost=3, dur=2),
            _card_def("CATA_585", "spell", cost=1),
            _card_def("CATA_582", "spell", cost=2),
            _card_def("CAP_103", "weapon", cost=3, atk=3, dur=2),
        ])
        actions = [
            {"kind": "play_location", "source_entity_id": 37, "placement": {"mode": "rightmost"}},
            {"kind": "cast_spell", "source_entity_id": 52, "target_entity_id": None},
            {"kind": "play_weapon", "source_entity_id": 53},
            {"kind": "hero_power", "source_entity_id": 11, "target_entity_id": None},
            {"kind": "end_turn"},
        ]
        req = _make_v2_request(
            mana=3,
            entities=ents,
            self_board=[],
            opp_board=[],
            self_hand=[34, 37, 38, 52, 53],
            actions=actions,
            catalog_cards=cats,
            decision_seq=9,
        )
        snapshot = req["payload"]["snapshot"]
        state = snapshot["state"]
        sim = wbp.build_initial_sim_state(
            state["observation"],
            state["card_catalog"],
            snapshot["legal_actions"],
        )
        good_action = {"kind": "play_location", "source_entity_id": 37, "placement": {"mode": "rightmost"}}
        good = wbp.step_sim_state(sim, good_action)
        bad = wbp.step_sim_state(sim, {"kind": "play_weapon", "source_entity_id": 53})
        self.assertIsNotNone(good)
        self.assertIsNotNone(bad)
        self.assertGreater(wbp.evaluate_sim_state(good, 1), wbp.evaluate_sim_state(bad, 1))

    def test_cannoneers_increase_instead_of_decrease_value_of_current_swing(self):
        req = _runtime_weapon_attack_case(13)
        snapshot = req["payload"]["snapshot"]
        state = snapshot["state"]
        with_cannoneers = wbp.build_initial_sim_state(
            state["observation"],
            state["card_catalog"],
            snapshot["legal_actions"],
        )
        with_cannoneers.enemy_board = []
        with_cannoneers.opp_hp = 30
        without_cannoneers = with_cannoneers.clone()
        without_cannoneers.friendly_board = []
        attack = {"kind": "attack", "source_entity_id": 10, "target_entity_id": 20}
        after_with = wbp.step_sim_state(with_cannoneers, attack)
        after_without = wbp.step_sim_state(without_cannoneers, attack)
        self.assertIsNotNone(after_with)
        self.assertIsNotNone(after_without)
        gain_with = wbp.evaluate_sim_state(after_with, 1) - wbp.evaluate_sim_state(with_cannoneers)
        gain_without = wbp.evaluate_sim_state(after_without, 1) - wbp.evaluate_sim_state(without_cannoneers)
        self.assertGreater(gain_with, gain_without)

    def test_face_pressure_is_monotonic_at_runtime_thresholds(self):
        req = _runtime_weapon_attack_case(24)
        snapshot = req["payload"]["snapshot"]
        state = snapshot["state"]
        base = wbp.build_initial_sim_state(
            state["observation"],
            state["card_catalog"],
            snapshot["legal_actions"],
        )
        base.self_hero_attacks_left = 0
        base.friendly_board = []
        for higher_life, lower_life in ((21, 20), (13, 12)):
            higher = base.clone()
            lower = base.clone()
            higher.opp_hp = higher_life
            lower.opp_hp = lower_life
            self.assertGreater(
                wbp.evaluate_sim_state(lower),
                wbp.evaluate_sim_state(higher),
                f"dealing damage across {higher_life}->{lower_life} must improve the score",
            )

    def test_mulligan_tosses_tuskpiercer_and_hogger_while_keeping_early_pirates(self):
        ents, cats = _base_heroes()
        ents.extend([
            _entity(60, "CAP_107", "hand", 0, "self", "minion", cost=1, atk=3, hp=1, tribes=["pirate"]),
            _entity(61, "CAP_104", "hand", 1, "self", "minion", cost=2, atk=2, hp=3, tribes=["pirate"]),
            _entity(62, "JAIL_421", "hand", 2, "self", "minion", cost=4, atk=3, hp=3, keywords=["charge"]),
            _entity(63, "JAIL_384", "hand", 3, "self", "minion", cost=8, atk=10, hp=10, keywords=["taunt"]),
        ])
        cats.extend([
            _card_def("CAP_107", "minion", cost=1, atk=3, hp=1, tribes=["pirate"]),
            _card_def("CAP_104", "minion", cost=2, atk=2, hp=3, tribes=["pirate"]),
            _card_def("JAIL_421", "minion", cost=4, atk=3, hp=3, keywords=["charge"]),
            _card_def("JAIL_384", "minion", cost=8, atk=10, hp=10, keywords=["taunt"]),
        ])
        cand_ids = [60, 61, 62, 63]
        choice = {
            "choice_id": 2,
            "kind": "mulligan",
            "source_entity_id": None,
            "min_selections": 0,
            "max_selections": 4,
            "candidate_entity_ids": cand_ids,
            "mulligan_replace_entity_ids": [],
        }
        actions = [
            {"kind": "mulligan", "choice_id": 2, "replace_entity_ids": [cand_ids[i] for i in range(4) if mask & (1 << i)]}
            for mask in range(16)
        ]
        req = _make_v2_request(
            phase="mulligan", mana=0, entities=ents, self_board=[], opp_board=[], self_hand=cand_ids,
            actions=actions, catalog_cards=cats, choice=choice,
        )
        pol = wbp.WarriorBeamPolicy(seed=1)
        resp = sp.execute_policy_request(pol, req)
        self.assertEqual(resp["actions"][0]["action"]["replace_entity_ids"], [62, 63])

    def test_seeded_random_fallback_handles_discover_suboption_and_unknown_derived_cards_quickly(self):
        ents, cats = _base_heroes()
        ents.extend([
            _entity(70, "DERIVED_DG_1", "choice", 0, "self", "minion", cost=3, atk=4, hp=4),
            _entity(71, "DERIVED_DG_2", "choice", 1, "self", "minion", cost=5, atk=6, hp=6),
            _entity(72, "DERIVED_DG_3", "choice", 2, "self", "minion", cost=2, atk=2, hp=3),
        ])
        cats.extend([
            _card_def("DERIVED_DG_1", "minion", cost=3, atk=4, hp=4),
            _card_def("DERIVED_DG_2", "minion", cost=5, atk=6, hp=6),
            _card_def("DERIVED_DG_3", "minion", cost=2, atk=2, hp=3),
        ])
        choice = {
            "choice_id": 9,
            "kind": "general_single",
            "source_entity_id": None,
            "min_selections": 1,
            "max_selections": 1,
            "candidate_entity_ids": [70, 71, 72],
        }
        actions = [
            {"kind": "choose", "choice_id": 9, "entity_ids": [70]},
            {"kind": "choose", "choice_id": 9, "entity_ids": [71]},
            {"kind": "choose", "choice_id": 9, "entity_ids": [72]},
        ]
        req = _make_v2_request(
            phase="choice", mana=4, entities=ents, self_board=[], opp_board=[], self_hand=[],
            actions=actions, catalog_cards=cats, choice=choice,
        )
        pol_a, _ = sp.resolve_policy("warrior_beam", seed=20261118)
        pol_b, _ = sp.resolve_policy("warrior_beam", seed=20261118)
        t0 = time.perf_counter()
        resp_a = sp.execute_policy_request(pol_a, req)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        resp_b = sp.execute_policy_request(pol_b, req)
        self.assertEqual(resp_a["status"], "act")
        self.assertEqual(resp_a["actions"], resp_b["actions"])
        self.assertIn("random_fallback", resp_a["reason"])
        self.assertLess(elapsed_ms, 50.0)

        # Also verify unknown derived spell in main_action uses random fallback towards enemy rather than self-damage or halting
        ents_u, cats_u = _base_heroes()
        ents_u.append(_entity(80, "UNKNOWN_PYRO", "hand", 0, "self", "spell", cost=2, effective_text="造成 5 点伤害。"))
        cats_u.append(_card_def("UNKNOWN_PYRO", "spell", cost=2, text="造成 5 点伤害。"))
        u_actions = [
            {"kind": "cast_spell", "source_entity_id": 80, "target_entity_id": 10},  # self hero
            {"kind": "cast_spell", "source_entity_id": 80, "target_entity_id": 20},  # opponent hero
            {"kind": "end_turn"},
        ]
        req_u = _make_v2_request(
            phase="main_action", mana=2, entities=ents_u, self_board=[], opp_board=[], self_hand=[80],
            actions=u_actions, catalog_cards=cats_u,
        )
        resp_u = sp.execute_policy_request(pol_a, req_u)
        self.assertEqual(resp_u["actions"][0]["action"], {"kind": "cast_spell", "source_entity_id": 80, "target_entity_id": 20})

    def test_llm_hybrid_skips_endpoint_for_modeled_beam_decision(self):
        ents, cats = _base_heroes(opp_hp=8)
        ents.append(_entity(50, "FIR_939", "hand", 0, "self", "spell", cost=2))
        cats.append(_card_def("FIR_939", "spell", cost=2))
        actions = [
            {"kind": "cast_spell", "source_entity_id": 50, "target_entity_id": 20},
            {"kind": "end_turn"},
        ]
        req = _make_v2_request(
            mana=2,
            entities=ents,
            self_board=[],
            opp_board=[],
            self_hand=[50],
            actions=actions,
            catalog_cards=cats,
        )

        def unexpected_transport(_payload, _timeout):
            self.fail("Modeled Beam decisions must not call the LLM endpoint.")

        pol = wbllm.WarriorBeamLLMPolicy(seed=42, transport=unexpected_transport)
        traces = []
        resp = sp.execute_policy_request(pol, req, trace_sink=traces.append)
        self.assertEqual(resp["actions"][0]["action"], actions[0])
        self.assertIn(wbllm.VERSION, resp["reason"])
        self.assertIn("beam_best", resp["reason"])
        self.assertEqual(traces[0]["metadata"]["generator_kind"], "beam_search")

    def test_llm_hybrid_uses_structured_player_view_input_for_uncertain_choice(self):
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
        req = _make_v2_request(
            phase="choice",
            mana=4,
            entities=ents,
            self_board=[],
            opp_board=[],
            self_hand=[],
            actions=actions,
            catalog_cards=cats,
            choice=choice,
        )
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
                            "reason": "The larger minion is the best visible value.",
                        }).decode(),
                    }],
                }],
            }

        pol = wbllm.WarriorBeamLLMPolicy(seed=7, timeout_ms=1800, transport=transport)
        traces = []
        resp = sp.execute_policy_request(pol, req, trace_sink=traces.append)
        self.assertEqual(resp["actions"][0]["action"], actions[1])
        self.assertIn("llm(phase:choice)", resp["reason"])
        self.assertEqual(len(calls), 1)
        payload, timeout = calls[0]
        self.assertEqual(payload["model"], wbllm.DEFAULT_MODEL)
        self.assertEqual(timeout, 1.8)
        self.assertEqual(payload["max_output_tokens"], 350)
        model_input = json.loads(payload["input"][1]["content"][0]["text"])
        self.assertEqual(model_input["schema_version"], "warrior_beam_llm_input_v1")
        self.assertEqual([row["candidate_id"] for row in model_input["candidates"]], [row["candidate_id"] for row in offered])
        self.assertEqual(model_input["candidates"][1]["selected_entities"][0]["card_id"], "DERIVED_DG_2")
        self.assertNotIn("opponent hand", payload["input"][0]["content"][0]["text"].lower())
        self.assertEqual(traces[0]["metadata"]["generator_kind"], "llm")
        self.assertEqual(traces[0]["metadata"]["model"], wbllm.DEFAULT_MODEL)

    def test_llm_hybrid_timeout_falls_back_once_to_seeded_choice(self):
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
        req = _make_v2_request(
            phase="choice",
            mana=4,
            entities=ents,
            self_board=[],
            opp_board=[],
            self_hand=[],
            actions=actions,
            catalog_cards=cats,
            choice=choice,
        )
        call_count = 0

        def timeout_transport(_payload, _timeout):
            nonlocal call_count
            call_count += 1
            raise TimeoutError("synthetic timeout")

        hybrid = wbllm.WarriorBeamLLMPolicy(seed=20261119, transport=timeout_transport)
        beam_only = wbp.WarriorBeamPolicy(seed=20261119)
        traces = []
        hybrid_resp = sp.execute_policy_request(hybrid, req, trace_sink=traces.append)
        beam_resp = sp.execute_policy_request(beam_only, req)
        self.assertEqual(call_count, 1)
        self.assertEqual(hybrid_resp["actions"], beam_resp["actions"])
        self.assertIn("llm_fallback(phase:choice,timeout)", hybrid_resp["reason"])
        self.assertEqual(traces[0]["metadata"]["generator_kind"], "seeded_fallback")
        self.assertEqual(traces[0]["metadata"]["failure"], "timeout")

    def test_llm_hybrid_rejects_unoffered_candidate_and_uses_seeded_fallback(self):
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
        req = _make_v2_request(
            phase="choice",
            mana=4,
            entities=ents,
            self_board=[],
            opp_board=[],
            self_hand=[],
            actions=actions,
            catalog_cards=cats,
            choice=choice,
        )

        def invalid_transport(_payload, _timeout):
            return {
                "output": [{
                    "content": [{
                        "type": "output_text",
                        "text": '{"candidate_id":"invented","reason":"not offered"}',
                    }],
                }],
            }

        with tempfile.TemporaryDirectory() as temp:
            pol = wbllm.WarriorBeamLLMPolicy(
                seed=17,
                transport=invalid_transport,
                diagnostics_dir=Path(temp),
            )
            resp = sp.execute_policy_request(pol, req)
            diagnostics = list(Path(temp).glob("llm-call-*.json"))
            self.assertEqual(len(diagnostics), 1)
            diagnostic = json.loads(diagnostics[0].read_text())
        self.assertEqual(diagnostic["status"], "failed")
        self.assertEqual(diagnostic["error"]["code"], "candidate_not_offered")
        self.assertEqual(diagnostic["parsed_selection"]["candidate_id"], "invented")
        self.assertEqual(diagnostic["payload"]["max_output_tokens"], 350)
        self.assertEqual(wbllm.DEFAULT_TIMEOUT_MS, 6000)
        self.assertEqual(resp["status"], "act")
        self.assertIn("candidate_not_offered", resp["reason"])


if __name__ == "__main__":
    unittest.main()
