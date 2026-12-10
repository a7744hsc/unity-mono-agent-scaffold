"""Cannon Warrior same-turn Beam Search rollout policy with seeded random fallback.

Models all 17 cards of the 30-card Cannon Warrior deck plus generic minion/weapon
combat keywords across multi-step same-turn sequences, and falls back to a
deterministic seeded RNG on Discover, multi-choice, suboptions, Rewind, or
unknown derived card effects so gameplay never halts on unmodeled interactions.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import random
import re
import secrets
from typing import Any

from ... import decision_protocol_v1 as p, game_observation, policy_api as sp, policy_deck_binding
from . import rules as warrior_rules

VERSION = "cannon-warrior-beam-v3"

FIRE_SPELL_IDS = frozenset({"CATA_582", "CATA_585", "FIR_939"})
KNOWN_DECK_CARDS = frozenset({
    "CAP_102",       # 眺望陆地 (4): Draw 2, summon two 1/1 Cannoneers
    "CAP_103",       # 手持火炮 (3, 3/2 weapon): After your hero attacks, your Cannoneers FIRE!
    "CAP_104",       # 炸药工程师 (2, 2/3 Pirate): On your turn, friendly Pirates deal 1 more damage
    "CAP_105",       # 钩手拖曳 (2): Discover a Pirate, summon two 1/1 Cannoneers
    "CAP_106",       # 克罗雷船长 (5, 4/5 Pirate): Cannoneers fire an extra shot; Battlecry: summon two 1/1 Cannoneers
    "CAP_107",       # 火炮长 (1, 3/1 Pirate): Battlecry: get a 1/1 Cannoneer
    "CAP_107t",      # 火炮手 (1, 1/1 Pirate): End of turn deal 1 damage to a random enemy
    "CATA_582",      # 灼热裂隙 (2, Fire): Deal 1 damage to all minions; give your hero +3 Attack this turn
    "CATA_584",      # 喷发火山 (3, Location): Deal 3 split to enemies; if Fire spell played this turn, deal 3 more
    "CATA_585",      # 烈火炙烤 (1, Fire): Deal 8 to a damaged minion; return to hand with excess damage
    "CORE_DRG_024",  # 空中悍匪 (1, 1/2 Pirate): Battlecry: add a random Pirate to hand
    "CORE_NEW1_027", # 南海船长 (3, 3/3 Pirate): Your other Pirates have +1/+1
    "CORE_REV_990",  # 赤红深渊 (1, Location): Deal 1 damage to a minion and give it +2 Attack
    "EDR_492",       # 鸭妈妈 (4, 2/3 Beast): Battlecry: summon three 1/1 Ducklings with Rush
    "FIR_939",       # 影焰晕染 (2, Fire): Deal 2 damage; Discover a Warrior minion with Dark Gift
    "JAIL_384",      # 破链灾星霍格 (8, 10/10 Taunt)
    "JAIL_421",      # 突牙 (4, 3/3 Charge): Summoned from hand/deck after 4 friendly characters take damage in a turn
    "TIME_034",      # 现场播报员 (4, 3/3 Rewind): Both players equip a random weapon; give yours +1/+1
    "GAME_005",      # 幸运币 (0): Gain 1 Mana Crystal this turn only
    "HERO_01bp",     # 全副武装 (2): Gain 2 Armor
})

MULLIGAN_BASE_KEEP: dict[str, int] = {
    "CAP_107": 24,
    "CORE_DRG_024": 19,
    "CAP_104": 17,
    "CAP_105": 16,
    "FIR_939": 11,
    "CORE_REV_990": 7,
    "CAP_103": 6,
    "CORE_NEW1_027": -2,
    "CATA_584": -3,
    "CATA_582": -5,
    "CATA_585": -5,
    "CAP_102": -18,
    "EDR_492": -18,
    "TIME_034": -20,
    "CAP_106": -22,
    "JAIL_421": -35,  # Keep in deck to pull for free via 4-friendly-damaged trigger
    "JAIL_384": -40,  # 8-cost brick
}

ENGINE_BOARD_BONUS: dict[str, float] = {
    "CAP_106": 14.0,
    "CAP_104": 11.0,
    "CORE_NEW1_027": 8.0,
    "CAP_107t": 6.5,
}

_DAMAGE_HINT_RE = re.compile(r"(deal\s+\d+\s+damage|造成\s*\d+\s*点伤害|消灭|destroy)", re.IGNORECASE)


def _is_pirate(entity: dict[str, Any], catalog_map: dict[str, dict[str, Any]]) -> bool:
    tribes = entity.get("effective_tribes")
    if tribes is None:
        tribes = (catalog_map.get(entity.get("card_id", ""), {}) or {}).get("tribes") or ()
    return "pirate" in tribes or "all" in tribes


def _displayed_number(entity: dict[str, Any], card_id: str, base: int) -> int | None:
    current = entity.get("effective_text")
    if not current or card_id not in warrior_rules.TEXTS:
        return None
    norm_cur = warrior_rules.normalized(current)
    for template_raw in warrior_rules.TEXTS[card_id]:
        pattern = re.escape(warrior_rules.normalized(template_raw)).replace(str(base), r"([0-9]{1,3})", 1)
        m = re.fullmatch(pattern, norm_cur)
        if m:
            return int(m.group(1))
    return None


@dataclass
class SimEntity:
    entity_id: int
    card_id: str
    card_type: str  # "minion" | "location" | "weapon" | "spell" | "hero_power" | "hero" | "other"
    cost: int
    atk: int
    hp: int
    max_hp: int
    durability: int
    cooldown: int
    attacks_left: int
    rush_only: bool
    is_pirate: bool
    silenced: bool
    dormant: bool
    taunt: bool
    divine_shield: bool
    poisonous: bool
    lifesteal: bool
    reborn: bool
    windfury: bool
    immune: bool
    stealth: bool
    elusive: bool
    frozen: bool
    spell_power: int
    displayed_damage: int | None = None
    modeled_hand_card: bool = True
    is_fire_spell: bool = False
    volcano_damage_hint: int | None = None

    def clone(self) -> "SimEntity":
        return SimEntity(
            entity_id=self.entity_id,
            card_id=self.card_id,
            card_type=self.card_type,
            cost=self.cost,
            atk=self.atk,
            hp=self.hp,
            max_hp=self.max_hp,
            durability=self.durability,
            cooldown=self.cooldown,
            attacks_left=self.attacks_left,
            rush_only=self.rush_only,
            is_pirate=self.is_pirate,
            silenced=self.silenced,
            dormant=self.dormant,
            taunt=self.taunt,
            divine_shield=self.divine_shield,
            poisonous=self.poisonous,
            lifesteal=self.lifesteal,
            reborn=self.reborn,
            windfury=self.windfury,
            immune=self.immune,
            stealth=self.stealth,
            elusive=self.elusive,
            frozen=self.frozen,
            spell_power=self.spell_power,
            displayed_damage=self.displayed_damage,
            modeled_hand_card=self.modeled_hand_card,
            is_fire_spell=self.is_fire_spell,
            volcano_damage_hint=self.volcano_damage_hint,
        )


@dataclass
class SimState:
    turn: int
    mana: int
    mana_max: int
    max_board_slots: int
    max_hand_slots: int
    deck_count: int
    opp_secret_count: int
    self_hp: int
    self_max_hp: int
    self_armor: int
    self_hero_id: int
    self_hero_temp_atk: int
    self_hero_attacks_left: int
    self_hero_frozen: bool
    self_hero_immune: bool
    weapon_card_id: str | None
    weapon_atk: int
    weapon_durability: int
    weapon_silenced: bool
    hero_power_id: int | None
    hero_power_cost: int
    hero_power_usable: bool
    opp_hp: int
    opp_armor: int
    opp_hero_id: int
    opp_hero_immune: bool
    opp_hero_divine_shield: bool
    opp_hero_blocking_effects: bool
    friendly_board: list[SimEntity]
    enemy_board: list[SimEntity]
    hand: list[SimEntity]
    fire_spell_played: bool | None
    friendly_damaged_count: int
    tuskpiercer_pulled: bool
    tuskpiercer_possible_in_deck: bool
    taunt_ignoring_attackers: frozenset[int]
    unknown_cards_drawn: int = 0
    expected_random_face_damage: float = 0.0
    expected_random_board_damage: float = 0.0
    next_synth_id: int = -1

    def clone(self) -> "SimState":
        return SimState(
            turn=self.turn,
            mana=self.mana,
            mana_max=self.mana_max,
            max_board_slots=self.max_board_slots,
            max_hand_slots=self.max_hand_slots,
            deck_count=self.deck_count,
            opp_secret_count=self.opp_secret_count,
            self_hp=self.self_hp,
            self_max_hp=self.self_max_hp,
            self_armor=self.self_armor,
            self_hero_id=self.self_hero_id,
            self_hero_temp_atk=self.self_hero_temp_atk,
            self_hero_attacks_left=self.self_hero_attacks_left,
            self_hero_frozen=self.self_hero_frozen,
            self_hero_immune=self.self_hero_immune,
            weapon_card_id=self.weapon_card_id,
            weapon_atk=self.weapon_atk,
            weapon_durability=self.weapon_durability,
            weapon_silenced=self.weapon_silenced,
            hero_power_id=self.hero_power_id,
            hero_power_cost=self.hero_power_cost,
            hero_power_usable=self.hero_power_usable,
            opp_hp=self.opp_hp,
            opp_armor=self.opp_armor,
            opp_hero_id=self.opp_hero_id,
            opp_hero_immune=self.opp_hero_immune,
            opp_hero_divine_shield=self.opp_hero_divine_shield,
            opp_hero_blocking_effects=self.opp_hero_blocking_effects,
            friendly_board=[e.clone() for e in self.friendly_board],
            enemy_board=[e.clone() for e in self.enemy_board],
            hand=[e.clone() for e in self.hand],
            fire_spell_played=self.fire_spell_played,
            friendly_damaged_count=self.friendly_damaged_count,
            tuskpiercer_pulled=self.tuskpiercer_pulled,
            tuskpiercer_possible_in_deck=self.tuskpiercer_possible_in_deck,
            taunt_ignoring_attackers=self.taunt_ignoring_attackers,
            unknown_cards_drawn=self.unknown_cards_drawn,
            expected_random_face_damage=self.expected_random_face_damage,
            expected_random_board_damage=self.expected_random_board_damage,
            next_synth_id=self.next_synth_id,
        )

    def alloc_id(self) -> int:
        eid = self.next_synth_id
        self.next_synth_id -= 1
        return eid

    @property
    def free_slots(self) -> int:
        return max(0, self.max_board_slots - len(self.friendly_board))

    @property
    def hero_attack_value(self) -> int:
        wep = self.weapon_atk if self.weapon_durability > 0 else 0
        return max(0, wep + self.self_hero_temp_atk)

    def captain_count(self) -> int:
        return sum(
            1 for m in self.friendly_board
            if m.card_type == "minion" and not m.dormant and not m.silenced and m.card_id == "CORE_NEW1_027"
        )

    def engineer_count(self) -> int:
        return sum(
            1 for m in self.friendly_board
            if m.card_type == "minion" and not m.dormant and not m.silenced and m.card_id == "CAP_104"
        )

    def crowley_count(self) -> int:
        return sum(
            1 for m in self.friendly_board
            if m.card_type == "minion" and not m.dormant and not m.silenced and m.card_id == "CAP_106"
        )

    def cannoneer_count(self) -> int:
        return sum(
            1 for m in self.friendly_board
            if m.card_type == "minion" and not m.dormant and not m.silenced and m.card_id == "CAP_107t"
        )

    def total_spell_power(self) -> int:
        return sum(m.spell_power for m in self.friendly_board if m.card_type == "minion" and not m.dormant and not m.silenced)

    def active_enemy_taunts(self) -> list[SimEntity]:
        return [
            e for e in self.enemy_board
            if e.card_type == "minion" and not e.dormant and e.taunt and not e.stealth and not e.immune and e.hp > 0
        ]

    def dedup_signature(self) -> tuple[Any, ...]:
        fb = tuple(
            (m.card_id, m.card_type, m.atk, m.hp, m.max_hp, m.durability, m.cooldown,
             m.attacks_left, m.rush_only, m.taunt, m.divine_shield, m.silenced, m.volcano_damage_hint)
            for m in self.friendly_board
        )
        eb = tuple(
            (m.entity_id, m.atk, m.hp, m.max_hp, m.taunt, m.divine_shield)
            for m in self.enemy_board
        )
        hd = tuple(sorted((c.card_id, c.cost, c.displayed_damage, c.is_fire_spell) for c in self.hand))
        return (
            self.mana,
            self.self_hp,
            self.self_armor,
            self.self_hero_temp_atk,
            self.self_hero_attacks_left,
            self.weapon_card_id,
            self.weapon_atk,
            self.weapon_durability,
            self.hero_power_usable,
            self.opp_hp,
            self.opp_armor,
            self.opp_hero_divine_shield,
            tuple(sorted(self.taunt_ignoring_attackers)),
            self.fire_spell_played,
            self.friendly_damaged_count,
            self.unknown_cards_drawn,
            round(self.expected_random_face_damage, 1),
            round(self.expected_random_board_damage, 1),
            fb,
            eb,
            hd,
        )


def _build_sim_entity(
    raw: dict[str, Any],
    catalog_map: dict[str, dict[str, Any]],
    *,
    rush_only: bool = False,
    in_hand: bool = False,
) -> SimEntity:
    attrs = raw["attributes"]
    kws = set(raw.get("keywords") or ())
    cid = raw["card_id"]
    ctype = raw["card_type"]
    cat_entry = catalog_map.get(cid) or {}
    cost = attrs.get("cost") if attrs.get("cost_currency") in ("mana", None) and type(attrs.get("cost")) is int else (
        cat_entry.get("base_cost") if type(cat_entry.get("base_cost")) is int else 0
    )
    atk = attrs.get("attack") if type(attrs.get("attack")) is int else (
        cat_entry.get("base_attack") if type(cat_entry.get("base_attack")) is int else 0
    )
    hp = attrs.get("health") if type(attrs.get("health")) is int else (
        cat_entry.get("base_health") if type(cat_entry.get("base_health")) is int else 0
    )
    max_hp = attrs.get("max_health") if type(attrs.get("max_health")) is int else hp
    dur = (
        attrs.get("durability") if type(attrs.get("durability")) is int
        else attrs.get("charges") if type(attrs.get("charges")) is int
        else cat_entry.get("base_durability") if type(cat_entry.get("base_durability")) is int
        else hp if hp > 0
        else (2 if ctype in ("location", "weapon") else 0)
    )
    counters = raw.get("counters") or {}
    cooldown = counters.get("location_cooldown", 0)
    if type(cooldown) is not int:
        cooldown = 0
    sp_val = counters.get("spell_power", 0)
    if type(sp_val) is not int or sp_val < 0:
        sp_val = 1 if "spell_power" in kws else 0

    rem = attrs.get("attacks_remaining")
    dormant = attrs.get("dormant") is True or "dormant" in kws
    frozen = "frozen" in kws
    cant_atk = counters.get("cant_attack_raw", 0)
    used_atk = counters.get("attacks_this_turn", 0) if type(counters.get("attacks_this_turn")) is int else 0
    extra_atk = counters.get("extra_attacks_this_turn", 0) if type(counters.get("extra_attacks_this_turn")) is int else 0
    base_cap = 4 if "mega_windfury" in kws else (2 if "windfury" in kws else 1)
    if in_hand or ctype not in ("minion", "hero") or dormant or frozen or cant_atk != 0 or attrs.get("exhausted") is True:
        attacks_left = 0
    elif type(rem) is int and rem > 0:
        attacks_left = rem
    elif atk <= 0:
        # Unexhausted 0-Attack minion/hero can attack once buffed >0 Attack this turn
        attacks_left = max(0, base_cap + extra_atk - used_atk)
    elif type(rem) is int and rem == 0:
        attacks_left = 0
    else:
        attacks_left = max(0, base_cap + extra_atk - used_atk)

    disp_dmg: int | None = None
    if cid == "CATA_585":
        disp_dmg = _displayed_number(raw, cid, 8) or 8
    elif cid == "FIR_939":
        disp_dmg = _displayed_number(raw, cid, 2)
    elif cid == "CATA_582":
        disp_dmg = _displayed_number(raw, cid, 1)

    modeled = True
    if in_hand and cid not in KNOWN_DECK_CARDS:
        # Generic minions and weapons can be simulated via dynamic stats/keywords; unknown spells/heroes are unmodeled.
        modeled = ctype in ("minion", "weapon")

    school = counters.get("is_fire_spell", int(cid in FIRE_SPELL_IDS))
    volcano = game_observation.volcano_condition(raw) if cid == "CATA_584" and raw["zone"] == "play" else None
    return SimEntity(
        entity_id=raw["entity_id"],
        card_id=cid,
        card_type=ctype,
        cost=max(0, cost),
        atk=max(0, atk),
        hp=max(0, hp),
        max_hp=max(max(0, hp), max_hp),
        durability=max(0, dur),
        cooldown=max(0, cooldown),
        attacks_left=attacks_left,
        rush_only=rush_only,
        is_pirate=_is_pirate(raw, catalog_map),
        silenced=attrs.get("silenced") is True,
        dormant=dormant,
        taunt="taunt" in kws,
        divine_shield="divine_shield" in kws,
        poisonous="poisonous" in kws,
        lifesteal="lifesteal" in kws,
        reborn="reborn" in kws,
        windfury="windfury" in kws or "mega_windfury" in kws,
        immune="immune" in kws,
        stealth="stealth" in kws,
        elusive="elusive" in kws,
        frozen=frozen,
        spell_power=sp_val,
        displayed_damage=disp_dmg,
        modeled_hand_card=modeled,
        is_fire_spell=ctype == "spell" and type(school) is int and school == 1,
        volcano_damage_hint=volcano["damage_hint"] if volcano is not None else None,
    )


def build_initial_sim_state(
    observation: dict[str, Any],
    catalog: dict[str, Any],
    legal_actions: list[dict[str, Any]],
) -> SimState:
    entities = {e["entity_id"]: e for e in observation["entities"]}
    cat_map = {c["card_id"]: c for c in catalog.get("cards", [])}
    opp_hero_id = observation["opponent"]["hero_entity_id"]
    self_hero_id = observation["self"]["hero_entity_id"]
    self_hero = entities[self_hero_id]
    opp_hero = entities[opp_hero_id]

    raw_actions = [row["action"] if "action" in row else row for row in legal_actions]
    offered_attack_pairs = {
        (a["source_entity_id"], a["target_entity_id"])
        for a in raw_actions
        if a["kind"] == "attack"
    }
    offered_attackers = {src for src, _ in offered_attack_pairs}

    enemy_board = [
        _build_sim_entity(entities[eid], cat_map)
        for eid in observation["opponent"]["board_entity_ids"]
        if eid in entities
    ]
    any_enemy_taunt = any(e.taunt and not e.stealth and not e.immune and not e.dormant for e in enemy_board)

    friendly_board: list[SimEntity] = []
    for eid in observation["self"]["board_entity_ids"]:
        if eid not in entities:
            continue
        can_hit_minion = any(src == eid and dst != opp_hero_id for src, dst in offered_attack_pairs)
        can_hit_face = (eid, opp_hero_id) in offered_attack_pairs
        rush_restricted = can_hit_minion and not can_hit_face and not any_enemy_taunt
        ent = _build_sim_entity(entities[eid], cat_map, rush_only=rush_restricted)
        if eid not in offered_attackers and not any_enemy_taunt and enemy_board:
            ent.attacks_left = 0
        elif eid in offered_attackers and ent.attacks_left <= 0:
            ent.attacks_left = 1
        friendly_board.append(ent)

    hand = [
        _build_sim_entity(entities[eid], cat_map, in_hand=True)
        for eid in observation["self"]["hand_entity_ids"]
        if eid in entities
    ]

    wep_id = observation["self"].get("weapon_entity_id")
    wep_ent = entities.get(wep_id) if wep_id is not None else None
    wep_atk = (wep_ent["attributes"].get("attack") or 0) if wep_ent else 0
    wep_dur = (wep_ent["attributes"].get("durability") or 0) if wep_ent else 0
    wep_cid = wep_ent["card_id"] if wep_ent else None
    wep_silenced = (wep_ent["attributes"].get("silenced") is True) if wep_ent else False

    hero_total_atk = self_hero["attributes"].get("attack") or 0
    hero_temp_atk = max(0, hero_total_atk - (wep_atk if wep_dur > 0 else 0))
    hero_kws = set(self_hero.get("keywords") or ())
    hero_rem = self_hero["attributes"].get("attacks_remaining")
    hero_counters = self_hero.get("counters") or {}
    hero_used = hero_counters.get("attacks_this_turn", 0) if type(hero_counters.get("attacks_this_turn")) is int else 0
    hero_extra = hero_counters.get("extra_attacks_this_turn", 0) if type(hero_counters.get("extra_attacks_this_turn")) is int else 0
    hero_cant = hero_counters.get("cant_attack_raw", 0)
    hero_cap = 4 if "mega_windfury" in hero_kws else (2 if "windfury" in hero_kws else 1)
    if "frozen" in hero_kws or hero_cant != 0 or self_hero["attributes"].get("exhausted") is True:
        hero_attacks_left = 0
    elif self_hero_id in offered_attackers:
        hero_attacks_left = max(1, hero_rem if type(hero_rem) is int and hero_rem > 0 else (hero_cap + hero_extra - hero_used))
    elif hero_total_atk == 0:
        # Unarmed hero has attacks_remaining=0 in raw observation solely because ATK=0; equipping CAP_103 or CATA_582 unlocks swing!
        hero_attacks_left = max(0, hero_cap + hero_extra - hero_used)
    else:
        hero_attacks_left = 0

    hp_id: int | None = None
    hp_cost = 2
    hp_usable = False
    for pid in observation["self"].get("hero_power_entity_ids") or ():
        if pid in entities and entities[pid]["card_id"] == "HERO_01bp":
            hp_id = pid
            hp_cost = entities[pid]["attributes"].get("cost") or 2
            hp_usable = any(a["kind"] == "hero_power" and a.get("source_entity_id") == pid for a in raw_actions)
            break

    grave = set(observation["self"].get("graveyard_entity_ids") or ())
    tusk_seen = any(
        entities[eid]["card_id"] == "JAIL_421"
        for eid in (*observation["self"]["board_entity_ids"], *observation["self"]["hand_entity_ids"], *grave)
        if eid in entities
    )
    deck_cnt = observation["self"].get("deck_count")
    if type(deck_cnt) is not int:
        deck_cnt = 10

    opp_kws = set(opp_hero.get("keywords") or ())
    enemy_taunt_ids = {
        entity.entity_id
        for entity in enemy_board
        if entity.card_type == "minion" and not entity.dormant and entity.taunt
        and not entity.stealth and not entity.immune and entity.hp > 0
    }
    taunt_ignoring_attackers = frozenset(
        source_id
        for source_id, target_id in offered_attack_pairs
        if enemy_taunt_ids and (target_id == opp_hero_id or target_id not in enemy_taunt_ids)
    )
    return SimState(
        turn=observation.get("turn") or 1,
        mana=observation["self"]["resources"]["mana_available"] or 0,
        mana_max=observation["self"]["resources"]["mana_max"] or 0,
        max_board_slots=observation["self"].get("max_board_slots") or 7,
        max_hand_slots=observation["self"].get("max_hand_slots") or 10,
        deck_count=deck_cnt,
        opp_secret_count=observation["opponent"].get("secret_count") or 0,
        self_hp=self_hero["attributes"]["health"] or 0,
        self_max_hp=self_hero["attributes"].get("max_health") or 30,
        self_armor=self_hero["attributes"].get("armor") or 0,
        self_hero_id=self_hero_id,
        self_hero_temp_atk=hero_temp_atk,
        self_hero_attacks_left=hero_attacks_left,
        self_hero_frozen="frozen" in hero_kws,
        self_hero_immune="immune" in hero_kws,
        weapon_card_id=wep_cid,
        weapon_atk=wep_atk,
        weapon_durability=wep_dur,
        weapon_silenced=wep_silenced,
        hero_power_id=hp_id,
        hero_power_cost=hp_cost,
        hero_power_usable=hp_usable,
        opp_hp=opp_hero["attributes"]["health"] or 0,
        opp_armor=opp_hero["attributes"].get("armor") or 0,
        opp_hero_id=opp_hero_id,
        opp_hero_immune="immune" in opp_kws,
        opp_hero_divine_shield="divine_shield" in opp_kws,
        opp_hero_blocking_effects=bool(opp_hero.get("effects")),
        friendly_board=friendly_board,
        enemy_board=enemy_board,
        hand=hand,
        fire_spell_played=game_observation.fire_spell_played_this_turn(observation),
        friendly_damaged_count=0,
        tuskpiercer_pulled=False,
        tuskpiercer_possible_in_deck=(not tusk_seen and deck_cnt > 0),
        taunt_ignoring_attackers=taunt_ignoring_attackers,
    )


def _summon_pirate_cannoneers(sim: SimState, count: int) -> int:
    captains = sim.captain_count()
    made = 0
    for _ in range(min(count, sim.free_slots)):
        sim.friendly_board.append(
            SimEntity(
                entity_id=sim.alloc_id(),
                card_id="CAP_107t",
                card_type="minion",
                cost=1,
                atk=1 + captains,
                hp=1 + captains,
                max_hp=1 + captains,
                durability=0,
                cooldown=0,
                attacks_left=0,
                rush_only=False,
                is_pirate=True,
                silenced=False,
                dormant=False,
                taunt=False,
                divine_shield=False,
                poisonous=False,
                lifesteal=False,
                reborn=False,
                windfury=False,
                immune=False,
                stealth=False,
                elusive=False,
                frozen=False,
                spell_power=0,
            )
        )
        made += 1
    return made


def _note_friendly_damaged(sim: SimState, count: int = 1) -> None:
    if count <= 0:
        return
    sim.friendly_damaged_count += count
    if sim.friendly_damaged_count >= 4 and not sim.tuskpiercer_pulled and sim.free_slots > 0:
        idx = next((i for i, c in enumerate(sim.hand) if c.card_id == "JAIL_421"), None)
        if idx is not None:
            tusk = sim.hand.pop(idx)
            tusk.attacks_left = 1
            tusk.rush_only = False
            sim.friendly_board.append(tusk)
            sim.tuskpiercer_pulled = True


def _damage_minion(
    sim: SimState,
    minion: SimEntity,
    amount: int,
    *,
    friendly: bool,
    poisonous: bool = False,
) -> tuple[int, bool]:
    """Apply damage to a minion; returns (actual_hp_lost, died_permanently_or_triggered_death)."""
    if amount <= 0 or minion.immune or minion.dormant or minion.hp <= 0:
        return 0, False
    if minion.divine_shield:
        minion.divine_shield = False
        return 0, False
    dealt = min(minion.hp, amount)
    minion.hp -= amount
    if friendly and dealt > 0:
        _note_friendly_damaged(sim, 1)
    if poisonous and dealt > 0:
        minion.hp = 0
    if minion.hp > 0:
        return dealt, False
    return dealt, True


def _cleanup_deaths(sim: SimState) -> None:
    while True:
        dead_captains = sum(
            1 for m in sim.friendly_board
            if m.card_type == "minion" and m.hp <= 0 and not m.silenced and m.card_id == "CORE_NEW1_027"
        )
        next_fb: list[SimEntity] = []
        for m in sim.friendly_board:
            if m.card_type == "minion" and m.hp <= 0:
                if m.reborn:
                    m.reborn = False
                    m.hp = 1
                    m.max_hp = max(1, m.max_hp)
                    m.divine_shield = False
                    m.attacks_left = 0
                    next_fb.append(m)
                continue
            next_fb.append(m)
        sim.friendly_board = next_fb
        if dead_captains > 0:
            for m in sim.friendly_board:
                if m.card_type == "minion" and m.is_pirate and not m.dormant:
                    m.atk = max(0, m.atk - dead_captains)
                    m.max_hp = max(1, m.max_hp - dead_captains)
                    m.hp = min(m.hp, m.max_hp)

        next_eb: list[SimEntity] = []
        for e in sim.enemy_board:
            if e.card_type == "minion" and e.hp <= 0:
                if e.reborn:
                    e.reborn = False
                    e.hp = 1
                    e.divine_shield = False
                    next_eb.append(e)
                continue
            next_eb.append(e)
        sim.enemy_board = next_eb
        break


def _damage_enemy_hero(sim: SimState, amount: int) -> None:
    if amount <= 0 or sim.opp_hero_immune:
        return
    if sim.opp_hero_divine_shield:
        sim.opp_hero_divine_shield = False
        return
    absorbed = min(sim.opp_armor, amount)
    sim.opp_armor -= absorbed
    sim.opp_hp -= (amount - absorbed)


def _damage_self_hero(sim: SimState, amount: int) -> None:
    if amount <= 0 or sim.self_hero_immune:
        return
    absorbed = min(sim.self_armor, amount)
    sim.self_armor -= absorbed
    rem = amount - absorbed
    sim.self_hp -= rem
    if absorbed + rem > 0:
        _note_friendly_damaged(sim, 1)


def _apply_random_enemy_volley(sim: SimState, shots: int, dmg_per_shot: int) -> None:
    if shots <= 0 or dmg_per_shot <= 0:
        return
    valid_minions = [e for e in sim.enemy_board if e.card_type == "minion" and not e.dormant and not e.immune and e.hp > 0]
    hero_targetable = not sim.opp_hero_immune and (sim.opp_hp + sim.opp_armor) > 0

    # Check 100% deterministic wipe lethal when no enemy has Reborn/blocking effects/Secrets
    if (
        hero_targetable
        and not sim.opp_hero_blocking_effects
        and sim.opp_secret_count == 0
        and not any(e.reborn for e in valid_minions)
        and not any(e.immune for e in sim.enemy_board if e.card_type == "minion" and not e.dormant)
    ):
        shots_needed = math.ceil((sim.opp_hp + sim.opp_armor) / dmg_per_shot) + (1 if sim.opp_hero_divine_shield else 0)
        for e in valid_minions:
            shots_needed += math.ceil(e.hp / dmg_per_shot) + (1 if e.divine_shield else 0)
        if shots >= shots_needed:
            sim.opp_armor = 0
            sim.opp_hp = 0
            sim.enemy_board = [e for e in sim.enemy_board if e.card_type != "minion" or e.dormant]
            return

    total_targets = len(valid_minions) + (1 if hero_targetable else 0)
    if total_targets == 0:
        return
    total_dmg = float(shots * dmg_per_shot)
    if total_targets == 1 and hero_targetable and not valid_minions:
        # Sole target is the enemy hero -> deterministic hits!
        rem_shots = shots
        if sim.opp_hero_divine_shield and rem_shots > 0:
            sim.opp_hero_divine_shield = False
            rem_shots -= 1
        if rem_shots > 0 and not sim.opp_hero_blocking_effects and sim.opp_secret_count == 0:
            _damage_enemy_hero(sim, rem_shots * dmg_per_shot)
        else:
            sim.expected_random_face_damage += rem_shots * dmg_per_shot
        return

    share = total_dmg / total_targets
    if hero_targetable:
        sim.expected_random_face_damage += share
    sim.expected_random_board_damage += share * len(valid_minions)


def step_sim_state(sim: SimState, action: dict[str, Any]) -> SimState | None:
    """Deterministically advance SimState by one action; returns None if action cannot be modeled."""
    kind = action["kind"]
    if kind == "end_turn":
        return sim.clone()

    nxt = sim.clone()

    if kind == "hero_power":
        if not nxt.hero_power_usable or nxt.mana < nxt.hero_power_cost or action.get("target_entity_id") is not None:
            return None
        nxt.mana -= nxt.hero_power_cost
        nxt.hero_power_usable = False
        nxt.self_armor += 2
        return nxt

    if kind == "attack":
        src_id = action["source_entity_id"]
        dst_id = action["target_entity_id"]
        taunts = nxt.active_enemy_taunts()
        taunt_ids = {t.entity_id for t in taunts}

        dst_is_hero = dst_id == nxt.opp_hero_id
        dst_minion = None if dst_is_hero else next(
            (e for e in nxt.enemy_board if e.entity_id == dst_id and e.card_type == "minion" and not e.dormant and e.hp > 0),
            None,
        )
        if not dst_is_hero and dst_minion is None:
            return None
        if dst_is_hero and nxt.opp_hero_immune:
            return None
        if dst_minion is not None and (dst_minion.immune or dst_minion.stealth):
            return None
        if taunt_ids and src_id not in nxt.taunt_ignoring_attackers and (dst_is_hero or dst_id not in taunt_ids):
            return None

        if src_id == nxt.self_hero_id:
            atk_val = nxt.hero_attack_value
            if nxt.self_hero_attacks_left <= 0 or nxt.self_hero_frozen or atk_val <= 0:
                return None
            used_cannon = nxt.weapon_durability > 0 and nxt.weapon_card_id == "CAP_103" and not nxt.weapon_silenced
            nxt.self_hero_attacks_left -= 1
            if dst_is_hero:
                if nxt.opp_secret_count == 0 and not nxt.opp_hero_blocking_effects:
                    _damage_enemy_hero(nxt, atk_val)
                else:
                    nxt.expected_random_face_damage += atk_val
            else:
                assert dst_minion is not None
                retaliation = dst_minion.atk
                _damage_minion(nxt, dst_minion, atk_val, friendly=False)
                _damage_self_hero(nxt, retaliation)
                if nxt.self_hp <= 0:
                    return None
                _cleanup_deaths(nxt)
            if nxt.weapon_durability > 0:
                nxt.weapon_durability -= 1
                if nxt.weapon_durability == 0:
                    nxt.weapon_card_id = None
                    nxt.weapon_atk = 0
            if used_cannon and nxt.opp_hp > 0:
                cannons = nxt.cannoneer_count()
                if cannons > 0:
                    shots = cannons * (1 + nxt.crowley_count())
                    dmg_per_shot = 1 + nxt.engineer_count()
                    _apply_random_enemy_volley(nxt, shots, dmg_per_shot)
            return nxt

        attacker = next(
            (m for m in nxt.friendly_board if m.entity_id == src_id and m.card_type == "minion" and not m.dormant and m.hp > 0),
            None,
        )
        if attacker is None or attacker.attacks_left <= 0 or attacker.frozen or attacker.atk <= 0:
            return None
        if dst_is_hero and attacker.rush_only:
            return None
        attacker.attacks_left -= 1
        dmg = attacker.atk + (nxt.engineer_count() if attacker.is_pirate else 0)
        if dst_is_hero:
            if nxt.opp_secret_count == 0 and not nxt.opp_hero_blocking_effects:
                _damage_enemy_hero(nxt, dmg)
                if attacker.lifesteal and not nxt.opp_hero_divine_shield:
                    nxt.self_hp = min(nxt.self_max_hp, nxt.self_hp + dmg)
            else:
                nxt.expected_random_face_damage += dmg
        else:
            assert dst_minion is not None
            retaliation = dst_minion.atk
            ret_poison = dst_minion.poisonous
            dealt, _ = _damage_minion(nxt, dst_minion, dmg, friendly=False, poisonous=attacker.poisonous)
            if attacker.lifesteal and dealt > 0:
                nxt.self_hp = min(nxt.self_max_hp, nxt.self_hp + dealt)
            _damage_minion(nxt, attacker, retaliation, friendly=True, poisonous=ret_poison)
            _cleanup_deaths(nxt)
        return nxt

    if kind == "activate_location":
        loc = next(
            (m for m in nxt.friendly_board if m.entity_id == action["source_entity_id"] and m.card_type == "location"),
            None,
        )
        if loc is None or loc.silenced or loc.cooldown != 0 or loc.durability <= 0:
            return None
        tid = action.get("target_entity_id")
        if loc.card_id == "CORE_REV_990":
            if tid is None:
                return None
            f_tgt = next((m for m in nxt.friendly_board if m.entity_id == tid and m.card_type == "minion" and not m.dormant), None)
            e_tgt = next((e for e in nxt.enemy_board if e.entity_id == tid and e.card_type == "minion" and not e.dormant), None)
            tgt = f_tgt or e_tgt
            if tgt is None or tgt.immune or (e_tgt is not None and e_tgt.stealth):
                return None
            loc.durability -= 1
            loc.cooldown = 2
            if loc.durability <= 0:
                nxt.friendly_board = [m for m in nxt.friendly_board if m.entity_id != loc.entity_id]
            _, died = _damage_minion(nxt, tgt, 1, friendly=(f_tgt is not None))
            if not died:
                tgt.atk += 2
            _cleanup_deaths(nxt)
            return nxt
        if loc.card_id == "CATA_584" and tid is None:
            loc.durability -= 1
            loc.cooldown = 2
            if loc.durability <= 0:
                nxt.friendly_board = [m for m in nxt.friendly_board if m.entity_id != loc.entity_id]
            # Only the rollout uses a conservative base estimate if both reads are unknown.
            shots = loc.volcano_damage_hint
            if shots is None:
                shots = 6 if nxt.fire_spell_played is True else 3
            _apply_random_enemy_volley(nxt, shots, 1)
            return nxt
        return None

    # Hand plays (minion, location, weapon, spell)
    src_id = action.get("source_entity_id")
    hand_idx = next((i for i, c in enumerate(nxt.hand) if c.entity_id == src_id), None)
    if hand_idx is None:
        return None
    card = nxt.hand[hand_idx]
    if not card.modeled_hand_card or card.cost > nxt.mana:
        return None

    if kind == "play_weapon":
        nxt.hand.pop(hand_idx)
        nxt.mana -= card.cost
        nxt.weapon_card_id = card.card_id
        nxt.weapon_atk = card.atk
        nxt.weapon_durability = max(1, card.durability)
        nxt.weapon_silenced = False
        return nxt

    if kind == "play_location":
        if action.get("placement", {}).get("side", "self") != "self" or nxt.free_slots <= 0:
            return None
        if card.card_id not in ("CORE_REV_990", "CATA_584"):
            return None
        nxt.hand.pop(hand_idx)
        nxt.mana -= card.cost
        card.cooldown = 0
        card.durability = max(1, card.durability)
        nxt.friendly_board.append(card)
        return nxt

    if kind == "play_minion":
        if action.get("placement", {}).get("side", "self") != "self" or nxt.free_slots <= 0:
            return None
        # Hard guard: never overwrite an active Hand Cannon with TIME_034 random weapon
        if card.card_id == "TIME_034" and nxt.weapon_card_id == "CAP_103" and nxt.weapon_durability > 0:
            return None
        nxt.hand.pop(hand_idx)
        nxt.mana -= card.cost
        captains_before = nxt.captain_count()
        if card.is_pirate and captains_before > 0:
            card.atk += captains_before
            card.hp += captains_before
            card.max_hp += captains_before
        if card.card_id == "JAIL_421":
            card.attacks_left = 2 if card.windfury else 1
            card.rush_only = False
        nxt.friendly_board.append(card)

        if card.card_id == "CORE_NEW1_027" and not card.silenced:
            for other in nxt.friendly_board:
                if other.entity_id != card.entity_id and other.card_type == "minion" and other.is_pirate and not other.dormant:
                    other.atk += 1
                    other.hp += 1
                    other.max_hp += 1
        elif card.card_id == "CAP_107":
            if len(nxt.hand) < nxt.max_hand_slots:
                nxt.hand.append(
                    SimEntity(
                        entity_id=nxt.alloc_id(),
                        card_id="CAP_107t",
                        card_type="minion",
                        cost=1,
                        atk=1,
                        hp=1,
                        max_hp=1,
                        durability=0,
                        cooldown=0,
                        attacks_left=0,
                        rush_only=False,
                        is_pirate=True,
                        silenced=False,
                        dormant=False,
                        taunt=False,
                        divine_shield=False,
                        poisonous=False,
                        lifesteal=False,
                        reborn=False,
                        windfury=False,
                        immune=False,
                        stealth=False,
                        elusive=False,
                        frozen=False,
                        spell_power=0,
                    )
                )
        elif card.card_id == "CORE_DRG_024":
            if len(nxt.hand) < nxt.max_hand_slots:
                nxt.unknown_cards_drawn += 1
        elif card.card_id == "CAP_106":
            _summon_pirate_cannoneers(nxt, 2)
        elif card.card_id == "EDR_492":
            for _ in range(min(3, nxt.free_slots)):
                nxt.friendly_board.append(
                    SimEntity(
                        entity_id=nxt.alloc_id(),
                        card_id="EDR_492t",
                        card_type="minion",
                        cost=1,
                        atk=1,
                        hp=1,
                        max_hp=1,
                        durability=0,
                        cooldown=0,
                        attacks_left=1,
                        rush_only=True,
                        is_pirate=False,
                        silenced=False,
                        dormant=False,
                        taunt=False,
                        divine_shield=False,
                        poisonous=False,
                        lifesteal=False,
                        reborn=False,
                        windfury=False,
                        immune=False,
                        stealth=False,
                        elusive=False,
                        frozen=False,
                        spell_power=0,
                    )
                )
        elif card.card_id == "TIME_034":
            nxt.weapon_card_id = "RANDOM_WEAPON"
            nxt.weapon_atk = 3
            nxt.weapon_durability = 3
            nxt.weapon_silenced = False
        return nxt

    if kind == "cast_spell":
        cid = card.card_id
        tid = action.get("target_entity_id")
        sp_bonus = nxt.total_spell_power()
        if card.is_fire_spell:
            nxt.fire_spell_played = True
            for loc in nxt.friendly_board:
                if loc.card_id == "CATA_584" and loc.card_type == "location":
                    loc.volcano_damage_hint = 6

        if cid == "GAME_005":
            if tid is not None:
                return None
            nxt.hand.pop(hand_idx)
            nxt.mana = min(10, nxt.mana + 1)
            return nxt

        if cid in ("CAP_105", "CAP_102"):
            if tid is not None or nxt.free_slots <= 0:
                return None
            draws = 1 if cid == "CAP_105" else 2
            if cid == "CAP_102" and nxt.deck_count < draws:
                return None
            if len(nxt.hand) - 1 + draws > nxt.max_hand_slots:
                return None
            nxt.hand.pop(hand_idx)
            nxt.mana -= card.cost
            _summon_pirate_cannoneers(nxt, 2)
            nxt.unknown_cards_drawn += draws
            if cid == "CAP_102":
                nxt.deck_count = max(0, nxt.deck_count - 2)
            return nxt

        if cid == "CATA_582":
            if tid is not None:
                return None
            nxt.hand.pop(hand_idx)
            nxt.mana -= card.cost
            dmg = card.displayed_damage if card.displayed_damage is not None else (1 + sp_bonus)
            for m in list(nxt.friendly_board):
                if m.card_type == "minion" and not m.dormant:
                    _damage_minion(nxt, m, dmg, friendly=True)
            for e in list(nxt.enemy_board):
                if e.card_type == "minion" and not e.dormant:
                    _damage_minion(nxt, e, dmg, friendly=False)
            _cleanup_deaths(nxt)
            nxt.self_hero_temp_atk += 3
            return nxt

        if cid == "FIR_939":
            if tid is None:
                return None
            dmg = card.displayed_damage if card.displayed_damage is not None else (2 + sp_bonus)
            if tid == nxt.opp_hero_id:
                if nxt.opp_hero_immune:
                    return None
                nxt.hand.pop(hand_idx)
                nxt.mana -= card.cost
                if nxt.opp_secret_count == 0 and not nxt.opp_hero_blocking_effects:
                    _damage_enemy_hero(nxt, dmg)
                else:
                    nxt.expected_random_face_damage += dmg
                if len(nxt.hand) < nxt.max_hand_slots:
                    nxt.unknown_cards_drawn += 1
                return nxt
            e_tgt = next(
                (e for e in nxt.enemy_board if e.entity_id == tid and e.card_type == "minion" and not e.dormant and e.hp > 0),
                None,
            )
            if e_tgt is None or e_tgt.immune or e_tgt.stealth or e_tgt.elusive:
                return None
            nxt.hand.pop(hand_idx)
            nxt.mana -= card.cost
            _damage_minion(nxt, e_tgt, dmg, friendly=False)
            _cleanup_deaths(nxt)
            if len(nxt.hand) < nxt.max_hand_slots:
                nxt.unknown_cards_drawn += 1
            return nxt

        if cid == "CATA_585":
            if tid is None:
                return None
            e_tgt = next(
                (e for e in nxt.enemy_board if e.entity_id == tid and e.card_type == "minion" and not e.dormant and e.hp > 0),
                None,
            )
            if e_tgt is None or e_tgt.hp >= e_tgt.max_hp or e_tgt.immune or e_tgt.stealth or e_tgt.elusive:
                return None
            dmg = card.displayed_damage if card.displayed_damage is not None else (8 + sp_bonus)
            if dmg <= 0:
                return None
            nxt.hand.pop(hand_idx)
            nxt.mana -= card.cost
            excess = 0 if e_tgt.divine_shield else max(0, dmg - e_tgt.hp)
            _damage_minion(nxt, e_tgt, dmg, friendly=False)
            _cleanup_deaths(nxt)
            if excess > 0 and len(nxt.hand) < nxt.max_hand_slots:
                nxt.hand.append(
                    SimEntity(
                        entity_id=nxt.alloc_id(),
                        card_id="CATA_585",
                        card_type="spell",
                        cost=1,
                        atk=0,
                        hp=0,
                        max_hp=0,
                        durability=0,
                        cooldown=0,
                        attacks_left=0,
                        rush_only=False,
                        is_pirate=False,
                        silenced=False,
                        dormant=False,
                        taunt=False,
                        divine_shield=False,
                        poisonous=False,
                        lifesteal=False,
                        reborn=False,
                        windfury=False,
                        immune=False,
                        stealth=False,
                        elusive=False,
                        frozen=False,
                        spell_power=0,
                        displayed_damage=excess,
                        is_fire_spell=card.is_fire_spell,
                    )
                )
            return nxt

    return None


def generate_followup_sim_actions(sim: SimState) -> list[dict[str, Any]]:
    """Generate simulated follow-up actions at depth >= 1 on SimState."""
    if sim.opp_hp <= 0 or sim.self_hp <= 0:
        return []
    actions: list[dict[str, Any]] = []
    seen_hand_plays: set[tuple[str, int, int | None, bool, int | None]] = set()

    for card in sim.hand:
        if not card.modeled_hand_card or card.cost > sim.mana:
            continue
        dedup_key_base = (card.card_id, card.cost, card.displayed_damage, card.is_fire_spell)
        if card.card_type == "minion" and sim.free_slots > 0:
            sig = (*dedup_key_base, None)
            if sig not in seen_hand_plays:
                seen_hand_plays.add(sig)
                actions.append({
                    "kind": "play_minion",
                    "source_entity_id": card.entity_id,
                    "placement": {"mode": "rightmost"},
                })
        elif card.card_type == "weapon":
            sig = (*dedup_key_base, None)
            if sig not in seen_hand_plays:
                seen_hand_plays.add(sig)
                actions.append({"kind": "play_weapon", "source_entity_id": card.entity_id})
        elif card.card_type == "location" and sim.free_slots > 0 and card.card_id in ("CORE_REV_990", "CATA_584"):
            sig = (*dedup_key_base, None)
            if sig not in seen_hand_plays:
                seen_hand_plays.add(sig)
                actions.append({
                    "kind": "play_location",
                    "source_entity_id": card.entity_id,
                    "placement": {"mode": "rightmost"},
                })
        elif card.card_type == "spell":
            if card.card_id in ("GAME_005", "CAP_105", "CAP_102", "CATA_582"):
                sig = (*dedup_key_base, None)
                if sig not in seen_hand_plays:
                    seen_hand_plays.add(sig)
                    actions.append({"kind": "cast_spell", "source_entity_id": card.entity_id, "target_entity_id": None})
            elif card.card_id == "FIR_939":
                targets = [sim.opp_hero_id] if not sim.opp_hero_immune else []
                targets.extend(
                    e.entity_id for e in sim.enemy_board
                    if e.card_type == "minion" and not e.dormant and not e.immune and not e.stealth and not e.elusive and e.hp > 0
                )
                for tid in targets:
                    sig = (*dedup_key_base, tid)
                    if sig not in seen_hand_plays:
                        seen_hand_plays.add(sig)
                        actions.append({"kind": "cast_spell", "source_entity_id": card.entity_id, "target_entity_id": tid})
            elif card.card_id == "CATA_585":
                for e in sim.enemy_board:
                    if e.card_type == "minion" and not e.dormant and e.hp < e.max_hp and not e.immune and not e.stealth and not e.elusive and e.hp > 0:
                        sig = (*dedup_key_base, e.entity_id)
                        if sig not in seen_hand_plays:
                            seen_hand_plays.add(sig)
                            actions.append({"kind": "cast_spell", "source_entity_id": card.entity_id, "target_entity_id": e.entity_id})

    for m in sim.friendly_board:
        if m.card_type == "location" and not m.silenced and m.cooldown == 0 and m.durability > 0:
            if m.card_id == "CATA_584":
                actions.append({"kind": "activate_location", "source_entity_id": m.entity_id, "target_entity_id": None})
            elif m.card_id == "CORE_REV_990":
                for sub in sim.friendly_board:
                    if sub.card_type == "minion" and not sub.dormant and not sub.immune and (sub.hp > 1 or sub.divine_shield):
                        actions.append({"kind": "activate_location", "source_entity_id": m.entity_id, "target_entity_id": sub.entity_id})
                for sub in sim.enemy_board:
                    if sub.card_type == "minion" and not sub.dormant and not sub.immune and not sub.stealth and sub.hp == 1 and not sub.divine_shield:
                        actions.append({"kind": "activate_location", "source_entity_id": m.entity_id, "target_entity_id": sub.entity_id})

    taunts = sim.active_enemy_taunts()
    all_enemy_targets = [
        e for e in sim.enemy_board if e.card_type == "minion" and not e.dormant and not e.immune and not e.stealth and e.hp > 0
    ]

    if sim.self_hero_attacks_left > 0 and not sim.self_hero_frozen and sim.hero_attack_value > 0:
        ignores_taunt = sim.self_hero_id in sim.taunt_ignoring_attackers
        enemy_targets = all_enemy_targets if ignores_taunt or not taunts else taunts
        can_target_face = (ignores_taunt or not taunts) and not sim.opp_hero_immune
        if can_target_face:
            actions.append({"kind": "attack", "source_entity_id": sim.self_hero_id, "target_entity_id": sim.opp_hero_id})
        for e in enemy_targets:
            actions.append({"kind": "attack", "source_entity_id": sim.self_hero_id, "target_entity_id": e.entity_id})

    seen_attacker_sigs: set[tuple[str, int, int, bool, int]] = set()
    for m in sim.friendly_board:
        if m.card_type != "minion" or m.dormant or m.frozen or m.attacks_left <= 0 or m.atk <= 0:
            continue
        ignores_taunt = m.entity_id in sim.taunt_ignoring_attackers
        enemy_targets = all_enemy_targets if ignores_taunt or not taunts else taunts
        can_target_face = (ignores_taunt or not taunts) and not sim.opp_hero_immune
        targets = ([] if (not can_target_face or m.rush_only) else [sim.opp_hero_id]) + [e.entity_id for e in enemy_targets]
        for tid in targets:
            asig = (m.card_id, m.atk, m.hp, m.divine_shield, tid)
            if asig in seen_attacker_sigs:
                continue
            seen_attacker_sigs.add(asig)
            actions.append({"kind": "attack", "source_entity_id": m.entity_id, "target_entity_id": tid})

    if sim.hero_power_usable and sim.hero_power_id is not None and sim.mana >= sim.hero_power_cost:
        actions.append({"kind": "hero_power", "source_entity_id": sim.hero_power_id, "target_entity_id": None})

    return actions


def _minion_value(m: SimEntity, *, friendly: bool) -> float:
    val = 2.2 * m.atk + 1.3 * max(0, m.hp)
    if friendly and not m.silenced:
        val += ENGINE_BOARD_BONUS.get(m.card_id, 0.0)
        if m.is_pirate:
            val += 1.5
    else:
        val += 0.8 * m.atk  # Enemy attack pressure weight
    if m.taunt:
        val += 3.5
    if m.divine_shield:
        val += 3.5 + 0.5 * m.atk
    if m.poisonous:
        val += 4.0
    if m.lifesteal:
        val += 2.5
    if m.reborn:
        val += 3.5
    if m.windfury:
        val += 1.5 * m.atk
    return val


def _unused_face_attack_value(sim: SimState) -> tuple[float, int]:
    if sim.opp_hero_immune:
        return 0.0, 0
    has_taunts = bool(sim.active_enemy_taunts())
    damage = 0.0
    attackers = 0
    if (
        sim.self_hero_attacks_left > 0
        and not sim.self_hero_frozen
        and sim.hero_attack_value > 0
        and (not has_taunts or sim.self_hero_id in sim.taunt_ignoring_attackers)
    ):
        damage += sim.self_hero_attacks_left * sim.hero_attack_value
        attackers += sim.self_hero_attacks_left
        if sim.weapon_card_id == "CAP_103" and sim.weapon_durability > 0 and not sim.weapon_silenced:
            damage += 0.75 * sim.cannoneer_count() * (1 + sim.crowley_count()) * (1 + sim.engineer_count())
    for minion in sim.friendly_board:
        if (
            minion.card_type == "minion"
            and not minion.dormant
            and minion.hp > 0
            and minion.attacks_left > 0
            and not minion.frozen
            and not minion.rush_only
            and minion.atk > 0
            and (not has_taunts or minion.entity_id in sim.taunt_ignoring_attackers)
        ):
            damage += minion.attacks_left * (
                minion.atk + (sim.engineer_count() if minion.is_pirate else 0)
            )
            attackers += minion.attacks_left
    if sim.opp_secret_count > 0 or sim.opp_hero_blocking_effects:
        damage *= 0.55
    return damage, attackers


def evaluate_sim_state(sim: SimState, steps_taken: int = 0) -> float:
    """Evaluate terminal end-of-turn quality of a simulated board state."""
    if sim.self_hp <= 0:
        return -1_000_000.0
    if sim.opp_hp <= 0:
        return 1_000_000.0 - 10.0 * steps_taken

    # End-of-turn Cannoneer volley (each CAP_107t fires (1 + crowley) times for (1 + engineer) damage!)
    eot_cannons = sim.cannoneer_count()
    eot_shots = eot_cannons * (1 + sim.crowley_count())
    eot_dmg_per_shot = 1 + sim.engineer_count()
    sim_eot = sim.clone()
    if eot_shots > 0:
        _apply_random_enemy_volley(sim_eot, eot_shots, eot_dmg_per_shot)
        if sim_eot.opp_hp <= 0:
            return 950_000.0 - 10.0 * steps_taken

    enemy_minions = [e for e in sim_eot.enemy_board if e.card_type == "minion" and not e.dormant and e.hp > 0]
    enemy_attack_sum = sum(e.atk * (2 if e.windfury else 1) for e in enemy_minions if not e.frozen)
    my_life = sim_eot.self_hp + sim_eot.self_armor
    friendly_taunt_hp = sum(
        m.hp + (3 if m.divine_shield else 0)
        for m in sim_eot.friendly_board
        if m.card_type == "minion" and not m.dormant and m.taunt and m.hp > 0
    )
    in_danger = enemy_attack_sum >= max(1, my_life - friendly_taunt_hp)

    score = 0.0
    if in_danger:
        score -= 180.0 + 18.0 * (enemy_attack_sum - (my_life + friendly_taunt_hp))

    # Friendly board value (minions + active locations)
    for m in sim_eot.friendly_board:
        if m.card_type == "minion" and not m.dormant and m.hp > 0:
            score += _minion_value(m, friendly=True)
        elif m.card_type == "location" and m.durability > 0 and not m.silenced:
            loc_unit = 5.5 if m.card_id == "CATA_584" else 4.5
            score += loc_unit * m.durability - (1.0 if m.cooldown > 0 else 0.0)

    # Enemy board threat penalty
    danger_mult = 2.1 if in_danger else 1.25
    for e in enemy_minions:
        score -= danger_mult * _minion_value(e, friendly=False)

    # Keep pressure continuous and strictly monotonic across urgency thresholds.
    opp_eff_life = max(0.0, (sim_eot.opp_hp + sim_eot.opp_armor) - 0.85 * sim_eot.expected_random_face_damage)
    score -= 1.9 * opp_eff_life
    score += 0.7 * max(0.0, 20.0 - opp_eff_life)
    score += 1.0 * max(0.0, 12.0 - opp_eff_life)
    score += 1.4 * sim_eot.expected_random_board_damage
    if not sim_eot.opp_hero_divine_shield:
        score += 1.5

    # Self life, weapon durability, hand & card advantage
    life_weight = 3.2 if my_life <= 12 or in_danger else 1.1
    score += life_weight * my_life

    if sim_eot.weapon_durability > 0:
        if sim_eot.weapon_card_id == "CAP_103":
            score += 3.0 * sim_eot.weapon_durability + 1.25 * sim_eot.weapon_atk
        else:
            score += 2.2 * sim_eot.weapon_atk * min(2, sim_eot.weapon_durability)

    # Hand retention & generated resources (e.g., bounced CATA_585 Torch, drawn/discovered cards)
    for c in sim_eot.hand:
        if c.card_id == "CATA_585":
            score += 4.5 + 0.5 * (c.displayed_damage or 8)
        elif c.card_id == "GAME_005":
            score += 3.5  # Preserve Coin unless spending it yielded real board/lethal gain
        else:
            score += 4.2
    score += 5.5 * sim_eot.unknown_cards_drawn

    # Deck Tuskpiercer pull bonus if 4 friendly characters took damage while Tuskpiercer could still be in deck
    if sim_eot.friendly_damaged_count >= 4 and not sim_eot.tuskpiercer_pulled and sim_eot.tuskpiercer_possible_in_deck and sim_eot.free_slots > 0:
        score += 11.0

    unused_face_damage, unused_face_attackers = _unused_face_attack_value(sim)
    score -= 1.5 * unused_face_damage + 2.0 * unused_face_attackers
    score -= 0.05 * steps_taken
    return score


@dataclass(frozen=True)
class _BeamNode:
    sim: SimState
    root_candidate_id: str
    root_action: dict[str, Any]
    steps: int
    score: float
    trace: tuple[str, ...]


def _short_action_tag(action: dict[str, Any], entities: dict[int, dict[str, Any]]) -> str:
    k = action["kind"]
    src_id = action.get("source_entity_id")
    cid = (entities.get(src_id) or {}).get("card_id", str(src_id)) if src_id is not None else ""
    tid = action.get("target_entity_id")
    if tid is not None:
        return f"{k}({cid}->{tid})"
    return f"{k}({cid})" if cid else k


class WarriorBeamPolicy(sp.PolicyBackend):
    """Cannon Warrior same-turn Beam Search policy with deterministic seeded RNG fallback."""

    def __init__(
        self,
        *,
        seed: int | None = None,
        beam_width: int = 16,
        max_depth: int = 10,
    ) -> None:
        p.require(type(beam_width) is int and 1 <= beam_width <= 64, "INVALID_REQUEST", "beam_width must be in 1..64.")
        p.require(type(max_depth) is int and 1 <= max_depth <= 20, "INVALID_REQUEST", "max_depth must be in 1..20.")
        self.configured_seed = seed
        self.actual_seed = seed if seed is not None else secrets.randbits(63)
        self.beam_width = beam_width
        self.max_depth = max_depth

    def descriptor(self) -> sp.PolicyDescriptor:
        digest = hashlib.sha256()
        digest.update(Path(__file__).read_bytes())
        digest.update(Path(policy_deck_binding.__file__).read_bytes())
        digest.update(Path(game_observation.__file__).read_bytes())
        cfg: dict[str, Any] = {"beam_width": self.beam_width, "max_depth": self.max_depth}
        if self.configured_seed is not None:
            cfg["seed"] = self.configured_seed
        return sp.PolicyDescriptor(
            name="warrior_beam",
            version=VERSION,
            backend_kind="rules",
            artifact_sha256=digest.hexdigest(),
            config=policy_deck_binding.cannon_warrior_config(cfg),
        )

    def _rng_for(self, policy_input: sp.PolicyInput) -> random.Random:
        ctx = policy_input.context
        material = f"{self.actual_seed}:{ctx.get('match_id')}:{policy_input.decision_seq}:{ctx.get('decision_fingerprint')}"
        seed_int = int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big")
        return random.Random(seed_int)

    def _random_fallback(
        self,
        policy_input: sp.PolicyInput,
        candidates: list[dict[str, Any]],
        *,
        tag: str,
    ) -> sp.PolicyDecision:
        non_pass = [row for row in candidates if row["action"]["kind"] != "end_turn"]
        pool = non_pass if non_pass else candidates
        # Sort canonically before sampling so choice depends solely on semantic actions + seed, never input list order
        ordered = sorted(pool, key=lambda row: p.canonical(row["action"]))
        rng = self._rng_for(policy_input)
        chosen = ordered[rng.randrange(len(ordered))]
        return sp.PolicyDecision.act(
            chosen["candidate_id"],
            reason=f"{VERSION}: random_fallback({tag}) over {len(ordered)} candidates -> {chosen['action']['kind']}",
            metadata={
                "generator_kind": "seeded_random",
                "route": tag,
                "candidate_count": len(ordered),
                "selected_action_kind": chosen["action"]["kind"],
            },
        )

    def _decide_mulligan(self, observation: dict[str, Any], legal_actions: list[dict[str, Any]]) -> sp.PolicyDecision:
        entities = {e["entity_id"]: e for e in observation["entities"]}
        choice = observation.get("choice") or {}
        cand_ids = list(choice.get("candidate_entity_ids") or ())

        best_row = None
        best_key = None
        best_score = -10**9

        for row in legal_actions:
            act = row["action"]
            if act["kind"] != "mulligan":
                continue
            replaced = set(act.get("replace_entity_ids") or ())
            kept = [entities[eid] for eid in cand_ids if eid not in replaced and eid in entities]
            score = 0
            seen_cards: set[str] = set()
            kept_cids = {c["card_id"] for c in kept}
            has_one_drop_pirate = any(c["card_id"] in ("CAP_107", "CORE_DRG_024") for c in kept)
            has_early_minion = any(
                c["card_type"] == "minion" and (c["attributes"].get("cost") or 99) <= 2 and (c["attributes"].get("health") or 0) >= 2
                for c in kept
            )

            for card in kept:
                cid = card["card_id"]
                cost = card["attributes"].get("cost")
                if type(cost) is not int:
                    cost = 5
                base = MULLIGAN_BASE_KEEP.get(cid, 8 if cost == 1 else 4 if cost == 2 else -4 if cost == 3 else -18)
                if cid in seen_cards:
                    # Second 1-drop Pirate is still fine, duplicate weapons/3-drops/locations are clunky
                    score += 6 if cid in ("CAP_107", "CORE_DRG_024") else -16
                else:
                    score += base
                seen_cards.add(cid)

            if has_one_drop_pirate and "CORE_NEW1_027" in kept_cids:
                score += 13
            if has_early_minion and "CORE_REV_990" in kept_cids:
                score += 6
            if ("CAP_107" in kept_cids or "CAP_105" in kept_cids) and "CAP_103" in kept_cids:
                score += 7

            costs = {c["attributes"].get("cost") for c in kept}
            if 1 in costs and 2 in costs:
                score += 8
                if 3 in costs:
                    score += 5

            tie = p.canonical(act)
            key = (score, -len(replaced), tie)
            if best_key is None or key > best_key:
                best_key = key
                best_row = row
                best_score = score

        assert best_row is not None
        rep = best_row["action"].get("replace_entity_ids") or []
        return sp.PolicyDecision.act(
            best_row["candidate_id"],
            reason=f"{VERSION}: mulligan score={best_score} replace={rep}",
            metadata={
                "generator_kind": "deterministic_rule",
                "route": "mulligan_heuristic",
                "score": best_score,
                "replace_entity_ids": rep,
            },
        )

    def _decide_target_phase(
        self,
        policy_input: sp.PolicyInput,
        observation: dict[str, Any],
        catalog: dict[str, Any],
    ) -> sp.PolicyDecision:
        entities = {e["entity_id"]: e for e in observation["entities"]}
        cat_map = {c["card_id"]: c for c in catalog.get("cards", [])}
        legal = policy_input.legal_actions
        first_src_id = legal[0]["action"].get("source_entity_id")
        src_ent = entities.get(first_src_id) if first_src_id is not None else None
        src_cid = src_ent["card_id"] if src_ent else None

        # Known modeled target selection (e.g., two-phase CORE_REV_990 or FIR_939)
        if src_cid in ("CORE_REV_990", "FIR_939", "CATA_585"):
            best_row = None
            best_score = -10**9
            for row in legal:
                tid = row["action"].get("target_entity_id")
                tgt = entities.get(tid) if tid is not None else None
                if tgt is None:
                    continue
                t_sim = _build_sim_entity(tgt, cat_map)
                val: float | None = None
                if src_cid == "CORE_REV_990":
                    if tgt["controller"] == "opponent" and t_sim.hp == 1 and not t_sim.divine_shield and not t_sim.immune:
                        val = 20.0 + _minion_value(t_sim, friendly=False)
                    elif tgt["controller"] == "self" and (t_sim.hp > 1 or t_sim.divine_shield):
                        val = 10.0 + (8.0 if t_sim.attacks_left > 0 else 0.0)
                elif src_cid in ("FIR_939", "CATA_585") and tgt["controller"] == "opponent":
                    dmg = 2 if src_cid == "FIR_939" else (_displayed_number(src_ent, "CATA_585", 8) or 8)
                    if tgt["zone"] == "hero":
                        val = 1_000_000.0 if (t_sim.hp + (tgt["attributes"].get("armor") or 0) <= dmg and not t_sim.immune) else 8.0 + 2.0 * dmg
                    elif t_sim.hp <= dmg and not t_sim.divine_shield:
                        val = 15.0 + 2.0 * _minion_value(t_sim, friendly=False)
                    else:
                        val = 5.0 + min(dmg, t_sim.hp)
                if val is not None and val > best_score:
                    best_score = val
                    best_row = row
            if best_row is not None:
                return sp.PolicyDecision.act(
                    best_row["candidate_id"],
                    reason=f"{VERSION}: modeled_target({src_cid}) score={best_score:.1f}",
                    metadata={
                        "generator_kind": "deterministic_rule",
                        "route": "modeled_target",
                        "source_card_id": src_cid,
                        "score": best_score,
                    },
                )

        # Unknown battlecry/spell target: if text looks like damage/destroy and opponent targets exist, sample among enemy targets
        text = ((src_ent or {}).get("effective_text") or (cat_map.get(src_cid or "", {}) or {}).get("text") or "")
        if _DAMAGE_HINT_RE.search(text):
            enemy_rows = [
                row for row in legal
                if (entities.get(row["action"].get("target_entity_id")) or {}).get("controller") == "opponent"
            ]
            if enemy_rows:
                return self._random_fallback(policy_input, enemy_rows, tag=f"target_damage:{src_cid or 'unknown'}")

        return self._random_fallback(policy_input, legal, tag=f"target:{src_cid or 'unknown'}")

    def _decide_main_action(
        self,
        policy_input: sp.PolicyInput,
        observation: dict[str, Any],
        catalog: dict[str, Any],
    ) -> sp.PolicyDecision:
        entities = {e["entity_id"]: e for e in observation["entities"]}
        legal = policy_input.legal_actions
        root_sim = build_initial_sim_state(observation, catalog, legal)
        pass_score = evaluate_sim_state(root_sim, steps_taken=0)

        # Canonical-sort root legal actions so Beam Search is 100% independent of incoming candidate list order.
        sorted_legal = sorted(legal, key=lambda r: p.canonical(r["action"]))

        # Prune redundant non-rightmost placement duplicates at root unless no rightmost option exists for that source.
        rightmost_sources = {
            row["action"]["source_entity_id"]
            for row in sorted_legal
            if row["action"]["kind"] in ("play_minion", "play_location")
            and row["action"]["placement"].get("side", "self") == "self"
            and row["action"]["placement"].get("mode") == "rightmost"
        }

        initial_beam: list[_BeamNode] = []
        unmodeled_rows: list[dict[str, Any]] = []
        end_turn_row: dict[str, Any] | None = None

        for row in sorted_legal:
            act = row["action"]
            kind = act["kind"]
            if kind == "end_turn":
                end_turn_row = row
                continue
            if kind in ("play_minion", "play_location"):
                pl = act["placement"]
                if pl.get("side", "self") == "opponent":
                    continue
                if pl.get("mode") != "rightmost" and act["source_entity_id"] in rightmost_sources:
                    continue
            nxt = step_sim_state(root_sim, act)
            if nxt is None:
                # Only treat genuinely unknown cards/mechanics as unmodeled fallback candidates,
                # never known deck plays that were intentionally pruned (e.g., wasted Coin or overwriting CAP_103).
                src_ent = entities.get(act.get("source_entity_id")) if act.get("source_entity_id") is not None else None
                src_cid = (src_ent or {}).get("card_id")
                if src_cid not in KNOWN_DECK_CARDS or kind in ("trade", "forge", "play_hero", "activate_ability"):
                    unmodeled_rows.append(row)
                continue
            sc = evaluate_sim_state(nxt, steps_taken=1)
            tag = _short_action_tag(act, entities)
            initial_beam.append(
                _BeamNode(
                    sim=nxt,
                    root_candidate_id=row["candidate_id"],
                    root_action=act,
                    steps=1,
                    score=sc,
                    trace=(tag,),
                )
            )

        best_finished: _BeamNode | None = None
        seen_sigs: dict[tuple[Any, ...], float] = {}

        def _consider_finished(node: _BeamNode) -> None:
            nonlocal best_finished
            if best_finished is None or (node.score, -node.steps, p.canonical(node.root_action)) > (
                best_finished.score,
                -best_finished.steps,
                p.canonical(best_finished.root_action),
            ):
                best_finished = node

        initial_beam.sort(key=lambda n: (-n.score, p.canonical(n.root_action)))
        beam: list[_BeamNode] = []
        for node in initial_beam:
            _consider_finished(node)
            sig = node.sim.dedup_signature()
            if seen_sigs.get(sig, -10**12) < node.score:
                seen_sigs[sig] = node.score
                beam.append(node)
                if len(beam) >= self.beam_width:
                    break

        for _depth in range(1, self.max_depth):
            if not beam or (best_finished is not None and best_finished.score >= 999_000.0):
                break
            next_candidates: list[_BeamNode] = []
            for node in beam:
                if node.sim.opp_hp <= 0 or node.sim.self_hp <= 0:
                    continue
                for follow_act in generate_followup_sim_actions(node.sim):
                    nxt_sim = step_sim_state(node.sim, follow_act)
                    if nxt_sim is None:
                        continue
                    sc = evaluate_sim_state(nxt_sim, steps_taken=node.steps + 1)
                    child = _BeamNode(
                        sim=nxt_sim,
                        root_candidate_id=node.root_candidate_id,
                        root_action=node.root_action,
                        steps=node.steps + 1,
                        score=sc,
                        trace=(*node.trace, follow_act["kind"]),
                    )
                    _consider_finished(child)
                    sig = nxt_sim.dedup_signature()
                    if seen_sigs.get(sig, -10**12) < sc:
                        seen_sigs[sig] = sc
                        next_candidates.append(child)
            if not next_candidates:
                break
            next_candidates.sort(key=lambda n: (-n.score, n.steps, p.canonical(n.root_action)))
            beam = next_candidates[: self.beam_width]

        if best_finished is not None and (best_finished.score > pass_score + 0.15 or end_turn_row is None):
            plan_str = " -> ".join(best_finished.trace[:5])
            return sp.PolicyDecision.act(
                best_finished.root_candidate_id,
                reason=f"{VERSION}: beam_best={best_finished.score:.1f} (pass={pass_score:.1f}) plan=[{plan_str}]",
                metadata={
                    "generator_kind": "beam_search",
                    "route": "modeled_main_action",
                    "beam_width": self.beam_width,
                    "max_depth": self.max_depth,
                    "score": best_finished.score,
                    "pass_score": pass_score,
                    "steps": best_finished.steps,
                    "plan": list(best_finished.trace),
                },
            )

        # If no modeled play improves on end_turn, play any unmodeled derived card/ability via seeded random fallback!
        if unmodeled_rows:
            cat_map = {c["card_id"]: c for c in catalog.get("cards", [])}
            safe_unmodeled = []
            for row in unmodeled_rows:
                act = row["action"]
                tid = act.get("target_entity_id")
                src_ent = entities.get(act.get("source_entity_id")) if act.get("source_entity_id") is not None else None
                txt = ((src_ent or {}).get("effective_text") or (cat_map.get((src_ent or {}).get("card_id", ""), {}) or {}).get("text") or "")
                if tid is not None and _DAMAGE_HINT_RE.search(txt):
                    if (entities.get(tid) or {}).get("controller") != "opponent":
                        continue
                safe_unmodeled.append(row)
            if safe_unmodeled:
                return self._random_fallback(policy_input, safe_unmodeled, tag="unmodeled_main_action")

        if end_turn_row is not None:
            return sp.PolicyDecision.act(
                end_turn_row["candidate_id"],
                reason=f"{VERSION}: end_turn pass_score={pass_score:.1f}",
                metadata={
                    "generator_kind": "deterministic_rule",
                    "route": "end_turn",
                    "pass_score": pass_score,
                },
            )
        return self._random_fallback(policy_input, legal, tag="main_action_emergency")

    def decide(self, policy_input: sp.PolicyInput) -> sp.PolicyDecision:
        state = policy_input.state
        legal = policy_input.legal_actions
        p.require(len(legal) >= 1, "UNSUPPORTED_ACTION", "No legal_actions offered in decision request.")

        if state["kind"] != "traditional":
            return self._random_fallback(policy_input, legal, tag=f"non_traditional:{state['kind']}")

        obs = state["observation"]
        catalog = state["card_catalog"]
        phase = obs["phase"]

        if phase == "mulligan":
            return self._decide_mulligan(obs, legal)
        if phase == "main_action":
            return self._decide_main_action(policy_input, obs, catalog)
        if phase == "target":
            return self._decide_target_phase(policy_input, obs, catalog)

        # Phase == "choice" (Discover, Dark Gift, multi-select, Rewind) or "option" (Choose-One / Titan suboptions)
        if phase == "choice":
            choice = obs.get("choice") or {}
            chosen_ids = choice.get("chosen_entity_ids") or []
            max_sel = choice.get("max_selections")
            if type(max_sel) is int and len(chosen_ids) >= max_sel:
                confirms = [row for row in legal if row["action"]["kind"] == "confirm"]
                if confirms:
                    return self._random_fallback(policy_input, confirms, tag="choice_confirm_full")
        return self._random_fallback(policy_input, legal, tag=f"phase:{phase}")
