"""Fixed-slot classification model wrapper and RandomPolicy for policy_service.

Pipeline hidden behind PolicyBackend:
  1. Encode v2 GameSnapshot into fixed-shape global + entity-slot features and a
     678-dim bijective action_mask (with slot_idx -> candidate lookup).
  2. Run SlotLogitModel.infer_logits(encoded) -> 678 raw logits
     (RandomLogitModel samples random logits; TorchModuleRunner wraps a PyTorch nn.Module).
  3. Apply action_mask (-inf on illegal slots), compute Masked Softmax, pick argmax slot.
  4. Map winning slot back to exact v2 candidate_id and return PolicyDecision.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random
import re
import secrets
from typing import Any, Sequence

from .. import policy_api as sp, decision_protocol_v1 as p

VERSION = "random-slot-v1"

# Physical board/hand/choice capacity constants
MAX_HAND_SLOTS = 12
MAX_BOARD_SLOTS = 7
MAX_PLACEMENT_SLOTS = 8  # insertion positions 0..7 (before_entity[0..6] or rightmost)
NUM_CHAR_TARGETS = 16    # 0: self_hero, 1..7: self_board[0..6], 8: opp_hero, 9..15: opp_board[0..6]
MAX_MULLIGAN_CARDS = 5
NUM_MULLIGAN_MASKS = 1 << MAX_MULLIGAN_CARDS  # 32 subset bitmasks
MAX_CHOICE_SLOTS = 32
MAX_SECRET_SLOTS = 5
NUM_OTHER_ABILITY_SLOTS = 3 + MAX_SECRET_SLOTS               # 8: self_hero, self_weapon, self_power, self_secret[0..4]
NUM_NONCHAR_TARGETS = 4 + MAX_HAND_SLOTS + MAX_SECRET_SLOTS  # 21: self_wep, opp_wep, self_pwr, opp_pwr, self_hand[0..11], self_secret[0..4]

# Fixed 64-entity token layout (Entity-Transformer style)
ENTITY_SLOT_SELF_HERO = 0
ENTITY_SLOT_SELF_POWER = 1
ENTITY_SLOT_SELF_WEAPON = 2
ENTITY_SLOT_OPP_HERO = 3
ENTITY_SLOT_OPP_POWER = 4
ENTITY_SLOT_OPP_WEAPON = 5
ENTITY_SLOT_HAND_BASE = 6                                   # 6..17  (12)
ENTITY_SLOT_SELF_BOARD_BASE = ENTITY_SLOT_HAND_BASE + MAX_HAND_SLOTS       # 18..24 (7)
ENTITY_SLOT_OPP_BOARD_BASE = ENTITY_SLOT_SELF_BOARD_BASE + MAX_BOARD_SLOTS # 25..31 (7)
ENTITY_SLOT_CHOICE_BASE = ENTITY_SLOT_OPP_BOARD_BASE + MAX_BOARD_SLOTS     # 32..63 (32)
NUM_ENTITY_SLOTS = ENTITY_SLOT_CHOICE_BASE + MAX_CHOICE_SLOTS              # 64

# Fixed flat discrete action-slot layout (0..677 legacy slots preserved; 678..780 universal extensions)
SLOT_END_TURN = 0
SLOT_CONFIRM = 1
SLOT_HERO_POWER_UNTARGETED = 2
SLOT_HERO_POWER_TARGETED_BASE = 3                                                    # 3..18   (16)
SLOT_PLAY_HAND_UNTARGETED_BASE = SLOT_HERO_POWER_TARGETED_BASE + NUM_CHAR_TARGETS    # 19..30  (12)
SLOT_PLAY_HAND_TARGETED_BASE = SLOT_PLAY_HAND_UNTARGETED_BASE + MAX_HAND_SLOTS       # 31..222 (192 = 12*16)
SLOT_PLAY_SELF_BOARD_BASE = SLOT_PLAY_HAND_TARGETED_BASE + MAX_HAND_SLOTS * NUM_CHAR_TARGETS  # 223..318 (96 = 12*8)
SLOT_PLAY_OPP_BOARD_BASE = SLOT_PLAY_SELF_BOARD_BASE + MAX_HAND_SLOTS * MAX_PLACEMENT_SLOTS   # 319..414 (96 = 12*8)
SLOT_ACTIVATE_LOC_UNTARGETED_BASE = SLOT_PLAY_OPP_BOARD_BASE + MAX_HAND_SLOTS * MAX_PLACEMENT_SLOTS  # 415..421 (7)
SLOT_ACTIVATE_LOC_TARGETED_BASE = SLOT_ACTIVATE_LOC_UNTARGETED_BASE + MAX_BOARD_SLOTS  # 422..533 (112 = 7*16)
SLOT_ATTACK_BASE = SLOT_ACTIVATE_LOC_TARGETED_BASE + MAX_BOARD_SLOTS * NUM_CHAR_TARGETS  # 534..597 (64 = 8*8)
SLOT_MULLIGAN_MASK_BASE = SLOT_ATTACK_BASE + 8 * 8                                   # 598..629 (32)
SLOT_CHOOSE_BASE = SLOT_MULLIGAN_MASK_BASE + NUM_MULLIGAN_MASKS                      # 630..661 (32)
SLOT_SELECT_TARGET_BASE = SLOT_CHOOSE_BASE + MAX_CHOICE_SLOTS                        # 662..677 (16)
SLOT_PLAY_HERO_BASE = SLOT_SELECT_TARGET_BASE + NUM_CHAR_TARGETS                     # 678..689 (12)
SLOT_TRADE_HAND_BASE = SLOT_PLAY_HERO_BASE + MAX_HAND_SLOTS                          # 690..701 (12)
SLOT_FORGE_HAND_BASE = SLOT_TRADE_HAND_BASE + MAX_HAND_SLOTS                         # 702..713 (12)
SLOT_PREPARE_HAND_BASE = SLOT_FORGE_HAND_BASE + MAX_HAND_SLOTS                       # 714..725 (12)
SLOT_ACTIVATE_HAND_ABILITY_BASE = SLOT_PREPARE_HAND_BASE + MAX_HAND_SLOTS            # 726..737 (12)
SLOT_ACTIVATE_BOARD_ABILITY_BASE = SLOT_ACTIVATE_HAND_ABILITY_BASE + MAX_HAND_SLOTS  # 738..751 (14 = 2*7)
SLOT_ACTIVATE_OTHER_ABILITY_BASE = SLOT_ACTIVATE_BOARD_ABILITY_BASE + 2 * MAX_BOARD_SLOTS  # 752..759 (8)
SLOT_SELECT_NONCHAR_TARGET_BASE = SLOT_ACTIVATE_OTHER_ABILITY_BASE + NUM_OTHER_ABILITY_SLOTS  # 760..780 (21)
ACTION_SPACE_SIZE = SLOT_SELECT_NONCHAR_TARGET_BASE + NUM_NONCHAR_TARGETS            # 781

PHASES = ("mulligan", "main_action", "choice", "target", "option")
CARD_TYPES = ("hero", "hero_power", "minion", "spell", "weapon", "location", "other")
TRACKED_KEYWORDS = (
    "taunt", "divine_shield", "rush", "charge", "windfury", "poisonous", "lifesteal",
    "stealth", "elusive", "immune", "frozen", "reborn", "deathrattle", "battlecry",
)

GLOBAL_FEATURE_NAMES = (
    "turn",
    "phase_mulligan", "phase_main_action", "phase_choice", "phase_target", "phase_option",
    "self_mana_available", "self_mana_max", "self_mana_used", "self_temporary_mana",
    "self_overload_locked", "self_overload_next_turn",
    "self_hand_count", "self_board_count", "self_deck_count", "self_secret_count", "self_fatigue",
    "opp_mana_max", "opp_hand_count", "opp_board_count", "opp_deck_count", "opp_secret_count", "opp_fatigue",
)
GLOBAL_DIM = len(GLOBAL_FEATURE_NAMES)

ENTITY_FEATURE_NAMES = (
    "present",
    "ctrl_self", "ctrl_opponent",
    *(f"type_{t}" for t in CARD_TYPES),
    "cost", "attack", "health", "max_health", "armor", "durability", "attacks_remaining", "charges",
    "exhausted", "silenced", "dormant", "chosen_in_choice", "location_cooldown",
    *(f"kw_{kw}" for kw in TRACKED_KEYWORDS),
)
ENTITY_DIM = len(ENTITY_FEATURE_NAMES)

_SUB_OPTION_RE = re.compile(r"^sub-(\d+)$")


@dataclass(frozen=True)
class EncodedState:
    """Model-ready fixed-dimension representation of one v2 decision snapshot."""

    global_features: tuple[float, ...]
    entity_features: tuple[tuple[float, ...], ...]
    entity_mask: tuple[bool, ...]
    entity_meta: tuple[dict[str, Any] | None, ...]
    action_mask: tuple[bool, ...]
    slot_to_candidate: dict[int, dict[str, Any]]


@dataclass(frozen=True)
class MaskedSelection:
    """Result of applying Masked Softmax + Argmax over the fixed action-slot vector."""

    slot_index: int
    logit: float
    probability: float
    probabilities: tuple[float, ...]


def _num(val: int | float | None) -> float:
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else 0.0


def _flag(val: bool | None) -> float:
    return 1.0 if val is True else 0.0


def _encode_entity_row(entity: dict[str, Any] | None, *, is_chosen: bool = False) -> tuple[tuple[float, ...], dict[str, Any] | None]:
    if entity is None:
        return (0.0,) * ENTITY_DIM, None
    attrs = entity["attributes"]
    ctype = entity["card_type"] if entity["card_type"] in CARD_TYPES else "other"
    kws = set(entity.get("keywords") or ())
    counters = entity.get("counters") or {}
    vec = (
        1.0,
        1.0 if entity["controller"] == "self" else 0.0,
        1.0 if entity["controller"] == "opponent" else 0.0,
        *(1.0 if ctype == t else 0.0 for t in CARD_TYPES),
        _num(attrs.get("cost")),
        _num(attrs.get("attack")),
        _num(attrs.get("health")),
        _num(attrs.get("max_health")),
        _num(attrs.get("armor")),
        _num(attrs.get("durability")),
        _num(attrs.get("attacks_remaining")),
        _num(attrs.get("charges")),
        _flag(attrs.get("exhausted")),
        _flag(attrs.get("silenced")),
        _flag(attrs.get("dormant")),
        1.0 if is_chosen else 0.0,
        _num(counters.get("location_cooldown")),
        *(1.0 if kw in kws else 0.0 for kw in TRACKED_KEYWORDS),
    )
    assert len(vec) == ENTITY_DIM
    meta = {
        "entity_id": entity["entity_id"],
        "card_id": entity["card_id"],
        "effective_name": entity.get("effective_name"),
        "effective_text": entity.get("effective_text"),
    }
    return vec, meta


def _char_target_slot(observation: dict[str, Any], target_entity_id: int) -> int:
    if target_entity_id == observation["self"]["hero_entity_id"]:
        return 0
    self_board = observation["self"]["board_entity_ids"]
    if target_entity_id in self_board:
        idx = self_board.index(target_entity_id)
        p.require(0 <= idx < MAX_BOARD_SLOTS, "UNSUPPORTED_ACTION", "Friendly board target index exceeds slot layout.")
        return 1 + idx
    if target_entity_id == observation["opponent"]["hero_entity_id"]:
        return 8
    opp_board = observation["opponent"]["board_entity_ids"]
    if target_entity_id in opp_board:
        idx = opp_board.index(target_entity_id)
        p.require(0 <= idx < MAX_BOARD_SLOTS, "UNSUPPORTED_ACTION", "Opponent board target index exceeds slot layout.")
        return 9 + idx
    raise p.DecisionError("UNSUPPORTED_ACTION", f"Target entity {target_entity_id} is not in the 16 character target slots.")


def encode_action_slot(observation: dict[str, Any], action: dict[str, Any]) -> int:
    """Deterministically map a single v2 GameAction to its unique slot in 0..ACTION_SPACE_SIZE-1."""
    kind = action["kind"]
    self_hand = observation["self"]["hand_entity_ids"]
    self_board = observation["self"]["board_entity_ids"]
    opp_board = observation["opponent"]["board_entity_ids"]

    if kind == "end_turn":
        return SLOT_END_TURN
    if kind == "confirm":
        return SLOT_CONFIRM
    if kind == "hero_power":
        powers = observation["self"]["hero_power_entity_ids"]
        p.require(
            len(powers) <= 1 and action["source_entity_id"] in powers,
            "UNSUPPORTED_ACTION",
            "Hero power source does not fit single hero-power slot.",
        )
        target_id = action.get("target_entity_id")
        if target_id is None:
            return SLOT_HERO_POWER_UNTARGETED
        return SLOT_HERO_POWER_TARGETED_BASE + _char_target_slot(observation, target_id)

    if kind in ("play_weapon", "cast_spell"):
        src = action["source_entity_id"]
        p.require(src in self_hand, "UNSUPPORTED_ACTION", f"{kind} source {src} is not in friendly hand.")
        h_idx = self_hand.index(src)
        p.require(0 <= h_idx < MAX_HAND_SLOTS, "UNSUPPORTED_ACTION", "Hand index exceeds MAX_HAND_SLOTS.")
        target_id = action.get("target_entity_id") if kind == "cast_spell" else None
        if target_id is None:
            return SLOT_PLAY_HAND_UNTARGETED_BASE + h_idx
        t_idx = _char_target_slot(observation, target_id)
        return SLOT_PLAY_HAND_TARGETED_BASE + h_idx * NUM_CHAR_TARGETS + t_idx

    if kind in ("play_minion", "play_location"):
        p.require(action.get("target_entity_id") is None, "UNSUPPORTED_ACTION", "Direct targeted placement is unmapped; use target phase.")
        src = action["source_entity_id"]
        p.require(src in self_hand, "UNSUPPORTED_ACTION", f"{kind} source {src} is not in friendly hand.")
        h_idx = self_hand.index(src)
        p.require(0 <= h_idx < MAX_HAND_SLOTS, "UNSUPPORTED_ACTION", "Hand index exceeds MAX_HAND_SLOTS.")
        placement = action["placement"]
        side = placement.get("side", "self")
        board_ids = self_board if side == "self" else opp_board
        if placement["mode"] == "rightmost":
            pos = len(board_ids)
        elif placement["mode"] == "before_entity":
            anchor = placement["entity_id"]
            p.require(anchor in board_ids, "UNSUPPORTED_ACTION", "Placement anchor entity is not on target board.")
            pos = board_ids.index(anchor)
        else:
            raise p.DecisionError("UNSUPPORTED_ACTION", f"Unsupported placement mode: {placement['mode']}")
        p.require(0 <= pos < MAX_PLACEMENT_SLOTS, "UNSUPPORTED_ACTION", "Placement position exceeds MAX_PLACEMENT_SLOTS.")
        base = SLOT_PLAY_SELF_BOARD_BASE if side == "self" else SLOT_PLAY_OPP_BOARD_BASE
        return base + h_idx * MAX_PLACEMENT_SLOTS + pos

    if kind == "activate_location":
        src = action["source_entity_id"]
        p.require(src in self_board, "UNSUPPORTED_ACTION", "Location source is not on friendly board.")
        b_idx = self_board.index(src)
        p.require(0 <= b_idx < MAX_BOARD_SLOTS, "UNSUPPORTED_ACTION", "Location board index exceeds MAX_BOARD_SLOTS.")
        target_id = action.get("target_entity_id")
        if target_id is None:
            return SLOT_ACTIVATE_LOC_UNTARGETED_BASE + b_idx
        t_idx = _char_target_slot(observation, target_id)
        return SLOT_ACTIVATE_LOC_TARGETED_BASE + b_idx * NUM_CHAR_TARGETS + t_idx

    if kind == "attack":
        src = action["source_entity_id"]
        dst = action["target_entity_id"]
        if src == observation["self"]["hero_entity_id"]:
            a_idx = 0
        elif src in self_board:
            b_idx = self_board.index(src)
            p.require(0 <= b_idx < MAX_BOARD_SLOTS, "UNSUPPORTED_ACTION", "Attacker board index exceeds MAX_BOARD_SLOTS.")
            a_idx = 1 + b_idx
        else:
            raise p.DecisionError("UNSUPPORTED_ACTION", f"Attack source {src} is neither friendly hero nor friendly board minion.")
        if dst == observation["opponent"]["hero_entity_id"]:
            d_idx = 0
        elif dst in opp_board:
            b_idx = opp_board.index(dst)
            p.require(0 <= b_idx < MAX_BOARD_SLOTS, "UNSUPPORTED_ACTION", "Defender board index exceeds MAX_BOARD_SLOTS.")
            d_idx = 1 + b_idx
        else:
            raise p.DecisionError("UNSUPPORTED_ACTION", f"Attack target {dst} is neither opposing hero nor opposing board minion.")
        return SLOT_ATTACK_BASE + a_idx * 8 + d_idx

    if kind == "mulligan":
        choice = observation.get("choice")
        p.require(choice is not None and choice["kind"] == "mulligan", "UNSUPPORTED_ACTION", "Mulligan action outside mulligan choice.")
        cands = choice["candidate_entity_ids"]
        p.require(len(cands) <= MAX_MULLIGAN_CARDS, "UNSUPPORTED_ACTION", "Mulligan candidate count exceeds MAX_MULLIGAN_CARDS.")
        replace_set = set(action["replace_entity_ids"])
        p.require(replace_set <= set(cands), "UNSUPPORTED_ACTION", "Mulligan replace_entity_ids contains unknown candidate.")
        mask = 0
        for idx, eid in enumerate(cands):
            if eid in replace_set:
                mask |= 1 << idx
        return SLOT_MULLIGAN_MASK_BASE + mask

    if kind in ("choose", "select_entities"):
        choice = observation.get("choice")
        p.require(choice is not None, "UNSUPPORTED_ACTION", f"{kind} requires an active choice object.")
        eids = action["entity_ids"]
        p.require(len(eids) == 1, "UNSUPPORTED_ACTION", f"Single-step {kind} requires exactly 1 entity_id.")
        cands = choice["candidate_entity_ids"]
        p.require(eids[0] in cands, "UNSUPPORTED_ACTION", f"{kind} entity {eids[0]} is not in choice.candidate_entity_ids.")
        c_idx = cands.index(eids[0])
        p.require(0 <= c_idx < MAX_CHOICE_SLOTS, "UNSUPPORTED_ACTION", "Choice candidate index exceeds MAX_CHOICE_SLOTS.")
        return SLOT_CHOOSE_BASE + c_idx

    if kind == "select_option":
        opt_id = action.get("option_id") or ""
        m = _SUB_OPTION_RE.match(opt_id)
        if m is not None:
            sub_idx = int(m.group(1))
        else:
            choice_eids = [
                row["entity_id"]
                for row in observation["entities"]
                if row["controller"] == "self" and row["zone"] == "choice"
            ]
            p.require(
                action.get("target_entity_id") in choice_eids,
                "UNSUPPORTED_ACTION",
                f"Cannot resolve suboption index for option_id={opt_id!r}.",
            )
            sub_idx = choice_eids.index(action["target_entity_id"])
        p.require(0 <= sub_idx < MAX_CHOICE_SLOTS, "UNSUPPORTED_ACTION", "Suboption index exceeds MAX_CHOICE_SLOTS.")
        return SLOT_CHOOSE_BASE + sub_idx

    if kind == "play_hero":
        src = action["source_entity_id"]
        p.require(src in self_hand, "UNSUPPORTED_ACTION", f"play_hero source {src} is not in friendly hand.")
        h_idx = self_hand.index(src)
        p.require(0 <= h_idx < MAX_HAND_SLOTS, "UNSUPPORTED_ACTION", "Hand index exceeds MAX_HAND_SLOTS.")
        return SLOT_PLAY_HERO_BASE + h_idx

    if kind in ("trade", "forge"):
        src = action["source_entity_id"]
        p.require(src in self_hand, "UNSUPPORTED_ACTION", f"{kind} source {src} is not in friendly hand.")
        h_idx = self_hand.index(src)
        p.require(0 <= h_idx < MAX_HAND_SLOTS, "UNSUPPORTED_ACTION", "Hand index exceeds MAX_HAND_SLOTS.")
        base = SLOT_TRADE_HAND_BASE if kind == "trade" else SLOT_FORGE_HAND_BASE
        return base + h_idx

    if kind == "activate_ability":
        src = action["source_entity_id"]
        opt_id = action.get("option_id") or ""
        if src in self_hand:
            h_idx = self_hand.index(src)
            p.require(0 <= h_idx < MAX_HAND_SLOTS, "UNSUPPORTED_ACTION", "Hand index exceeds MAX_HAND_SLOTS.")
            base = SLOT_PREPARE_HAND_BASE if opt_id == "prepare" else SLOT_ACTIVATE_HAND_ABILITY_BASE
            return base + h_idx
        if src in self_board:
            b_idx = self_board.index(src)
            p.require(0 <= b_idx < MAX_BOARD_SLOTS, "UNSUPPORTED_ACTION", "Board ability index exceeds MAX_BOARD_SLOTS.")
            bank = MAX_BOARD_SLOTS if opt_id == "interactable_object" else 0
            return SLOT_ACTIVATE_BOARD_ABILITY_BASE + bank + b_idx
        if src == observation["self"]["hero_entity_id"]:
            return SLOT_ACTIVATE_OTHER_ABILITY_BASE + 0
        if src == observation["self"].get("weapon_entity_id") and src is not None:
            return SLOT_ACTIVATE_OTHER_ABILITY_BASE + 1
        self_powers = observation["self"].get("hero_power_entity_ids") or []
        if src in self_powers:
            return SLOT_ACTIVATE_OTHER_ABILITY_BASE + 2
        self_secrets = observation["self"].get("secret_entity_ids") or []
        if src in self_secrets:
            s_idx = self_secrets.index(src)
            p.require(0 <= s_idx < MAX_SECRET_SLOTS, "UNSUPPORTED_ACTION", "Secret ability index exceeds MAX_SECRET_SLOTS.")
            return SLOT_ACTIVATE_OTHER_ABILITY_BASE + 3 + s_idx
        raise p.DecisionError("UNSUPPORTED_ACTION", f"activate_ability source {src} is not in a mapped friendly zone.")

    if kind == "select_target":
        target_id = action.get("target_entity_id")
        p.require(type(target_id) is int, "UNSUPPORTED_ACTION", "select_target requires an integer target_entity_id.")
        try:
            return SLOT_SELECT_TARGET_BASE + _char_target_slot(observation, target_id)
        except p.DecisionError:
            return SLOT_SELECT_NONCHAR_TARGET_BASE + _nonchar_target_slot(observation, target_id)

    raise p.DecisionError("UNSUPPORTED_ACTION", f"Action kind {kind!r} is not mapped in the fixed {ACTION_SPACE_SIZE}-slot space.")


def _nonchar_target_slot(observation: dict[str, Any], target_entity_id: int) -> int:
    if target_entity_id == observation["self"].get("weapon_entity_id") and target_entity_id is not None:
        return 0
    if target_entity_id == observation["opponent"].get("weapon_entity_id") and target_entity_id is not None:
        return 1
    self_powers = observation["self"].get("hero_power_entity_ids") or []
    if target_entity_id in self_powers:
        return 2
    opp_powers = observation["opponent"].get("hero_power_entity_ids") or []
    if target_entity_id in opp_powers:
        return 3
    self_hand = observation["self"]["hand_entity_ids"]
    if target_entity_id in self_hand:
        h_idx = self_hand.index(target_entity_id)
        p.require(0 <= h_idx < MAX_HAND_SLOTS, "UNSUPPORTED_ACTION", "Hand target index exceeds MAX_HAND_SLOTS.")
        return 4 + h_idx
    self_secrets = observation["self"].get("secret_entity_ids") or []
    if target_entity_id in self_secrets:
        s_idx = self_secrets.index(target_entity_id)
        p.require(0 <= s_idx < MAX_SECRET_SLOTS, "UNSUPPORTED_ACTION", "Secret target index exceeds MAX_SECRET_SLOTS.")
        return 4 + MAX_HAND_SLOTS + s_idx
    raise p.DecisionError("UNSUPPORTED_ACTION", f"Target entity {target_entity_id} is not in any visible target slot.")


def describe_slot(slot_index: int) -> str:
    """Human-readable label for a fixed action slot index (for logs/reasons/debugging)."""
    p.require(0 <= slot_index < ACTION_SPACE_SIZE, "INVALID_REQUEST", f"Slot index {slot_index} out of range.")
    if slot_index == SLOT_END_TURN:
        return "end_turn"
    if slot_index == SLOT_CONFIRM:
        return "confirm"
    if slot_index == SLOT_HERO_POWER_UNTARGETED:
        return "hero_power_untargeted"
    if SLOT_HERO_POWER_TARGETED_BASE <= slot_index < SLOT_PLAY_HAND_UNTARGETED_BASE:
        return f"hero_power_target[{slot_index - SLOT_HERO_POWER_TARGETED_BASE}]"
    if SLOT_PLAY_HAND_UNTARGETED_BASE <= slot_index < SLOT_PLAY_HAND_TARGETED_BASE:
        return f"play_hand_untargeted[h={slot_index - SLOT_PLAY_HAND_UNTARGETED_BASE}]"
    if SLOT_PLAY_HAND_TARGETED_BASE <= slot_index < SLOT_PLAY_SELF_BOARD_BASE:
        rel = slot_index - SLOT_PLAY_HAND_TARGETED_BASE
        return f"play_hand_targeted[h={rel // NUM_CHAR_TARGETS},t={rel % NUM_CHAR_TARGETS}]"
    if SLOT_PLAY_SELF_BOARD_BASE <= slot_index < SLOT_PLAY_OPP_BOARD_BASE:
        rel = slot_index - SLOT_PLAY_SELF_BOARD_BASE
        return f"play_self_board[h={rel // MAX_PLACEMENT_SLOTS},pos={rel % MAX_PLACEMENT_SLOTS}]"
    if SLOT_PLAY_OPP_BOARD_BASE <= slot_index < SLOT_ACTIVATE_LOC_UNTARGETED_BASE:
        rel = slot_index - SLOT_PLAY_OPP_BOARD_BASE
        return f"play_opp_board[h={rel // MAX_PLACEMENT_SLOTS},pos={rel % MAX_PLACEMENT_SLOTS}]"
    if SLOT_ACTIVATE_LOC_UNTARGETED_BASE <= slot_index < SLOT_ACTIVATE_LOC_TARGETED_BASE:
        return f"activate_location_untargeted[b={slot_index - SLOT_ACTIVATE_LOC_UNTARGETED_BASE}]"
    if SLOT_ACTIVATE_LOC_TARGETED_BASE <= slot_index < SLOT_ATTACK_BASE:
        rel = slot_index - SLOT_ACTIVATE_LOC_TARGETED_BASE
        return f"activate_location_targeted[b={rel // NUM_CHAR_TARGETS},t={rel % NUM_CHAR_TARGETS}]"
    if SLOT_ATTACK_BASE <= slot_index < SLOT_MULLIGAN_MASK_BASE:
        rel = slot_index - SLOT_ATTACK_BASE
        return f"attack[a={rel // 8},d={rel % 8}]"
    if SLOT_MULLIGAN_MASK_BASE <= slot_index < SLOT_CHOOSE_BASE:
        return f"mulligan[mask={slot_index - SLOT_MULLIGAN_MASK_BASE:#07b}]"
    if SLOT_CHOOSE_BASE <= slot_index < SLOT_SELECT_TARGET_BASE:
        return f"choose[i={slot_index - SLOT_CHOOSE_BASE}]"
    if SLOT_SELECT_TARGET_BASE <= slot_index < SLOT_PLAY_HERO_BASE:
        return f"select_target[t={slot_index - SLOT_SELECT_TARGET_BASE}]"
    if SLOT_PLAY_HERO_BASE <= slot_index < SLOT_TRADE_HAND_BASE:
        return f"play_hero[h={slot_index - SLOT_PLAY_HERO_BASE}]"
    if SLOT_TRADE_HAND_BASE <= slot_index < SLOT_FORGE_HAND_BASE:
        return f"trade[h={slot_index - SLOT_TRADE_HAND_BASE}]"
    if SLOT_FORGE_HAND_BASE <= slot_index < SLOT_PREPARE_HAND_BASE:
        return f"forge[h={slot_index - SLOT_FORGE_HAND_BASE}]"
    if SLOT_PREPARE_HAND_BASE <= slot_index < SLOT_ACTIVATE_HAND_ABILITY_BASE:
        return f"prepare[h={slot_index - SLOT_PREPARE_HAND_BASE}]"
    if SLOT_ACTIVATE_HAND_ABILITY_BASE <= slot_index < SLOT_ACTIVATE_BOARD_ABILITY_BASE:
        return f"activate_hand_ability[h={slot_index - SLOT_ACTIVATE_HAND_ABILITY_BASE}]"
    if SLOT_ACTIVATE_BOARD_ABILITY_BASE <= slot_index < SLOT_ACTIVATE_OTHER_ABILITY_BASE:
        rel = slot_index - SLOT_ACTIVATE_BOARD_ABILITY_BASE
        return f"activate_board_ability[bank={rel // MAX_BOARD_SLOTS},b={rel % MAX_BOARD_SLOTS}]"
    if SLOT_ACTIVATE_OTHER_ABILITY_BASE <= slot_index < SLOT_SELECT_NONCHAR_TARGET_BASE:
        return f"activate_other_ability[i={slot_index - SLOT_ACTIVATE_OTHER_ABILITY_BASE}]"
    return f"select_nonchar_target[i={slot_index - SLOT_SELECT_NONCHAR_TARGET_BASE}]"


def encode_snapshot(snapshot: dict[str, Any]) -> EncodedState:
    """Encode a v2 GameSnapshot into fixed tensors/lists + bijective 678-dim action_mask."""
    state = snapshot["state"]
    p.require(state["kind"] == "traditional", "UNSUPPORTED_ACTION", "Fixed-slot wrapper requires traditional 1v1 state.")
    obs = state["observation"]
    phase = obs["phase"]
    entities = {row["entity_id"]: row for row in obs["entities"]}
    self_p = obs["self"]
    opp_p = obs["opponent"]
    self_res = self_p["resources"]
    opp_res = opp_p["resources"]

    global_vec = (
        _num(obs["turn"]),
        *(1.0 if phase == ph else 0.0 for ph in PHASES),
        _num(self_res.get("mana_available")),
        _num(self_res.get("mana_max")),
        _num(self_res.get("mana_used")),
        _num(self_res.get("temporary_mana")),
        _num(self_res.get("overload_locked")),
        _num(self_res.get("overload_next_turn")),
        float(len(self_p["hand_entity_ids"])),
        float(len(self_p["board_entity_ids"])),
        _num(self_p.get("deck_count")),
        float(len(self_p["secret_entity_ids"])),
        _num(self_p.get("fatigue")),
        _num(opp_res.get("mana_max")),
        _num(opp_p.get("hand_count")),
        float(len(opp_p["board_entity_ids"])),
        _num(opp_p.get("deck_count")),
        _num(opp_p.get("secret_count")),
        _num(opp_p.get("fatigue")),
    )
    assert len(global_vec) == GLOBAL_DIM

    slot_entities: list[tuple[dict[str, Any] | None, bool]] = [(None, False)] * NUM_ENTITY_SLOTS
    slot_entities[ENTITY_SLOT_SELF_HERO] = (entities.get(self_p["hero_entity_id"]), False)
    if self_p["hero_power_entity_ids"]:
        slot_entities[ENTITY_SLOT_SELF_POWER] = (entities.get(self_p["hero_power_entity_ids"][0]), False)
    if self_p["weapon_entity_id"] is not None:
        slot_entities[ENTITY_SLOT_SELF_WEAPON] = (entities.get(self_p["weapon_entity_id"]), False)

    slot_entities[ENTITY_SLOT_OPP_HERO] = (entities.get(opp_p["hero_entity_id"]), False)
    if opp_p["hero_power_entity_ids"]:
        slot_entities[ENTITY_SLOT_OPP_POWER] = (entities.get(opp_p["hero_power_entity_ids"][0]), False)
    if opp_p["weapon_entity_id"] is not None:
        slot_entities[ENTITY_SLOT_OPP_WEAPON] = (entities.get(opp_p["weapon_entity_id"]), False)

    p.require(len(self_p["hand_entity_ids"]) <= MAX_HAND_SLOTS, "UNSUPPORTED_ACTION", "Friendly hand exceeds MAX_HAND_SLOTS.")
    for idx, eid in enumerate(self_p["hand_entity_ids"]):
        slot_entities[ENTITY_SLOT_HAND_BASE + idx] = (entities.get(eid), False)

    p.require(len(self_p["board_entity_ids"]) <= MAX_BOARD_SLOTS, "UNSUPPORTED_ACTION", "Friendly board exceeds MAX_BOARD_SLOTS.")
    for idx, eid in enumerate(self_p["board_entity_ids"]):
        slot_entities[ENTITY_SLOT_SELF_BOARD_BASE + idx] = (entities.get(eid), False)

    p.require(len(opp_p["board_entity_ids"]) <= MAX_BOARD_SLOTS, "UNSUPPORTED_ACTION", "Opponent board exceeds MAX_BOARD_SLOTS.")
    for idx, eid in enumerate(opp_p["board_entity_ids"]):
        slot_entities[ENTITY_SLOT_OPP_BOARD_BASE + idx] = (entities.get(eid), False)

    choice = obs.get("choice")
    if choice is not None:
        chosen_set = set(choice.get("chosen_entity_ids") or choice.get("mulligan_replace_entity_ids") or ())
        cands = choice["candidate_entity_ids"]
        p.require(len(cands) <= MAX_CHOICE_SLOTS, "UNSUPPORTED_ACTION", "Choice candidates exceed MAX_CHOICE_SLOTS.")
        for idx, eid in enumerate(cands):
            slot_entities[ENTITY_SLOT_CHOICE_BASE + idx] = (entities.get(eid), eid in chosen_set)
    elif phase == "option":
        option_cards = [row for row in obs["entities"] if row["controller"] == "self" and row["zone"] == "choice"]
        p.require(len(option_cards) <= MAX_CHOICE_SLOTS, "UNSUPPORTED_ACTION", "Option cards exceed MAX_CHOICE_SLOTS.")
        for idx, row in enumerate(option_cards):
            slot_entities[ENTITY_SLOT_CHOICE_BASE + idx] = (row, False)

    ent_feats: list[tuple[float, ...]] = []
    ent_mask: list[bool] = []
    ent_meta: list[dict[str, Any] | None] = []
    for ent, is_chosen in slot_entities:
        vec, meta = _encode_entity_row(ent, is_chosen=is_chosen)
        ent_feats.append(vec)
        ent_mask.append(ent is not None)
        ent_meta.append(meta)

    mask = [False] * ACTION_SPACE_SIZE
    slot_to_candidate: dict[int, dict[str, Any]] = {}
    for candidate in snapshot["legal_actions"]:
        slot_idx = encode_action_slot(obs, candidate["action"])
        p.require(
            0 <= slot_idx < ACTION_SPACE_SIZE and slot_idx not in slot_to_candidate,
            "UNSUPPORTED_ACTION",
            f"Duplicate or out-of-range slot mapping at slot {slot_idx} ({describe_slot(slot_idx)}).",
        )
        mask[slot_idx] = True
        slot_to_candidate[slot_idx] = candidate

    return EncodedState(
        global_features=global_vec,
        entity_features=tuple(ent_feats),
        entity_mask=tuple(ent_mask),
        entity_meta=tuple(ent_meta),
        action_mask=tuple(mask),
        slot_to_candidate=slot_to_candidate,
    )


def masked_softmax_select(logits: Sequence[float], action_mask: Sequence[bool]) -> MaskedSelection:
    """Apply illegal-slot -inf mask, compute single Categorical Softmax, and pick argmax."""
    p.require(
        len(logits) == ACTION_SPACE_SIZE and len(action_mask) == ACTION_SPACE_SIZE,
        "MODEL_ERROR",
        f"Model logits and action_mask must have length {ACTION_SPACE_SIZE}.",
    )
    legal_indices = [idx for idx, allowed in enumerate(action_mask) if allowed]
    p.require(bool(legal_indices), "INVALID_REQUEST", "Cannot run masked_softmax_select with zero legal actions.")
    for idx in legal_indices:
        val = logits[idx]
        p.require(
            isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val),
            "MODEL_ERROR",
            f"Model returned non-finite logit at legal slot {idx}.",
        )

    max_logit = max(float(logits[idx]) for idx in legal_indices)
    exps = [0.0] * ACTION_SPACE_SIZE
    total = 0.0
    for idx in legal_indices:
        w = math.exp(float(logits[idx]) - max_logit)
        exps[idx] = w
        total += w
    probs = tuple(w / total if action_mask[idx] else 0.0 for idx, w in enumerate(exps))
    best_slot = max(legal_indices, key=lambda idx: (float(logits[idx]), -idx))
    return MaskedSelection(
        slot_index=best_slot,
        logit=float(logits[best_slot]),
        probability=probs[best_slot],
        probabilities=probs,
    )


class SlotLogitModel(ABC):
    """Inference backend interface producing unnormalized logits[ACTION_SPACE_SIZE]."""

    @abstractmethod
    def model_metadata(self) -> dict[str, Any]:
        """Return deterministic metadata for PolicyDescriptor."""

    @abstractmethod
    def infer_logits(self, encoded: EncodedState) -> Sequence[float]:
        """Compute raw logits of length ACTION_SPACE_SIZE from EncodedState."""


class RandomLogitModel(SlotLogitModel):
    """Mock classification model that returns random Gaussian logits over all 678 slots."""

    def __init__(self, seed: int | None = None):
        p.require(seed is None or (type(seed) is int and not isinstance(seed, bool)), "INVALID_REQUEST", "seed must be int or None.")
        self.configured_seed = seed
        self.actual_seed = secrets.randbits(63) if seed is None else seed
        self._rng = random.Random(self.actual_seed)

    def model_metadata(self) -> dict[str, Any]:
        return {
            "model_type": "random_gaussian_logits",
            "action_space_size": ACTION_SPACE_SIZE,
            "num_entity_slots": NUM_ENTITY_SLOTS,
            "global_dim": GLOBAL_DIM,
            "entity_dim": ENTITY_DIM,
            "seed_mode": "explicit" if self.configured_seed is not None else "ephemeral",
            "configured_seed": self.configured_seed,
        }

    def infer_logits(self, encoded: EncodedState) -> list[float]:
        p.require(
            len(encoded.global_features) == GLOBAL_DIM
            and len(encoded.entity_features) == NUM_ENTITY_SLOTS
            and len(encoded.action_mask) == ACTION_SPACE_SIZE,
            "MODEL_ERROR",
            "EncodedState dimensions do not match expected model input shape.",
        )
        return [self._rng.gauss(0.0, 1.0) for _ in range(ACTION_SPACE_SIZE)]


class TorchModuleRunner(SlotLogitModel):
    """Adapter wrapping a PyTorch nn.Module with the exact same SlotLogitModel contract."""

    def __init__(self, module: Any, *, model_version: str = "torch-slot-v1", weights_sha256: str | None = None, device: str | None = None):
        try:
            import torch  # type: ignore[import-not-found]
        except ModuleNotFoundError as error:
            raise p.DecisionError("MODEL_ERROR", "PyTorch is not installed in this Python environment.") from error
        self._torch = torch
        self.module = module
        self.module.eval()
        self.model_version = model_version
        self.weights_sha256 = weights_sha256 or hashlib.sha256(repr(module).encode("utf-8")).hexdigest()
        if device is not None:
            self.device = torch.device(device)
            self.module.to(self.device)
        else:
            params = list(module.parameters())
            self.device = params[0].device if params else torch.device("cpu")

    def model_metadata(self) -> dict[str, Any]:
        return {
            "model_type": "pytorch_nn_module",
            "model_version": self.model_version,
            "weights_sha256": self.weights_sha256,
            "action_space_size": ACTION_SPACE_SIZE,
            "num_entity_slots": NUM_ENTITY_SLOTS,
            "global_dim": GLOBAL_DIM,
            "entity_dim": ENTITY_DIM,
        }

    def infer_logits(self, encoded: EncodedState) -> list[float]:
        torch = self._torch
        batch = {
            "global_features": torch.tensor([encoded.global_features], dtype=torch.float32, device=self.device),
            "entity_features": torch.tensor([encoded.entity_features], dtype=torch.float32, device=self.device),
            "entity_mask": torch.tensor([encoded.entity_mask], dtype=torch.bool, device=self.device),
            "action_mask": torch.tensor([encoded.action_mask], dtype=torch.bool, device=self.device),
            "entity_meta": [encoded.entity_meta],
        }
        with torch.no_grad():
            out = self.module(batch)
        if isinstance(out, dict):
            out = out["logits"]
        flat = out.detach().to("cpu").reshape(-1).tolist()
        p.require(len(flat) == ACTION_SPACE_SIZE, "MODEL_ERROR", f"PyTorch module returned {len(flat)} logits; expected {ACTION_SPACE_SIZE}.")
        return [float(x) for x in flat]


class SlotModelPolicy(sp.PolicyBackend):
    """Generic fixed-slot classification wrapper implementing PolicyBackend."""

    def __init__(self, model: SlotLogitModel, *, name: str = "slot_model_policy", version: str = VERSION):
        self.model = model
        self._name = name
        self._version = version
        self.last_encoded: EncodedState | None = None
        self.last_selection: MaskedSelection | None = None

    def descriptor(self) -> sp.PolicyDescriptor:
        wrapper_bytes = Path(__file__).read_bytes()
        meta = self.model.model_metadata()
        digest = hashlib.sha256(wrapper_bytes + p.canonical(meta)).hexdigest()
        return sp.PolicyDescriptor(
            name=self._name,
            version=self._version,
            backend_kind="slot_model",
            artifact_sha256=digest,
            config=meta,
        )

    def decide(self, policy_input: sp.PolicyInput) -> sp.PolicyDecision:
        if not policy_input.legal_actions:
            return sp.PolicyDecision.stop(
                reason=f"{self._name}: no legal actions offered.",
                metadata={"generator_kind": "slot_model", "route": "no_legal_actions"},
            )
        encoded = encode_snapshot(policy_input.snapshot)
        logits = self.model.infer_logits(encoded)
        selection = masked_softmax_select(logits, encoded.action_mask)
        self.last_encoded = encoded
        self.last_selection = selection
        chosen = encoded.slot_to_candidate[selection.slot_index]
        reason = (
            f"{self._name}(slot={selection.slot_index}/{ACTION_SPACE_SIZE} "
            f"{describe_slot(selection.slot_index)}, logit={selection.logit:.4f}, "
            f"prob={selection.probability:.4f}, legal={len(encoded.slot_to_candidate)})"
        )
        return sp.PolicyDecision.act(
            chosen["candidate_id"],
            reason=reason,
            metadata={
                "generator_kind": "slot_model",
                "route": "masked_softmax",
                "model": self._name,
                "selected_slot": selection.slot_index,
                "probability": selection.probability,
                "legal_candidate_count": len(encoded.slot_to_candidate),
            },
        )


class RandomPolicy(SlotModelPolicy):
    """Fixed-slot wrapper backed by RandomLogitModel (mock PyTorch inference via random logits)."""

    def __init__(self, seed: int | None = None):
        self.random_model = RandomLogitModel(seed=seed)
        super().__init__(self.random_model, name="random_policy", version=VERSION)

    @property
    def actual_seed(self) -> int:
        return self.random_model.actual_seed


def decide(request: dict[str, Any], *, seed: int | None = None) -> dict[str, Any]:
    """One-shot helper running RandomPolicy on a raw v2 decision_request."""
    return sp.execute_policy_request(RandomPolicy(seed=seed), request)
