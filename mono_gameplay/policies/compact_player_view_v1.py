"""Deck-agnostic compact player-view LLM input contract (v1) and loopback client."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import socket
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

from .. import decision_protocol_v1 as p, lab_logging, policy_api as sp, private_store


INPUT_SCHEMA = "compact_player_view_v1"
DEFAULT_ENDPOINT = "http://127.0.0.1:5001/v1/responses"
DEFAULT_MODEL = "gpt-5-mini"
DEFAULT_TIMEOUT_MS = 6000
MIN_CALL_BUDGET_MS = 250
DECISION_GUARD_MS = 500
MAX_RESPONSE_BYTES = 64 * 1024
MAX_INPUT_BYTES = 64 * 1024
MAX_OUTPUT_TOKENS = 180
SYSTEM_PROMPT = "\n".join((
    "从options中选择一个合法的炉石动作。options是权威合法候选。",
    "实体ID只在当前对局有效，必须通过entities理解。",
    "实体的card字段必须通过cards获取卡牌定义。",
    "实体当前属性优先于卡牌印刷属性。",
    "实体的powered_up（若有）为客户端原生黄框高亮读数：true表示该牌条件效果已满足，false表示明确未满足；缺省表示未提供。",
    "quality.gaps列出当前Adapter无法确认的策略增强信息，不得把缺失值当成事实。",
    "附魔的text_status=unavailable表示没有可用说明；已读到的名称、计数和当前属性仍有效，但不要只凭名称推断效果、触发次数或顺序。",
    "只返回pick=option.index。",
    "优先级：立即斩杀、避免立即失败、场面节奏、资源价值。",
    "不得编造隐藏信息、卡牌效果、目标或合法性。",
))

Transport = Callable[[dict[str, Any], float], dict[str, Any]]
EvidenceProvider = Callable[[sp.PolicyInput], dict[str, Any]]


class LLMSelectionError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


_ACTION_KINDS = {
    "activate_ability",
    "activate_location",
    "attack",
    "buy",
    "cancel",
    "cast_spell",
    "choose",
    "confirm",
    "end_turn",
    "forge",
    "freeze",
    "hero_power",
    "mulligan",
    "pass_card",
    "play_hero",
    "play_location",
    "play_minion",
    "play_weapon",
    "refresh",
    "select_entities",
    "select_option",
    "select_target",
    "sell",
    "trade",
    "upgrade",
}
_ACTION_FIELDS = {
    "kind",
    "source_entity_id",
    "target_entity_id",
    "entity_ids",
    "replace_entity_ids",
    "choice_id",
    "interaction_id",
    "option_id",
    "quantity",
    "ordered",
    "confirm",
    "branch_id",
    "payment",
    "placement",
}
_PLAYER_COUNTER_MECHANICS = {
    "cards_played_this_turn",
    "minions_played_this_turn",
    "spells_played_this_turn",
    "hero_power_uses_this_turn",
}
_CTHUN_ABILITY_COUNTER_NAMES = (
    ("cthun_ability1_used", "克苏恩的愤怒"),
    ("cthun_ability2_used", "克苏恩的领域"),
    ("cthun_ability3_used", "克苏恩的凝视"),
    ("cthun_ability4_used", "克苏恩的仆从"),
)


@dataclass(frozen=True)
class CompactRequest:
    value: dict[str, Any]
    index_to_candidate_id: tuple[str, ...]
    input_bytes: int


class _CardRegistry:
    def __init__(self, catalog_rows: list[dict[str, Any]]) -> None:
        self.catalog = {row["card_id"]: row for row in catalog_rows}
        p.require(
            len(self.catalog) == len(catalog_rows),
            "INVALID_REQUEST",
            "Compact LLM card catalog contains duplicate card IDs.",
        )
        self.cards: dict[str, dict[str, Any]] = {}
        self._by_definition: dict[bytes, str] = {}

    @staticmethod
    def _definition(
        base: dict[str, Any],
        *,
        name: Any = None,
        text: Any = None,
        classes: Any = None,
        tribes: Any = None,
        definition_source: str = "static",
    ) -> dict[str, Any]:
        value = {
            "name": name if isinstance(name, str) and name else base.get("name"),
            "type": base.get("card_type"),
            "cost": base.get("base_cost"),
            "atk": base.get("base_attack"),
            "hp": base.get("base_health"),
            "durability": base.get("base_durability"),
            "text": text if isinstance(text, str) else base.get("text"),
            "classes": classes if isinstance(classes, list) else base.get("classes"),
            "tribes": tribes if isinstance(tribes, list) else base.get("tribes"),
            "keywords": base.get("keywords"),
        }
        if definition_source == "dynamic":
            value["definition_source"] = "dynamic"
        return {
            key: item
            for key, item in value.items()
            if item is not None and (item != [] or key == "text")
        }

    def _register_definition(self, definition: dict[str, Any]) -> str:
        p.require(
            isinstance(definition.get("name"), str)
            and isinstance(definition.get("type"), str)
            and isinstance(definition.get("text"), str),
            "strategy_state_incomplete",
            "A public card definition lacks its exact name, type, or text.",
        )
        key = p.canonical(definition)
        existing = self._by_definition.get(key)
        if existing is not None:
            return existing
        compact_id = f"c{len(self.cards)}"
        self.cards[compact_id] = definition
        self._by_definition[key] = compact_id
        return compact_id

    def static(self, card_id: str) -> str:
        base = self.catalog.get(card_id)
        p.require(
            base is not None,
            "strategy_state_incomplete",
            f"Public card definition is missing for {card_id!r}.",
        )
        return self._register_definition(self._definition(base))

    def entity(self, entity: dict[str, Any]) -> str:
        card_id = entity.get("card_id")
        base = self.catalog.get(card_id)
        p.require(
            base is not None,
            "strategy_state_incomplete",
            f"Current entity {entity.get('entity_id')} lacks a public card definition.",
        )
        dynamic = entity.get("definition_source") == "dynamic"
        definition = self._definition(
            base,
            name=entity.get("effective_name"),
            text=entity.get("effective_text"),
            classes=entity.get("effective_classes"),
            tribes=entity.get("effective_tribes"),
            definition_source="dynamic" if dynamic else "static",
        )
        if dynamic:
            p.require(
                isinstance(entity.get("effective_name"), str)
                and isinstance(entity.get("effective_text"), str),
                "strategy_state_incomplete",
                f"Dynamic entity {entity.get('entity_id')} lacks its effective name or text.",
            )
        return self._register_definition(definition)

    def effect(self, effect: dict[str, Any]) -> str | None:
        card_id = effect.get("card_id")
        if card_id is None:
            return None
        base = self.catalog.get(card_id)
        p.require(
            base is not None,
            "strategy_state_incomplete",
            f"Public runtime effect lacks a card definition for {card_id!r}.",
        )
        dynamic = effect.get("definition_source") == "dynamic"
        return self._register_definition(self._definition(
            base,
            text=effect.get("text") if dynamic else None,
            definition_source="dynamic" if dynamic else "static",
        ))


def _without_none(value: dict[str, Any]) -> dict[str, Any]:
    return {key: item for key, item in value.items() if item is not None}


def _require_type(value: Any, expected: type, label: str) -> Any:
    p.require(
        type(value) is expected,
        "strategy_state_incomplete",
        f"Compact LLM requires verified {label}.",
    )
    return value


def _single_entity_id(ids: Any, label: str) -> int:
    p.require(
        isinstance(ids, list) and len(ids) == 1 and type(ids[0]) is int,
        "strategy_state_incomplete",
        f"Compact LLM requires exactly one verified {label}.",
    )
    return ids[0]


def _current_class(
    side: str,
    observation: dict[str, Any],
    entities: dict[int, dict[str, Any]],
    catalog: dict[str, dict[str, Any]],
) -> str | None:
    hero = entities.get(observation[side].get("hero_entity_id"))
    if hero is None:
        return None
    classes = hero.get("effective_classes")
    if not isinstance(classes, list):
        classes = (catalog.get(hero.get("card_id")) or {}).get("classes")
    playable = [value for value in classes or [] if value not in ("neutral", "invalid")]
    return playable[0] if len(playable) == 1 else None


def _merge_evidence(
    policy_input: sp.PolicyInput,
    supplied: dict[str, Any] | None,
) -> dict[str, Any]:
    state = policy_input.state
    observation = state["observation"]
    catalog = {row["card_id"]: row for row in state["card_catalog"]["cards"]}
    entities = {row["entity_id"]: row for row in observation["entities"]}
    result = deepcopy(supplied or {})
    classes = result.setdefault("classes", {})
    for side in ("self", "opponent"):
        side_classes = classes.setdefault(side, {})
        current = _current_class(side, observation, entities, catalog)
        if current is not None:
            side_classes.setdefault("current", current)
    return result


def _compact_placement(value: Any) -> dict[str, Any]:
    p.require(type(value) is dict, "INVALID_REQUEST", "Placement must be an object.")
    p.require(
        set(value) <= {"mode", "entity_id", "side"},
        "UNSUPPORTED_ACTION",
        "Compact LLM encountered an unknown placement field.",
    )
    mode = value.get("mode")
    p.require(mode in ("rightmost", "before_entity"), "UNSUPPORTED_ACTION", "Unknown placement mode.")
    result: dict[str, Any] = {"mode": "before" if mode == "before_entity" else "rightmost"}
    if mode == "before_entity":
        result["entity"] = _require_type(value.get("entity_id"), int, "placement anchor")
    if value.get("side") is not None and value.get("side") != "self":
        result["side"] = value["side"]
    return result


def compact_action(action: dict[str, Any]) -> dict[str, Any]:
    p.require(type(action) is dict, "INVALID_REQUEST", "Candidate action must be an object.")
    p.require(
        set(action) <= _ACTION_FIELDS,
        "UNSUPPORTED_ACTION",
        "Compact LLM encountered an unknown action field.",
    )
    kind = action.get("kind")
    p.require(kind in _ACTION_KINDS, "UNSUPPORTED_ACTION", f"Unsupported compact action kind: {kind!r}.")
    result: dict[str, Any] = {"kind": kind}
    aliases = (
        ("source_entity_id", "source"),
        ("target_entity_id", "target"),
        ("choice_id", "choice"),
        ("interaction_id", "interaction"),
        ("option_id", "ability"),
        ("branch_id", "branch"),
        ("quantity", "quantity"),
        ("ordered", "ordered"),
        ("confirm", "confirm"),
        ("payment", "payment"),
    )
    for source, target in aliases:
        if source in action and action[source] is not None:
            result[target] = deepcopy(action[source])
    if "entity_ids" in action:
        result["selected"] = list(action["entity_ids"])
    if "replace_entity_ids" in action:
        result["replace"] = list(action["replace_entity_ids"])
    if "placement" in action:
        result["placement"] = _compact_placement(action["placement"])
    return result


def _action_entity_refs(action: dict[str, Any]) -> set[int]:
    refs: set[int] = set()
    for key in ("source", "target"):
        if type(action.get(key)) is int:
            refs.add(action[key])
    for key in ("selected", "replace"):
        refs.update(value for value in action.get(key) or [] if type(value) is int)
    placement = action.get("placement") or {}
    if type(placement.get("entity")) is int:
        refs.add(placement["entity"])
    return refs


def _compact_effect(effect: dict[str, Any], cards: _CardRegistry) -> dict[str, Any]:
    text = effect.get("text")
    p.require(
        text is None or isinstance(text, str),
        "strategy_state_incomplete",
        "Public runtime effect text has an invalid type.",
    )
    card = cards.effect(effect)
    if not text or not text.strip():
        p.require(
            card is not None and cards.cards[card]["type"] == "enchantment",
            "strategy_state_incomplete",
            "An unstructured public runtime effect lacks exact client text or a verified enchantment definition.",
        )
        description = {"text_status": "unavailable"}
    else:
        description = {"text": text}
    result = {
        "kind": "unknown_public_effect",
        "source_entity": effect.get("source_entity_id"),
        "card": card,
        **description,
        "counters": deepcopy(effect.get("counters") or {}),
    }
    return _without_none(result)


def _compact_entity(
    entity: dict[str, Any],
    *,
    cards: _CardRegistry,
    legal_attack_sources: set[int],
    hero_power_evidence: dict[str, Any] | dict[int, Any],
    gaps: set[str],
) -> dict[str, Any]:
    attrs = entity["attributes"]
    counters = entity.get("counters") or {}
    entity_id = entity["entity_id"]
    card = cards.entity(entity)
    effects = [_compact_effect(effect, cards) for effect in entity.get("effects") or []]
    for index, effect in enumerate(effects):
        if effect.get("text_status") == "unavailable":
            gaps.add(f"entities.{entity_id}.effects.{index}.text")
    result: dict[str, Any] = {
        "card": card,
        "zone": entity["zone"],
        "controller": entity.get("controller"),
        "visibility": entity.get("visibility"),
        "position": entity.get("position"),
        "atk": attrs.get("attack"),
        "hp": attrs.get("health"),
        "max_hp": attrs.get("max_health"),
        "armor": attrs.get("armor"),
        "durability": attrs.get("durability"),
        "charges": attrs.get("charges"),
        "attacks_remaining": attrs.get("attacks_remaining"),
        "exhausted": attrs.get("exhausted"),
        "silenced": attrs.get("silenced"),
        "dormant": attrs.get("dormant"),
        "keywords": deepcopy(entity.get("keywords") or []),
        "effects": effects,
    }
    if attrs.get("cost") is not None:
        result["cost"] = {
            "amount": attrs["cost"],
            "currency": _require_type(attrs.get("cost_currency"), str, "current cost currency"),
        }
    if entity.get("definition_source") == "dynamic":
        result["definition_source"] = "dynamic"
    powered_up = counters.get("powered_up")
    if entity.get("controller") == "self" and type(powered_up) is int and powered_up in (0, 1):
        result["powered_up"] = bool(powered_up)
    if entity["card_type"] == "location":
        result["location_cooldown"] = _require_type(
            counters.get("location_cooldown"),
            int,
            "location cooldown",
        )
    if entity["card_type"] in ("hero", "minion"):
        result["can_attack"] = entity_id in legal_attack_sources
    if entity["card_type"] == "hero":
        result.update({
            "frozen": "frozen" in (entity.get("keywords") or []),
            "immune": "immune" in (entity.get("keywords") or []),
        })
        if entity["controller"] == "self":
            result["attacks_this_turn"] = _require_type(
                counters.get("attacks_this_turn"),
                int,
                "hero attacks_this_turn",
            )
        elif type(counters.get("attacks_this_turn")) is int:
            result["attacks_this_turn"] = counters["attacks_this_turn"]
    if entity["card_type"] == "hero_power" and entity["controller"] == "self":
        evidence = hero_power_evidence.get(str(entity_id), hero_power_evidence.get(entity_id))
        if type(evidence) is dict:
            for key, expected in (
                ("disabled", bool),
                ("activations_this_turn", int),
                ("activations_this_game", int),
                ("uses_remaining", int),
            ):
                if type(evidence.get(key)) is expected:
                    result[key] = evidence[key]
    return {
        key: item
        for key, item in result.items()
        if item is not None and item != []
    }


def _compact_resources(player: dict[str, Any]) -> dict[str, Any]:
    resources = player.get("resources") or {}
    mana = {
        "available": _require_type(resources.get("mana_available"), int, "available mana"),
        "max": _require_type(resources.get("mana_max"), int, "maximum mana"),
        "used": _require_type(resources.get("mana_used"), int, "used mana"),
        "temporary": _require_type(resources.get("temporary_mana"), int, "temporary mana"),
        "overload_locked": _require_type(
            resources.get("overload_locked"),
            int,
            "locked overload",
        ),
        "overload_next": _require_type(
            resources.get("overload_next_turn"),
            int,
            "next-turn overload",
        ),
    }
    other = deepcopy(resources.get("counters") or {})
    result: dict[str, Any] = {"mana": mana}
    if other:
        result["other"] = other
    return result


def _graveyard_summary(
    ids: list[int] | None,
    entities: dict[int, dict[str, Any]],
    cards: _CardRegistry,
) -> list[dict[str, Any]]:
    counts = Counter()
    for entity_id in ids or []:
        entity = entities.get(entity_id)
        p.require(
            entity is not None,
            "strategy_state_incomplete",
            f"Graveyard entity {entity_id} is missing.",
        )
        counts[cards.entity(entity)] += 1
    return [{"card": card, "count": counts[card]} for card in sorted(counts)]


def _compact_deck(
    side: str,
    player: dict[str, Any],
    evidence: dict[str, Any],
    cards: _CardRegistry,
) -> dict[str, Any]:
    count = _require_type(player.get("deck_count"), int, f"{side} deck count")
    fatigue = _require_type(player.get("fatigue"), int, f"{side} fatigue")
    supplied = ((evidence.get("deck") or {}).get(side) or {})
    tracking = supplied.get("tracking", "count_only")
    p.require(
        tracking in ("exact", "partial", "count_only"),
        "strategy_state_incomplete",
        f"Invalid {side} deck tracking quality.",
    )
    result: dict[str, Any] = {"count": count, "fatigue": fatigue, "tracking": tracking}
    if tracking == "count_only":
        return result
    remaining = supplied.get("remaining")
    known_added = supplied.get("known_added", [])
    unknown_count = supplied.get("unknown_count", 0)
    p.require(
        isinstance(remaining, list) and isinstance(known_added, list) and type(unknown_count) is int,
        "strategy_state_incomplete",
        f"{side} deck tracking evidence is malformed.",
    )
    compact_remaining = []
    known_total = 0
    for row in remaining:
        p.require(
            type(row) is dict and type(row.get("card_id")) is str and type(row.get("count")) is int
            and row["count"] > 0,
            "strategy_state_incomplete",
            f"{side} deck remaining multiset is malformed.",
        )
        known_total += row["count"]
        compact_remaining.append({"card": cards.static(row["card_id"]), "count": row["count"]})
    compact_added = []
    for row in known_added:
        p.require(
            type(row) is dict and type(row.get("card_id")) is str and type(row.get("count")) is int
            and row["count"] > 0,
            "strategy_state_incomplete",
            f"{side} known-added deck multiset is malformed.",
        )
        compact_added.append({"card": cards.static(row["card_id"]), "count": row["count"]})
    p.require(
        unknown_count >= 0 and known_total + unknown_count == count,
        "strategy_state_incomplete",
        f"{side} deck tracking counts do not close.",
    )
    p.require(
        tracking != "exact" or unknown_count == 0,
        "strategy_state_incomplete",
        f"Exact {side} deck tracking cannot contain unknown cards.",
    )
    result.update(
        remaining=compact_remaining,
        known_added=compact_added,
        unknown_count=unknown_count,
    )
    return result


def _compact_choice(choice: dict[str, Any] | None) -> tuple[dict[str, Any] | None, set[int]]:
    if choice is None:
        return None, set()
    result = {
        "kind": choice["kind"],
        "source": choice.get("source_entity_id"),
        "candidates": list(choice.get("candidate_entity_ids") or []),
        "min_selections": choice["min_selections"],
        "max_selections": choice["max_selections"],
    }
    if "chosen_entity_ids" in choice:
        result["chosen"] = list(choice["chosen_entity_ids"])
    if "mulligan_replace_entity_ids" in choice:
        result["replace"] = list(choice["mulligan_replace_entity_ids"])
    refs = set(result["candidates"])
    refs.update(result.get("chosen") or [])
    refs.update(result.get("replace") or [])
    if type(result.get("source")) is int:
        refs.add(result["source"])
    return _without_none(result), refs


def _semantic_change(
    event: dict[str, Any],
    change: dict[str, Any],
    entities: dict[int, dict[str, Any]],
    cards: _CardRegistry,
) -> dict[str, Any] | None:
    field = change["field"]
    entity_id = change.get("entity_id")
    before, after = change.get("before"), change.get("after")
    base: dict[str, Any] = {"side": event.get("actor")}
    if type(entity_id) is int and entity_id in entities:
        base["entity"] = entity_id
        base["card"] = cards.entity(entities[entity_id])
    if field in ("position", "cost", "cost_currency", "exhausted", "attacks_remaining", "turn"):
        return None
    if field == "health" and type(before) is int and type(after) is int:
        return {**base, "event": "damage" if after < before else "heal", "amount": abs(after - before)}
    if field in ("armor", "attack", "durability", "max_health"):
        return {**base, "event": f"{field}_change", "before": before, "after": after}
    if field == "dormant":
        return {**base, "event": "dormant_change", "before": before, "after": after}
    if field == "zone":
        return {**base, "event": "zone_change", "from": before, "to": after}
    for side in ("self", "opponent"):
        prefix = side + "_"
        if field.startswith(prefix):
            metric = field[len(prefix):]
            if metric in (
                "deck_count",
                "hand_count",
                "secret_count",
                "mana_available",
                "mana_max",
                "mana_used",
                "temporary_mana",
            ):
                return {
                    "side": side,
                    "event": "resource_change",
                    "resource": metric,
                    "before": before,
                    "after": after,
                }
    raise p.DecisionError(
        "strategy_state_incomplete",
        f"Compact LLM cannot safely compress public history field {field!r}.",
    )


def _history_event_rows(
    event: dict[str, Any],
    entities: dict[int, dict[str, Any]],
    cards: _CardRegistry,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    card_ids = list(event.get("card_ids") or [])
    current_entity_ids = [
        entity_id for entity_id in event.get("entity_ids") or [] if entity_id in entities
    ]

    def attach_cards(row: dict[str, Any]) -> dict[str, Any]:
        if row.get("card") is not None or row.get("cards") is not None:
            return row
        card_refs = [cards.static(card_id) for card_id in card_ids]
        if len(card_refs) == 1:
            row["card"] = card_refs[0]
        elif card_refs:
            row["cards"] = card_refs
        return row

    if event.get("action") is not None:
        action = compact_action(event["action"])
        row: dict[str, Any] = {
            "side": event.get("actor"),
            "event": "action",
            "action": action,
        }
        if len(current_entity_ids) == 1:
            row["entity"] = current_entity_ids[0]
        rows.append(_without_none(attach_cards(row)))
    kind = event.get("kind")
    if kind == "turn_started":
        rows.append({"side": event.get("actor"), "event": "turn_start"})
    elif kind == "entity_revealed":
        row = {"side": event.get("actor"), "event": "reveal"}
        if len(current_entity_ids) == 1:
            row["entity"] = current_entity_ids[0]
        zone_change = next(
            (change for change in event.get("changes") or [] if change.get("field") == "zone"),
            None,
        )
        if zone_change is not None:
            row["zone"] = zone_change.get("after")
        rows.append(_without_none(attach_cards(row)))
    elif kind == "public_change":
        for change in event.get("changes") or []:
            row = _semantic_change(event, change, entities, cards)
            if row is not None:
                rows.append(_without_none(attach_cards(row)))
    else:
        p.require(
            event.get("action") is not None,
            "strategy_state_incomplete",
            f"Compact LLM cannot safely compress history event {kind!r}.",
        )
    return rows


def _compact_history(
    policy_input: sp.PolicyInput,
    entities: dict[int, dict[str, Any]],
    cards: _CardRegistry,
    *,
    event_rows_fn: Callable[[dict[str, Any], dict[int, dict[str, Any]], _CardRegistry], list[dict[str, Any]]] = _history_event_rows,
) -> tuple[dict[str, Any], set[int]]:
    turn = policy_input.state["observation"].get("turn")
    events = list((policy_input.history or {}).get("events") or [])
    previous_turn: list[dict[str, Any]] = []
    current_turn: list[dict[str, Any]] = []
    refs: set[int] = set()
    for event in events:
        event_turn = event.get("turn")
        if type(turn) is int and type(event_turn) is int and event_turn < turn - 1:
            continue
        rows = event_rows_fn(event, entities, cards)
        target = current_turn if event_turn == turn else previous_turn
        target.extend(rows)
        for row in rows:
            if type(row.get("entity")) is int:
                refs.add(row["entity"])
            action = row.get("action")
            if type(action) is dict:
                refs.update(_action_entity_refs(action))
    mechanics = []
    observation = policy_input.state["observation"]
    for side in ("self", "opponent"):
        side_counters = observation[side].get("counters") or {}
        for key, value in side_counters.items():
            if key in _PLAYER_COUNTER_MECHANICS and type(value) is int:
                mechanics.append({
                    "scope": "turn",
                    "owner": side,
                    "key": key,
                    "value": value,
                })
        excavate_tier = side_counters.get("excavate_tier")
        if type(excavate_tier) is int and excavate_tier > 0:
            mechanics.append({
                "scope": "game",
                "owner": side,
                "key": "excavate_tier",
                "value": excavate_tier,
            })
        if any(key in side_counters for key, _ in _CTHUN_ABILITY_COUNTER_NAMES):
            mechanics.append({
                "scope": "game",
                "owner": side,
                "key": "cthun_abilities_used",
                "value": {
                    label: bool(side_counters.get(key))
                    for key, label in _CTHUN_ABILITY_COUNTER_NAMES
                },
            })
    return {
        "previous_turn": previous_turn,
        "current_turn": current_turn,
        "mechanics": mechanics,
    }, refs


def _collect_card_refs(value: Any) -> set[str]:
    refs: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "card" and isinstance(item, str):
                refs.add(item)
            elif key == "cards" and isinstance(item, list):
                refs.update(card for card in item if isinstance(card, str))
            else:
                refs.update(_collect_card_refs(item))
    elif isinstance(value, list):
        for item in value:
            refs.update(_collect_card_refs(item))
    return refs


def build_compact_request(
    policy_input: sp.PolicyInput,
    candidates: list[dict[str, Any]],
    *,
    adapter_evidence: dict[str, Any] | None = None,
    event_rows_fn: Callable[[dict[str, Any], dict[int, dict[str, Any]], _CardRegistry], list[dict[str, Any]]] = _history_event_rows,
    card_refs_fn: Callable[[Any], set[str]] = _collect_card_refs,
    filter_missing_history_refs: bool = False,
) -> CompactRequest:
    state = policy_input.state
    p.require(
        state["kind"] == "traditional",
        "UNSUPPORTED_ACTION",
        "Compact LLM requires a traditional player-view state.",
    )
    observation = state["observation"]
    evidence = _merge_evidence(policy_input, adapter_evidence)
    gaps: set[str] = set()
    compact_context = {
        "turn": observation.get("turn"),
        "phase": observation.get("phase"),
    }
    if type(evidence.get("format")) is str:
        compact_context["format"] = evidence["format"]
    else:
        gaps.add("context.format")
    if type(evidence.get("going_first")) is bool:
        compact_context["going_first"] = evidence["going_first"]
    else:
        gaps.add("context.going_first")
    classes = evidence.get("classes") or {}
    compact_classes: dict[str, dict[str, str]] = {}
    for side in ("self", "opponent"):
        compact_side = "me" if side == "self" else "opp"
        side_classes = classes.get(side) or {}
        compact_classes[side] = {}
        for key in ("original", "current"):
            if type(side_classes.get(key)) is str:
                compact_classes[side][key] = side_classes[key]
            else:
                gaps.add(f"state.{compact_side}.class.{key}")

    entities = {row["entity_id"]: row for row in observation.get("entities") or []}
    cards = _CardRegistry(state["card_catalog"].get("cards") or [])
    options = []
    option_refs: set[int] = set()
    compact_actions: set[bytes] = set()
    candidate_ids = []
    for index, row in enumerate(candidates):
        action = compact_action(row["action"])
        action_key = p.canonical(action)
        p.require(
            action_key not in compact_actions,
            "strategy_state_incomplete",
            "Two legal candidates became indistinguishable after compact encoding.",
        )
        compact_actions.add(action_key)
        option_refs.update(_action_entity_refs(action))
        options.append({"index": index, "action": action})
        candidate_ids.append(row["candidate_id"])

    legal_attack_sources = {
        row["action"].get("source_entity_id")
        for row in candidates
        if row["action"].get("kind") == "attack"
    }
    self_power_id = _single_entity_id(
        observation["self"].get("hero_power_entity_ids"),
        "friendly hero power",
    )
    opponent_power_id = _single_entity_id(
        observation["opponent"].get("hero_power_entity_ids"),
        "opponent hero power",
    )
    choice, choice_refs = _compact_choice(observation.get("choice"))
    history, history_refs = _compact_history(
        policy_input,
        entities,
        cards,
        event_rows_fn=event_rows_fn,
    )
    if filter_missing_history_refs:
        history_refs = {entity_id for entity_id in history_refs if entity_id in entities}

    required_refs = {
        observation["self"]["hero_entity_id"],
        self_power_id,
        observation["opponent"]["hero_entity_id"],
        opponent_power_id,
        *(observation["self"].get("hand_entity_ids") or []),
        *(observation["self"].get("board_entity_ids") or []),
        *(observation["self"].get("secret_entity_ids") or []),
        *(observation["opponent"].get("board_entity_ids") or []),
    }
    for side in ("self", "opponent"):
        weapon_id = observation[side].get("weapon_entity_id")
        if type(weapon_id) is int:
            required_refs.add(weapon_id)
    required_refs.update(option_refs)
    required_refs.update(choice_refs)
    required_refs.update(history_refs)
    pending = list(required_refs)
    while pending:
        entity_id = pending.pop()
        entity = entities.get(entity_id)
        p.require(
            entity is not None,
            "strategy_state_incomplete",
            f"Compact LLM entity reference {entity_id} is unresolved.",
        )
        for effect in entity.get("effects") or []:
            source_id = effect.get("source_entity_id")
            if type(source_id) is int and source_id not in required_refs:
                required_refs.add(source_id)
                pending.append(source_id)

    hero_power_evidence = evidence.get("hero_power") or {}
    self_power_evidence = hero_power_evidence.get(
        str(self_power_id),
        hero_power_evidence.get(self_power_id),
    )
    if type(self_power_evidence) is not dict:
        self_power_evidence = {}
    power_entity = entities[self_power_id]
    power_counters = power_entity.get("counters") or {}
    if type(power_counters.get("uses_this_turn")) is int:
        self_power_evidence.setdefault(
            "activations_this_turn",
            power_counters["uses_this_turn"],
        )
    hero_power_evidence = {**hero_power_evidence, str(self_power_id): self_power_evidence}
    for key in (
        "disabled",
        "activations_this_turn",
        "activations_this_game",
        "uses_remaining",
    ):
        expected = bool if key == "disabled" else int
        if type(self_power_evidence.get(key)) is not expected:
            gaps.add(f"entities.{self_power_id}.{key}")
    compact_entities = {
        str(entity_id): _compact_entity(
            entities[entity_id],
            cards=cards,
            legal_attack_sources=legal_attack_sources,
            hero_power_evidence=hero_power_evidence,
            gaps=gaps,
        )
        for entity_id in sorted(required_refs)
    }

    def board_parts(side: str) -> tuple[list[int], list[int]]:
        board, locations = [], []
        for entity_id in observation[side].get("board_entity_ids") or []:
            (locations if entities[entity_id]["card_type"] == "location" else board).append(entity_id)
        return board, locations

    self_board, self_locations = board_parts("self")
    opponent_board, opponent_locations = board_parts("opponent")
    self_deck = _compact_deck("self", observation["self"], evidence, cards)
    if self_deck["tracking"] != "exact":
        gaps.add("state.me.deck.remaining")
    me = {
        "class": compact_classes["self"],
        "hero": observation["self"]["hero_entity_id"],
        "hero_power": self_power_id,
        "hand": list(observation["self"].get("hand_entity_ids") or []),
        "hand_limit": observation["self"]["max_hand_slots"],
        "board": self_board,
        "board_limit": observation["self"]["max_board_slots"],
        "weapon": observation["self"].get("weapon_entity_id"),
        "locations": self_locations,
        "secrets": list(observation["self"].get("secret_entity_ids") or []),
        "graveyard": _graveyard_summary(
            observation["self"].get("graveyard_entity_ids"),
            entities,
            cards,
        ),
        "deck": self_deck,
        "resources": _compact_resources(observation["self"]),
    }
    opponent = {
        "class": compact_classes["opponent"],
        "hero": observation["opponent"]["hero_entity_id"],
        "hero_power": opponent_power_id,
        "board": opponent_board,
        "board_limit": observation["self"]["max_board_slots"],
        "weapon": observation["opponent"].get("weapon_entity_id"),
        "locations": opponent_locations,
        "public_graveyard": _graveyard_summary(
            observation["opponent"].get("graveyard_entity_ids"),
            entities,
            cards,
        ),
        "hand_count": _require_type(
            observation["opponent"].get("hand_count"),
            int,
            "opponent hand count",
        ),
        "secret_count": _require_type(
            observation["opponent"].get("secret_count"),
            int,
            "opponent secret count",
        ),
        "deck": _compact_deck("opponent", observation["opponent"], evidence, cards),
    }
    opp_resource_counters = deepcopy((observation["opponent"].get("resources") or {}).get("counters") or {})
    if opp_resource_counters:
        opponent["resources_other"] = opp_resource_counters
    request = {
        "context": compact_context,
        "state": {"me": _without_none(me), "opp": _without_none(opponent)},
        "entities": compact_entities,
        "cards": cards.cards,
        "history": history,
        "choice": choice,
        "options": options,
        "quality": {
            "status": "partial" if gaps else "complete",
            "gaps": sorted(gaps),
        },
    }
    card_refs = card_refs_fn(request)
    p.require(
        card_refs == set(cards.cards),
        "strategy_state_incomplete",
        "Compact LLM card references are not closed exactly.",
    )
    encoded = p.canonical(request)
    p.require(
        len(encoded) <= MAX_INPUT_BYTES,
        "PAYLOAD_TOO_LARGE",
        "Compact LLM request exceeds its hard size limit; candidates were not truncated.",
    )
    p.require(
        len(options) == len(candidates),
        "strategy_state_incomplete",
        "Compact LLM candidate set was truncated.",
    )
    p.require(
        choice is None or len(choice["candidates"]) == len(observation["choice"]["candidate_entity_ids"]),
        "strategy_state_incomplete",
        "Compact LLM choice candidates were truncated.",
    )
    return CompactRequest(request, tuple(candidate_ids), len(encoded))


class CompactResponsesClient:
    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        transport: Transport | None = None,
        diagnostics_dir: Path | None = None,
    ) -> None:
        parsed = urllib.parse.urlsplit(endpoint)
        p.require(
            parsed.scheme == "http"
            and parsed.hostname in ("127.0.0.1", "localhost")
            and parsed.username is None
            and parsed.password is None
            and parsed.port is not None,
            "INVALID_REQUEST",
            "Compact LLM endpoint must be loopback HTTP.",
        )
        p.require(bool(model), "INVALID_REQUEST", "LLM model must be non-empty.")
        self.endpoint = endpoint
        self.model = model
        self.transport = transport or self._http_transport
        self.transport_kind = "custom" if transport is not None else "http"
        self.diagnostics_dir = (
            private_store.private_directory(diagnostics_dir)
            if diagnostics_dir is not None
            else None
        )
        self._transport_diagnostics: dict[str, Any] = {}

    def _http_transport(self, payload: dict[str, Any], timeout_seconds: float) -> dict[str, Any]:
        request = urllib.request.Request(
            self.endpoint,
            data=p.canonical(payload),
            headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {os.environ['HS_LLM_API_KEY']}"} if os.environ.get("HS_LLM_API_KEY") else {})},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                body = response.read(MAX_RESPONSE_BYTES + 1)
                self._transport_diagnostics = {
                    "kind": "http",
                    "status": response.status,
                    "reason": response.reason,
                    "response_bytes": len(body),
                    "response_body": body.decode("utf-8", "replace"),
                }
        except (TimeoutError, socket.timeout) as error:
            self._transport_diagnostics = {"kind": "http", "error": "timeout"}
            raise LLMSelectionError("timeout", "LLM request timed out.") from error
        except urllib.error.HTTPError as error:
            error_body = error.read(4096)
            self._transport_diagnostics = {
                "kind": "http",
                "status": error.code,
                "reason": error.reason,
                "error_body": error_body.decode("utf-8", "replace"),
            }
            raise LLMSelectionError(f"http_{error.code}", "LLM endpoint rejected the request.") from error
        except urllib.error.URLError as error:
            if isinstance(error.reason, (TimeoutError, socket.timeout)):
                self._transport_diagnostics = {"kind": "http", "error": "timeout"}
                raise LLMSelectionError("timeout", "LLM request timed out.") from error
            self._transport_diagnostics = {
                "kind": "http",
                "error": "unavailable",
                "reason": str(error.reason),
            }
            raise LLMSelectionError("unavailable", "LLM endpoint is unavailable.") from error
        if len(body) > MAX_RESPONSE_BYTES:
            raise LLMSelectionError("response_too_large", "LLM response exceeded its byte limit.")
        try:
            value = json.loads(body.decode("utf-8"))
        except (UnicodeError, ValueError) as error:
            raise LLMSelectionError("invalid_json", "LLM response was not UTF-8 JSON.") from error
        if not isinstance(value, dict):
            raise LLMSelectionError("invalid_envelope", "LLM response envelope must be an object.")
        return value

    def _write_diagnostic(
        self,
        *,
        policy_input: sp.PolicyInput,
        tag: str,
        timeout_ms: int,
        payload: dict[str, Any],
        response: dict[str, Any] | None,
        output_texts: list[Any],
        selection: Any,
        elapsed_ms: float,
        error: LLMSelectionError | None,
    ) -> None:
        if self.diagnostics_dir is None:
            return
        path = self.diagnostics_dir / (
            f"llm-call-{policy_input.decision_seq:06d}-{time.time_ns()}.json"
        )
        record = {
            "schema_version": "compact_player_view_v1_diagnostic",
            "status": "failed" if error is not None else "completed",
            "decision_seq": policy_input.decision_seq,
            "phase": policy_input.state["observation"].get("phase"),
            "uncertainty_tag": tag,
            "endpoint": self.endpoint,
            "model": self.model,
            "timeout_ms": timeout_ms,
            "elapsed_ms": round(elapsed_ms, 1),
            "error": (
                {"code": error.code, "message": str(error)}
                if error is not None
                else None
            ),
            "transport": self._transport_diagnostics,
            "payload": payload,
            "response": response,
            "output_texts": output_texts,
            "parsed_selection": selection,
        }
        try:
            private_store.write(path, record)
        except Exception as diagnostic_error:
            lab_logging.warning(
                "compact_player_view_v1",
                "failed to persist LLM diagnostic",
                error_type=type(diagnostic_error).__name__,
                error_message=str(diagnostic_error),
                decision_seq=policy_input.decision_seq,
            )

    def select_compact(
        self,
        policy_input: sp.PolicyInput,
        request: CompactRequest,
        *,
        tag: str,
        timeout_ms: int,
    ) -> tuple[str, str, float]:
        payload = {
            "model": self.model,
            "input": [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "input_text",
                        "text": json.dumps(
                            request.value,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    }],
                },
            ],
            "reasoning": {"effort": "none"},
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "hearthstone_compact_pick",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "pick": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": len(request.index_to_candidate_id) - 1,
                            },
                            "reason": {"type": "string", "maxLength": 300},
                        },
                        "required": ["pick", "reason"],
                    },
                },
            },
        }
        started = time.perf_counter()
        response: dict[str, Any] | None = None
        texts: list[Any] = []
        selection: Any = None
        failure: LLMSelectionError | None = None
        self._transport_diagnostics = {"kind": self.transport_kind}
        try:
            response = self.transport(payload, timeout_ms / 1000.0)
            if not isinstance(response, dict):
                raise LLMSelectionError("invalid_envelope", "LLM response envelope must be an object.")
            texts = [
                content.get("text")
                for item in response.get("output") or []
                if isinstance(item, dict)
                for content in item.get("content") or []
                if isinstance(content, dict) and content.get("type") == "output_text"
            ]
            if len(texts) != 1 or not isinstance(texts[0], str):
                raise LLMSelectionError(
                    "missing_output",
                    "LLM response did not contain exactly one output_text.",
                )
            try:
                selection = p.loads(texts[0].encode("utf-8"), 8 * 1024)
            except p.DecisionError as error:
                raise LLMSelectionError(
                    "invalid_output",
                    "LLM output was not valid bounded JSON.",
                ) from error
            if set(selection) != {"pick", "reason"}:
                raise LLMSelectionError(
                    "invalid_output",
                    "LLM output fields did not match the fixed compact schema.",
                )
            pick, reason = selection["pick"], selection["reason"]
            if type(pick) is not int or not isinstance(reason, str):
                raise LLMSelectionError("invalid_output", "LLM output field types were invalid.")
            if not 0 <= pick < len(request.index_to_candidate_id):
                raise LLMSelectionError(
                    "candidate_not_offered",
                    "LLM selected an index outside the offered set.",
                )
            return (
                request.index_to_candidate_id[pick],
                " ".join(reason.split())[:300],
                (time.perf_counter() - started) * 1000.0,
            )
        except LLMSelectionError as error:
            failure = error
            raise
        except (TimeoutError, socket.timeout) as error:
            failure = LLMSelectionError("timeout", "LLM request timed out.")
            raise failure from error
        except OSError as error:
            failure = LLMSelectionError("unavailable", "LLM endpoint is unavailable.")
            raise failure from error
        finally:
            self._write_diagnostic(
                policy_input=policy_input,
                tag=tag,
                timeout_ms=timeout_ms,
                payload=payload,
                response=response,
                output_texts=texts,
                selection=selection,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                error=failure,
            )
