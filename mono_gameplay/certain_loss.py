"""Proven unavoidable loss from the current player-visible observation.

This is not a board simulator. Missing, null, or conflicting reads stay unknown and
do not count as a loss. A true result means ending the turn cannot avoid lethal
from enemy minions that the current tags say can attack the hero next turn.
"""

from __future__ import annotations

from typing import Any

# Live concede stays off. The proof remains callable for tests.
ENABLED = False


def live_certain_loss(
    observation: dict[str, Any],
    legal_actions: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not ENABLED:
        return None
    return proven_certain_loss(observation, legal_actions)


def proven_certain_loss(
    observation: dict[str, Any],
    legal_actions: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if observation.get("phase") != "main_action" or observation.get("active_side") != "self":
        return None
    game_actions = [action for action in legal_actions if action.get("kind") != "concede"]
    if [action.get("kind") for action in game_actions] != ["end_turn"]:
        return None

    entities = {row.get("entity_id"): row for row in observation.get("entities") or ()}
    self_side = observation.get("self") or {}
    opponent = observation.get("opponent") or {}
    hero = entities.get(self_side.get("hero_entity_id"))
    if hero is None or hero.get("zone") != "hero":
        return None
    attrs = hero.get("attributes") or {}
    health, armor = attrs.get("health"), attrs.get("armor")
    if type(health) is not int or type(armor) is not int or health < 0 or armor < 0:
        return None
    effective_hp = health + armor
    if effective_hp <= 0:
        return None
    keywords = hero.get("keywords")
    if not isinstance(keywords, list) or "immune" in keywords:
        return None
    secrets = self_side.get("secret_entity_ids")
    if not isinstance(secrets, list) or secrets:
        return None

    if not _board_allows_face(entities, self_side.get("board_entity_ids"), friendly=True):
        return None
    enemy_attack = _enemy_face_attack(entities, opponent.get("board_entity_ids"))
    if enemy_attack is None or enemy_attack < effective_hp:
        return None
    return {
        "reason": "unavoidable_enemy_minion_face_attack",
        "self_effective_hp": effective_hp,
        "enemy_face_attack": enemy_attack,
    }


def _board_allows_face(entities: dict, ids: Any, *, friendly: bool) -> bool:
    if not isinstance(ids, list):
        return False
    for eid in ids:
        entity = entities.get(eid)
        if entity is None:
            return False
        keywords = entity.get("keywords")
        if not isinstance(keywords, list):
            return False
        dormant = (entity.get("attributes") or {}).get("dormant")
        if "taunt" in keywords and dormant is not True:
            return False
        if not friendly and entity.get("card_type") not in ("minion", "location"):
            return False
    return True


def _enemy_face_attack(entities: dict, ids: Any) -> int | None:
    if not isinstance(ids, list):
        return None
    if not _board_allows_face(entities, ids, friendly=False):
        return None
    total = 0
    for eid in ids:
        entity = entities[eid]
        if entity.get("card_type") != "minion":
            continue
        attrs = entity.get("attributes") or {}
        counters = entity.get("counters") or {}
        attack = attrs.get("attack")
        if (
            type(attack) is not int
            or attack < 0
            or attrs.get("dormant") is not False
            or counters.get("cant_attack_raw") != 0
            or counters.get("cannot_attack_heroes_raw") != 0
        ):
            return None
        # Freeze still blocks the controller's next attack. Count one attack even with windfury.
        if "frozen" not in (entity.get("keywords") or ()):
            total += attack
    return total
