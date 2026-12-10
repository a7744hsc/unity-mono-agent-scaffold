"""Deck-family requirements shared by Policy descriptors, schedulers, and Game Service."""

from copy import deepcopy
from typing import Any

from . import decision_protocol_v1 as p


CANNON_WARRIOR_FAMILY = "cannon_warrior"


def cannon_warrior_config(config: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(config)
    result.update(
        deck_family=CANNON_WARRIOR_FAMILY,
        requires_expected_deck_id=True,
    )
    return result


def require_expected_deck_id(
    policy_marker: dict[str, Any] | None,
    expected_deck_id: str | None,
) -> dict[str, Any] | None:
    if policy_marker is None:
        return None
    config = policy_marker.get("config") or {}
    p.require(type(config) is dict, "INVALID_REQUEST", "Policy marker config must be an object.")
    required = config.get("requires_expected_deck_id")
    p.require(
        required in (None, False, True),
        "INVALID_REQUEST",
        "Policy deck-binding requirement must be boolean.",
    )
    if required is not True:
        return None
    family = config.get("deck_family")
    p.require(
        type(family) is str and bool(family),
        "INVALID_REQUEST",
        "Deck-bound Policy marker must declare deck_family.",
    )
    p.require(
        type(expected_deck_id) is str and expected_deck_id.isdigit(),
        "INVALID_REQUEST",
        f"Policy deck_family={family} requires an explicit decimal expected_deck_id before Start.",
    )
    return {
        "deck_family": family,
        "expected_deck_id": expected_deck_id,
    }
