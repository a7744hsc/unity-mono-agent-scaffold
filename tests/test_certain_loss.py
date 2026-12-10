from mono_gameplay import certain_loss
from mono_gameplay.certain_loss import proven_certain_loss


def _observation(**overrides):
    hero = {
        "entity_id": 10,
        "card_type": "hero",
        "controller": "self",
        "zone": "hero",
        "keywords": [],
        "attributes": {"health": 5, "armor": 0, "dormant": False},
    }
    attacker = {
        "entity_id": 41,
        "card_type": "minion",
        "controller": "opponent",
        "zone": "play",
        "keywords": [],
        "attributes": {"attack": 5, "health": 2, "dormant": False},
        "counters": {"cant_attack_raw": 0, "cannot_attack_heroes_raw": 0},
    }
    observation = {
        "phase": "main_action",
        "active_side": "self",
        "entities": [hero, attacker],
        "self": {"hero_entity_id": 10, "board_entity_ids": [], "secret_entity_ids": []},
        "opponent": {"board_entity_ids": [41]},
    }
    observation.update(overrides)
    return observation


def test_live_path_stays_off_even_when_the_position_is_proven():
    assert certain_loss.ENABLED is False
    assert certain_loss.live_certain_loss(_observation(), [{"kind": "end_turn"}]) is None


def test_exact_end_turn_and_proven_face_attack_is_certain_loss():
    proof = proven_certain_loss(_observation(), [{"kind": "end_turn"}])
    assert proof == {
        "reason": "unavoidable_enemy_minion_face_attack",
        "self_effective_hp": 5,
        "enemy_face_attack": 5,
    }


def test_concede_candidate_does_not_hide_the_proof():
    actions = [{"kind": "end_turn"}, {"kind": "concede"}]
    assert proven_certain_loss(_observation(), actions) is not None


def test_any_other_legal_action_is_not_certain_loss():
    actions = [{"kind": "end_turn"}, {"kind": "cast_spell"}]
    assert proven_certain_loss(_observation(), actions) is None


def test_missing_hero_attack_restriction_stays_unknown():
    observation = _observation()
    observation["entities"][1]["counters"].pop("cannot_attack_heroes_raw")
    assert proven_certain_loss(observation, [{"kind": "end_turn"}]) is None


def test_freeze_is_not_next_turn_damage_and_windfury_is_not_multiplied():
    frozen = _observation()
    frozen["entities"][1]["keywords"] = ["frozen"]
    assert proven_certain_loss(frozen, [{"kind": "end_turn"}]) is None

    windfury = _observation()
    windfury["entities"][1]["attributes"]["attack"] = 3
    windfury["entities"][1]["keywords"] = ["windfury"]
    assert proven_certain_loss(windfury, [{"kind": "end_turn"}]) is None


def test_friendly_taunt_or_secret_blocks_the_claim():
    taunt = _observation()
    taunt["entities"].append({
        "entity_id": 31,
        "card_type": "minion",
        "keywords": ["taunt"],
        "attributes": {"dormant": False},
    })
    taunt["self"]["board_entity_ids"] = [31]
    assert proven_certain_loss(taunt, [{"kind": "end_turn"}]) is None

    secret = _observation()
    secret["self"]["secret_entity_ids"] = [70]
    assert proven_certain_loss(secret, [{"kind": "end_turn"}]) is None
