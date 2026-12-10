"""Version 1 decision messages and shared JSON/schema validation."""

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

from mono_probe.process import ProbeError

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "docs/decision-protocol-v1.schema.json"
REQUEST_BYTES = 2 * 1024 * 1024
RESPONSE_BYTES = 64 * 1024
ACK_BYTES = 8 * 1024


class DecisionError(ProbeError):
    pass


def require(condition, code, message):
    if not condition:
        raise DecisionError(code, message)


def canonical(value):
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as error:
        raise DecisionError("INVALID_RESPONSE", "Message is not finite UTF-8 JSON data.") from error


def loads(body, limit=RESPONSE_BYTES):
    require(type(body) is bytes and len(body) <= limit, "PAYLOAD_TOO_LARGE", "JSON body exceeded its byte limit.")

    def pairs(rows):
        result = {}
        for key, value in rows:
            require(key not in result, "INVALID_RESPONSE", "Duplicate JSON object key.")
            result[key] = value
        return result

    def invalid_constant(_):
        raise DecisionError("INVALID_RESPONSE", "Non-finite JSON numbers are not allowed.")

    try:
        return json.loads(body.decode("utf-8"), object_pairs_hook=pairs, parse_constant=invalid_constant)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise DecisionError("INVALID_RESPONSE", "Response must be a complete UTF-8 JSON document.") from error


@lru_cache(maxsize=1)
def validator():
    try:
        from jsonschema import Draft202012Validator, validators
    except ModuleNotFoundError as error:
        raise DecisionError("decision_dependency_missing", "Install mono_gameplay/decision-requirements.txt in the local environment.") from error
    schema = loads(SCHEMA_PATH.read_bytes(), REQUEST_BYTES)
    Draft202012Validator.check_schema(schema)
    types = Draft202012Validator.TYPE_CHECKER.redefine("integer", lambda _, value: type(value) is int)
    types = types.redefine("number", lambda _, value: type(value) in (int, float) and math.isfinite(value))
    return validators.extend(Draft202012Validator, type_checker=types)(schema)


def validate(value, kind=None):
    require(type(value) is dict, "INVALID_RESPONSE", "Strategy message must be an object.")
    if kind is not None:
        require(value.get("message_type") == kind, "INVALID_RESPONSE", "Unexpected strategy message type.")
    error = next(validator().iter_errors(value), None)
    require(error is None, "INVALID_RESPONSE", "Message does not satisfy the fixed strategy v1 schema.")
    canonical(value)
    return value


def state_hash(observation):
    projection = {key: value for key, value in observation.items() if key not in (
        "observation_id", "observed_at_ms", "state_hash", "remaining_time_ms")}
    return hashlib.sha256(canonical(projection)).hexdigest()


def validate_history(history):
    events = history["events"]
    if not events:
        require(history["from_seq"] == history["to_seq"] == 0, "INVALID_REQUEST", "An empty history uses zero sequence boundaries.")
    else:
        seqs = [row["seq"] for row in events]
        require(seqs == list(range(history["from_seq"], history["to_seq"] + 1)),
                "INVALID_REQUEST", "History must be a contiguous, ordered event window.")


def validate_observation(observation, *, complete=True):
    v = validator()
    errors = v.evolve(schema={"$ref": "#/$defs/observation", "$defs": v.schema["$defs"]}).iter_errors(observation)
    require(next(errors, None) is None, "INVALID_REQUEST", "Invalid player-view observation.")
    require(observation["state_hash"] == state_hash(observation), "INVALID_REQUEST", "Decision state hash changed.")
    entities = {entity["entity_id"]: entity for entity in observation["entities"]}
    require(len(entities) == len(observation["entities"]), "INVALID_REQUEST", "Entity IDs must be unique.")
    require(list(entities) == sorted(entities), "INVALID_REQUEST", "Entity table must be sorted by entity ID.")
    referenced = set()
    for side in ("self", "opponent"):
        player = observation[side]
        for key, zone in (("hero_entity_id", "hero"), ("weapon_entity_id", "weapon")):
            ids = [] if player[key] is None else [player[key]]
            for entity_id in ids:
                row = entities.get(entity_id)
                require(row is not None and row["controller"] == side and row["zone"] == zone and row["card_type"] == zone,
                        "INVALID_REQUEST", "Hero or weapon reference does not match the player and zone.")
                referenced.add(entity_id)
        for key, zone in (("hero_power_entity_ids", "hero_power"), ("board_entity_ids", "play"),
                          ("hand_entity_ids", "hand"), ("secret_entity_ids", "secret"), ("graveyard_entity_ids", "graveyard")):
            for index, entity_id in enumerate(player.get(key) or []):
                row = entities.get(entity_id)
                require(row is not None and row["controller"] == side and row["zone"] == zone and entity_id not in referenced,
                        "INVALID_REQUEST", "A zone reference is missing, duplicated or belongs to another side.")
                if zone in ("hand", "play"):
                    require(row["position"] == index, "INVALID_REQUEST", "Zone order and entity position disagree.")
                if zone == "hero_power":
                    require(row["card_type"] == "hero_power", "INVALID_REQUEST", "Hero-power zone contains another card type.")
                referenced.add(entity_id)
        require(len(player["board_entity_ids"]) <= observation["self"]["max_board_slots"] if side == "self" else True,
                "INVALID_REQUEST", "Friendly board exceeds its known capacity.")
        if side == "self":
            require(len(player["hand_entity_ids"]) <= player["max_hand_slots"], "INVALID_REQUEST", "Friendly hand exceeds capacity.")
        for entity in entities.values():
            if entity["controller"] == "opponent":
                require(entity["visibility"] == "public" and entity["zone"] not in ("hand", "secret"),
                        "INVALID_REQUEST", "Opponent hidden identities cannot enter a strategy observation.")
    choice = observation["choice"]
    if observation["phase"] in ("mulligan", "choice"):
        require(choice is not None, "INVALID_REQUEST", "A decision phase needs its exact current choice.")
        require(choice["kind"] == ("mulligan" if observation["phase"] == "mulligan" else "general_single"),
                "INVALID_REQUEST", "Choice kind and phase disagree.")
    else:
        require(choice is None, "INVALID_REQUEST", "This phase must not contain a pending choice.")
    if choice is not None:
        require(0 <= choice["min_selections"] <= choice["max_selections"] <= len(choice["candidate_entity_ids"]),
                "INVALID_REQUEST", "Invalid choice cardinality.")
        if choice["kind"] == "general_single":
            require(choice["min_selections"] == choice["max_selections"] == 1, "UNSUPPORTED_ACTION", "Only GENERAL single choices are supported.")
        for entity_id in choice["candidate_entity_ids"]:
            row = entities.get(entity_id)
            require(row is not None and row["controller"] == "self" and row["zone"] in ("hand", "choice"),
                    "INVALID_REQUEST", "Choice candidate must be a current visible friendly card.")
            referenced.add(entity_id)
        if "mulligan_replace_entity_ids" in choice:
            require(choice["kind"] == "mulligan" and
                    set(choice["mulligan_replace_entity_ids"]) <= set(choice["candidate_entity_ids"]),
                    "INVALID_REQUEST", "Mulligan UI marks must refer only to current replaceable starting cards.")
        require(choice["source_entity_id"] is None or choice["source_entity_id"] in entities,
                "INVALID_REQUEST", "Choice source must be player-known.")
    require(referenced == set(entities), "INVALID_REQUEST", "Unreferenced current entities must not leak into observations.")
    if complete and observation["phase"] not in ("terminal", "opponent_turn"):
        for side in ("self", "opponent"):
            hero = entities[observation[side]["hero_entity_id"]]["attributes"]
            require(all(hero[key] is not None for key in ("health", "max_health", "armor")),
                    "strategy_state_incomplete", "Current hero health and armor must be known before strategy calls.")
        require(observation["self"]["resources"]["mana_available"] is not None or observation["phase"] == "mulligan",
                "strategy_state_incomplete", "Friendly current usable resources are unavailable.")
        for entity in entities.values():
            if entity["zone"] in ("hand", "play", "hero_power", "choice", "weapon"):
                require(entity["keywords"] is not None and entity["effects"] is not None,
                        "strategy_state_incomplete", "Relevant current keywords/effects have not been verified.")
                if entity["card_type"] == "minion":
                    require(all(entity["attributes"][key] is not None for key in ("attack", "health", "max_health")),
                            "strategy_state_incomplete", "Relevant minion stats are unavailable.")
            if entity["controller"] == "self" and entity["zone"] in ("hand", "hero_power"):
                require(entity["attributes"]["cost"] is not None and entity["attributes"]["cost_currency"] is not None,
                        "strategy_state_incomplete", "Playable card cost/currency is unavailable.")
    return entities


def check_action(action, observation, capabilities, *, proposed=False):
    entities = {row["entity_id"]: row for row in observation["entities"]}
    kind = action["kind"]
    require(kind in capabilities["action_kinds"], "UNSUPPORTED_ACTION", "Action is not an enabled capability.")
    source = entities.get(action.get("source_entity_id"))
    target_id = action.get("target_entity_id")
    if target_id is not None:
        require(target_id in entities, "INVALID_RESPONSE", "Action target was not in the player-known observation.")
    if kind in ("play_minion", "play_weapon", "play_location", "activate_location", "attack", "cast_spell", "hero_power"):
        require(source is not None and source["controller"] == "self", "INVALID_RESPONSE", "Action source must be a known friendly entity.")
    if kind in ("play_minion", "play_location"):
        expected_type = "minion" if kind == "play_minion" else "location"
        require(source["zone"] == "hand" and source["card_type"] == expected_type,
                "INVALID_RESPONSE", "Placement source is not the exact friendly hand card type.")
        placement = action["placement"]
        side = placement.get("side", "self")
        require(side in ("self", "opponent") and (side == "self" or kind == "play_minion"),
                "UNSUPPORTED_ACTION", "Only the verified minion actor supports opposing-side placement.")
        require(side in capabilities.get("placement_sides", ["self"]), "UNSUPPORTED_ACTION",
                "The requested placement side has no advertised actor.")
        require(placement["mode"] in capabilities["placement_modes"], "UNSUPPORTED_ACTION", "Placement mode has no verified actor.")
        if placement["mode"] == "before_entity":
            require(placement["entity_id"] in observation[side]["board_entity_ids"],
                    "INVALID_RESPONSE", "Placement anchor is not on the selected side's board.")
    elif kind == "play_weapon":
        require(source["zone"] == "hand" and source["card_type"] == "weapon",
                "INVALID_RESPONSE", "Weapon source must be a friendly hand weapon.")
    elif kind == "activate_location":
        require(source["zone"] == "play" and source["card_type"] == "location",
                "INVALID_RESPONSE", "Location activation requires the current friendly battlefield entity.")
        if target_id is not None:
            require(entities[target_id]["card_type"] in ("minion", "hero") and
                    entities[target_id]["zone"] in ("play", "hero"), "UNSUPPORTED_ACTION",
                    "Only current public minion/hero location targets are supported.")
    elif kind == "attack":
        require(source["card_type"] in capabilities["attack_sources"] and source["zone"] in ("play", "hero"),
                "UNSUPPORTED_ACTION", "Attack source type is not enabled.")
        require(entities[target_id]["controller"] == "opponent" and entities[target_id]["zone"] in ("play", "hero"),
                "INVALID_RESPONSE", "Ordinary attacks need an opposing public target.")
    elif kind == "cast_spell":
        require(source["zone"] == "hand" and source["card_type"] == "spell", "INVALID_RESPONSE", "Spell source is not a friendly hand spell.")
    elif kind == "hero_power":
        require(source["zone"] == "hero_power" and source["card_type"] == "hero_power",
                "INVALID_RESPONSE", "Power source is not the exact friendly power entity.")
    elif kind in ("choose", "mulligan"):
        choice = observation["choice"]
        require(choice is not None and action["choice_id"] == choice["choice_id"],
                "INVALID_RESPONSE", "Choice ID is not the current friendly packet.")
        selected = action["entity_ids"] if kind == "choose" else action["replace_entity_ids"]
        require(set(selected) <= set(choice["candidate_entity_ids"]), "INVALID_RESPONSE", "Selected entity is not a current choice candidate.")
        if kind == "choose":
            require(choice["kind"] in capabilities["choice_kinds"], "UNSUPPORTED_ACTION", "Choice kind is not enabled.")
        else:
            mode = "replace_subset" if selected else "keep_all"
            require(choice["kind"] == "mulligan" and mode in capabilities["mulligan_modes"],
                    "UNSUPPORTED_ACTION", "Mulligan mode is not enabled.")
    if not proposed:
        if observation["choice"] is not None:
            require(kind == ("mulligan" if observation["choice"]["kind"] == "mulligan" else "choose"),
                    "INVALID_REQUEST", "A mandatory choice excludes normal actions.")
        else:
            require(observation["phase"] == "main_action" and observation["active_side"] == "self",
                    "INVALID_REQUEST", "Normal actions require the friendly main-action phase.")


def validate_request(value):
    validate(value, "decision_request")
    observation = value["observation"]
    entities = validate_observation(observation)
    catalog = {row["card_id"]: row for row in value["card_catalog"]["cards"]}
    require(len(catalog) == len(value["card_catalog"]["cards"]), "INVALID_REQUEST", "Catalog IDs must be unique.")
    card_ids = {row["card_id"] for row in entities.values()}
    for row in entities.values():
        card_ids.update(effect["card_id"] for effect in row["effects"] or [] if effect["card_id"] is not None)
        for effect in row["effects"] or []:
            require(effect["source_entity_id"] is None or effect["source_entity_id"] in entities,
                    "INVALID_REQUEST", "Effect source must be known or null, never a hidden entity.")
    card_ids.update(row["card_id"] for row in observation["self"]["initial_deck"] or [])
    for event in value["history"]["events"]:
        card_ids.update(event["card_ids"])
    require(card_ids <= catalog.keys(), "strategy_state_incomplete", "Relevant card definitions are missing.")
    require(all(catalog[row["card_id"]]["card_type"] == row["card_type"] for row in entities.values()),
            "INVALID_REQUEST", "Catalog type and current entity type disagree.")
    validate_history(value["history"])
    require(len(canonical(value)) <= REQUEST_BYTES, "PAYLOAD_TOO_LARGE", "Request body is too large.")
    for action in value["action_candidates"]:
        check_action(action, observation, value["capabilities"])
    previous = value["previous_execution"]
    if previous is not None:
        validate_report(previous)
        require((previous["session_id"], previous["match_id"]) == (value["session_id"], value["match_id"]),
                "MATCH_CHANGED", "Previous execution belongs to another match.")
    return value


def validate_response(value, request):
    validate(value, "decision_response")
    require(value["request_id"] == request["request_id"] and value["observation_id"] == request["observation"]["observation_id"],
            "STATE_STALE", "Response does not belong to the outstanding observation.")
    steps = value["actions"]
    require(len(steps) <= request["limits"]["max_actions"], "INVALID_RESPONSE", "Response exceeds the requested action limit.")
    require(len({step["step_id"] for step in steps}) == len(steps), "INVALID_RESPONSE", "Step IDs cannot repeat.")
    require(value["wait_ms"] <= request["limits"]["max_wait_ms"], "INVALID_RESPONSE", "Wait exceeds the local bound.")
    if value["execution_mode"] == "validated_sequence":
        require(request["capabilities"]["sequence_supported"], "UNSUPPORTED_ACTION", "Sequences are disabled.")
    if steps:
        require(steps[0]["action"] in request["action_candidates"], "ACTION_NOT_OFFERED", "First action was not offered by this observation.")
    for index, step in enumerate(steps):
        action = step["action"]
        check_action(action, request["observation"], request["capabilities"], proposed=index > 0)
        if action["kind"] in ("mulligan", "choose"):
            require(len(steps) == 1, "INVALID_RESPONSE", "Choice and mulligan must be isolated single actions.")
        if action["kind"] in ("end_turn", "concede", "cast_spell", "hero_power", "play_weapon", "play_location", "activate_location"):
            require(index == len(steps) - 1, "INVALID_RESPONSE", "Phase-ending or card-effect actions must terminate the plan.")
    return value


def validate_report(value, response=None):
    validate(value, "execution_report")
    validate_history(value["history"])
    if value["last_observation"] is not None:
        validate_observation(value["last_observation"], complete=False)
    steps = value["step_results"]
    require(len({row["step_id"] for row in steps}) == len(steps), "INVALID_RESPONSE", "Report step IDs cannot repeat.")
    if response is not None:
        require(value["request_id"] == response["request_id"] and value["decision_id"] == response["decision_id"],
                "INVALID_RESPONSE", "Report and decision identity disagree.")
        require([{"step_id": row["step_id"], "action": row["action"]} for row in steps] == response["actions"],
                "INVALID_RESPONSE", "Report must retain every original step and action in order.")
    interrupted = False
    for row in steps:
        outcome = row["outcome"]
        if interrupted:
            require(outcome == "skipped", "INVALID_RESPONSE", "No step may execute after an unconfirmed prefix.")
        if outcome in ("not_dispatched", "effect_unknown", "cleanup_unconfirmed", "skipped"):
            interrupted = True
        if outcome in ("effect_confirmed", "commit_confirmed"):
            require(row["code"] == "OK" and row["before_observation_id"] is not None,
                    "INVALID_RESPONSE", "Confirmed steps need their original observation and success code.")
    if value["status"] == "completed":
        require(not interrupted, "INVALID_RESPONSE", "Unconfirmed steps cannot form a completed plan.")
    return value


def validate_end(value):
    validate(value, "match_end")
    validate_history(value["history"])
    if value["last_observation"] is not None:
        validate_observation(value["last_observation"], complete=False)
        if value["terminated"]:
            require(value["last_observation"]["phase"] == "terminal", "INVALID_REQUEST", "A final observation must actually be terminal.")
    return value


def new_observation(value, observation_id, observed_at_ms):
    result = deepcopy(value)
    result.update(observation_id=observation_id, observed_at_ms=observed_at_ms)
    result["state_hash"] = state_hash(result)
    return result
