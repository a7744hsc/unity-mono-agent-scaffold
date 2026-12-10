"""Version 2 decision wire protocol; never authorizes game input."""

from copy import deepcopy
from functools import lru_cache
import hashlib
import secrets

from . import lab_logging, decision_protocol_v1 as v1, decision_contract_v2 as parts

FEATURES = ["observation.quality", "snapshot.guarded", "action.candidate_identity",
            "execution.updates", "connection.generations", "plan.intent_sequence"]
VERSION = "2.0"
REQUEST_BYTES, RESPONSE_BYTES, ACK_BYTES = v1.REQUEST_BYTES, v1.RESPONSE_BYTES, v1.ACK_BYTES
ROUTES = {"/v2/handshake": "hello", "/v2/decide": "decision_request", "/v2/events": "event"}


def new_id(prefix):
    return prefix + "-" + secrets.token_hex(16)


def ref(name):
    return {"$ref": "#/$defs/" + name}


def obj(properties, optional=()):
    return {"type": "object", "additionalProperties": False, "properties": properties,
            "required": [key for key in properties if key not in optional]}


def array(item, maximum=256):
    return {"type": "array", "items": item, "maxItems": maximum}


def nullable(item):
    return {"anyOf": [item, {"type": "null"}]}


@lru_cache(maxsize=1)
def schema():
    # Reuse field definitions, never translate v2 requests into v1 envelopes.
    defs = deepcopy(v1.validator().schema["$defs"])
    defs.update(deepcopy(parts.validator().schema["$defs"]))
    defs["observation"]["properties"]["phase"]["enum"] = [
        "mulligan", "main_action", "choice", "target", "option", "opponent_turn", "terminal"
    ]
    defs["choice"]["properties"]["kind"]["enum"] = ["mulligan", "general_single", "general_multi", "general_zero"]
    defs["choice"]["properties"]["max_selections"]["minimum"] = 0
    defs["choice"]["properties"]["chosen_entity_ids"] = ref("entity_ids")
    defs["action_kind"]["enum"] = sorted(set(defs["action_kind"]["enum"]) | {
        "select_target", "select_option", "select_entities", "confirm",
        "play_hero", "trade", "forge", "activate_ability", "concede",
    })
    defs["capabilities"]["properties"]["action_kinds"]["maxItems"] = 24
    defs["capabilities"]["properties"]["choice_kinds"] = {
        "type": "array",
        "items": {"enum": ["general_single", "general_multi", "general_zero"]},
        "uniqueItems": True,
        "maxItems": 3,
    }
    defs["capabilities"]["properties"]["targeted_minion_supported"] = {"type": "boolean"}
    defs["catalog"]["properties"]["cards"]["maxItems"] = 2048
    defs["graveyard_entity_ids"] = {"type": "array", "items": ref("entity_id"), "uniqueItems": True, "maxItems": 256}
    defs["self_player"]["properties"]["graveyard_entity_ids"] = nullable(ref("graveyard_entity_ids"))
    defs["opponent_player"]["properties"]["graveyard_entity_ids"] = nullable(ref("graveyard_entity_ids"))
    defs["entity"]["properties"]["position"]["maximum"] = 255
    defs["observation"]["properties"]["entities"]["maxItems"] = 512
    defs["self_player"]["properties"]["max_board_slots"]["minimum"] = 0
    defs["self_player"]["properties"]["max_hand_slots"]["minimum"] = 0
    ident, count = ref("Id"), {"type": "integer", "minimum": 1, "maximum": 9007199254740991}
    text = {"type": "string", "maxLength": 8192}
    action_variants = deepcopy(defs["action"]["oneOf"])
    for variant in action_variants:
        variant["properties"]["branch_id"] = ident
        variant["properties"]["payment"] = array(obj({"currency": ref("token"), "amount": ref("counter")}), 16)
        if variant["properties"]["kind"].get("enum") == ["play_minion", "play_location"]:
            variant["properties"]["target_entity_id"] = ref("nullable_entity_id")
        if variant["properties"]["kind"].get("const") == "play_weapon":
            variant["properties"]["kind"] = {"enum": ["play_weapon", "play_hero"]}
        if variant["properties"]["kind"].get("const") == "choose":
            variant["properties"]["entity_ids"]["maxItems"] = 32
            variant["properties"]["ordered"] = {"type": "boolean"}
    defs["GameAction"] = {"oneOf": [*action_variants, obj({
        "kind": {"enum": ["select_target", "select_option", "confirm", "cancel", "trade", "forge",
                         "activate_ability", "buy", "sell", "refresh", "freeze", "upgrade", "pass_card"]},
        "interaction_id": nullable(ident), "source_entity_id": ref("nullable_entity_id"),
        "target_entity_id": ref("nullable_entity_id"), "option_id": nullable(ident),
        "quantity": {"type": "integer", "minimum": 0, "maximum": 32}
    }), obj({"kind": {"const": "select_entities"}, "interaction_id": ident,
             "entity_ids": ref("entity_ids"), "ordered": {"type": "boolean"}, "confirm": {"type": "boolean"}})]}
    defs["history_event"]["properties"]["action"] = nullable(ref("GameAction"))
    defs["ModePlayer"] = obj({
        "player_id": ref("entity_id"), "team_id": ref("nullable_entity_id"),
        "relation": {"enum": ["self", "opponent", "teammate", "other"]},
        "resources": array(obj({"currency": ref("token"), "amount": ref("nullable_int"),
                               "status": {"enum": ["known", "unknown", "not_applicable"]}}), 32),
        "zones": array(obj({"zone": {"enum": ["hand", "board", "shop", "deck", "graveyard", "secret", "choice", "hero", "hero_power"]},
            "visibility": {"enum": ["self", "public", "hidden"]}, "count": ref("nullable_counter"),
            "entity_ids": array(ref("entity_id"))}), 32)
    })
    defs["ModeEntity"] = obj({
        "entity_id": ref("entity_id"), "card_id": ref("card_id"), "card_type": ref("card_type"),
        "controller_player_id": ref("nullable_entity_id"), "owner_player_id": ref("nullable_entity_id"),
        "visibility": {"enum": ["self", "public"]}, "position": ref("nullable_counter"),
        "attributes": ref("attributes"), "keywords": nullable(array(ref("token"))),
        "effects": nullable(array(ref("effect"))), "counters": ref("counters")
    })
    defs["PartialFacts"] = obj({
        "model_state": nullable(ident), "self_playstate": nullable(ident), "opponent_playstate": nullable(ident),
        "input_permitted": {"type": ["boolean", "null"]}, "active_side": {"enum": ["self", "opponent", "none", "unknown"]},
        "choice_status": {"enum": ["known", "absent", "unknown"]},
        "choice": nullable(obj({"choice_id": ref("counter"), "kind": ident, "source_entity_id": ref("nullable_entity_id"),
            "min_selections": ref("counter"), "max_selections": ref("counter"),
            "candidate_entity_ids": array(ref("entity_id"), 256)})),
        "containers": array(obj({"name": ident, "status": ident, "rows": ref("counter"), "readable": ref("counter"),
                               "reasons": array({"type": "string", "maxLength": 256})}))
    })
    defs["GameState"] = {"oneOf": [
        obj({"kind": {"const": "traditional"}, "observation": ref("observation"), "card_catalog": ref("catalog"),
             "interaction_rules": ref("capabilities"), "own_starting_deck": array(obj({
                 "card_id": {"type": "string", "minLength": 1, "maxLength": 96},
                 "count": {"type": "integer", "minimum": 1, "maximum": 30},
                 "name": {"type": "string", "maxLength": 120},
                 "kind": {"type": "string", "minLength": 1, "maxLength": 32},
                 "cost": nullable({"type": "integer", "minimum": 0, "maximum": 255}),
                 "text": {"type": "string", "maxLength": 512},
             }), 30)}, optional=("own_starting_deck",)),
        obj({"kind": {"const": "partial"}, "phase": {"enum": [
            "menu", "loading", "connecting", "disconnected", "reconnecting", "match_ready", "mulligan",
            "main_action", "choice", "target", "option", "resolving", "opponent_turn", "terminal", "unknown"]},
            "turn": ref("nullable_counter"), "outcome": {"enum": ["win", "loss", "draw", None]}, "facts": ref("PartialFacts")}),
        obj({"kind": {"const": "mode"}, "client_state": {"enum": [
            "menu", "loading", "online", "reconnecting", "disconnected", "ended", "unknown"]},
            "phase": {"enum": ["draft", "recruit", "combat", "main_action", "choice", "target", "option", "resolving", "terminal", "unknown"]},
            "round": ref("nullable_counter"), "players": array(ref("ModePlayer"), 32),
            "entities": array(ref("ModeEntity"), 512), "interaction": nullable(obj({
                "interaction_id": ident, "kind": {"enum": ["target", "option", "single", "multiple", "ordered", "confirm"]},
                "source_entity_id": ref("nullable_entity_id"), "candidate_entity_ids": array(ref("entity_id")),
                "min_selections": ref("counter"), "max_selections": ref("counter"),
                "confirmation_required": {"type": "boolean"}, "cancellable": {"type": "boolean"}}))})
    ]}
    defs["GameContext"] = obj({
        "contract_id": ident, "snapshot_id": ident, "decision_context_id": nullable(ident),
        "observed_game_id": nullable(ident), "match_id": nullable(ident), "controller_session_id": ident,
        "connection_generation": count, "client_build": {"type": "string", "minLength": 1, "maxLength": 128},
        "mode": {"enum": ["normal_practice", "expert_practice", "constructed", "arena", "brawl", "adventure", "battlegrounds", "mercenaries", "unknown"]},
        "rules_version": {"type": "string", "minLength": 1, "maxLength": 128},
        "decision_fingerprint": ref("Digest")
    })
    defs["Candidate"] = obj({"candidate_id": ident, "action": ref("GameAction")})
    defs["GameSnapshot"] = obj({
        "context": ref("GameContext"), "state": ref("GameState"), "legal_actions": array(ref("Candidate"), 4096),
        "history": ref("history"), "quality": ref("ObservationQuality"), "consistency": ref("SnapshotConsistency"),
        "control": ref("ControlBinding")
    })
    defs["ObservationResult"] = obj({
        "result": {"enum": ["decision", "observation", "incomplete", "technical_failure"]},
        "snapshot": ref("GameSnapshot"), "error_code": nullable(ident)
    })
    defs["ExecutionRecord"] = obj({
        "receipt": ref("ExecutionReceipt"), "updates": array(ref("ExecutionUpdate")),
        "view": obj({"execution_id": ident, "match_id": ident, "receipt_sha256": ref("Digest"),
            "revision": {"type": "integer", "minimum": 0}, "facts": ref("ExecutionFacts"),
            "evidence_refs": ref("Evidence"), "observation_refs": ref("Refs")})
    })
    defs["MatchEnd"] = obj({"match_id": ident, "outcome": {"enum": ["win", "loss", "draw"]},
                            "observation_ref": ident})
    defs["PlanReport"] = obj({"request_id": ident, "decision_id": ident,
        "status": {"enum": ["executed", "interrupted", "wait", "stop"]}, "code": ident,
        "steps": array(obj({"step_id": ident, "execution_id": nullable(ident),
            "outcome": {"enum": ["executed", "not_dispatched", "unknown", "skipped"]}, "code": ident}), 8)})
    defs["EventPayload"] = {"oneOf": [ref("ObservationResult"), ref("ExecutionRecord"), ref("MatchEnd"), ref("PlanReport")]}
    base = {"schema_version": {"const": VERSION}, "message_type": None}

    def message(name, fields):
        defs[name] = obj({**base, "message_type": {"const": name}, **fields})

    feature_list = {"type": "array", "items": {"enum": FEATURES}, "uniqueItems": True, "maxItems": len(FEATURES)}
    message("hello", {"request_id": ident, "versions": array({"type": "string"}, 4), "features": feature_list,
                      "schema_sha256": ref("Digest"), "max_message_bytes": {"type": "integer", "minimum": 1024, "maximum": REQUEST_BYTES}})
    message("welcome", {"request_id": ident, "contract_id": ident, "version": {"const": VERSION},
                        "features": feature_list, "schema_sha256": ref("Digest"),
                        "max_message_bytes": {"type": "integer", "minimum": 1024, "maximum": REQUEST_BYTES}})
    message("decision_request", {"request_id": ident, "contract_id": ident, "decision_seq": count,
        "decision_budget_ms": {"type": "integer", "minimum": 1, "maximum": 60000},
        "plan_budget_ms": {"type": "integer", "minimum": 1, "maximum": 60000},
        "max_actions": {"type": "integer", "minimum": 1, "maximum": 8}, "payload": ref("ObservationResult")})
    defs["PlanStep"] = obj({"step_id": ident, "candidate_id": nullable(ident), "action": ref("GameAction")})
    message("decision_response", {"request_id": ident, "contract_id": ident, "decision_context_id": ident,
        "decision_id": ident, "status": {"enum": ["act", "wait", "stop"]}, "actions": array(ref("PlanStep"), 8),
        "wait_ms": {"type": "integer", "minimum": 0, "maximum": 1000}, "reason": text})
    message("event", {"contract_id": ident, "event_id": ident, "sequence": count, "payload": ref("EventPayload")})
    message("ack", {"contract_id": ident, "event_id": ident, "payload_sha256": ref("Digest"),
                    "execution_id": nullable(ident), "revision": {"type": ["integer", "null"], "minimum": 0}})
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "Shared adapter and strategy v2 protocol",
            "$defs": defs, "oneOf": [ref(name) for name in (
                "hello", "welcome", "decision_request", "decision_response", "event", "ack")]}


@lru_cache(maxsize=1)
def validator():
    schema_value = schema()
    cls = type(v1.validator())
    cls.check_schema(schema_value)
    return cls(schema_value)


def digest(value):
    return hashlib.sha256(v1.canonical(value)).hexdigest()


def fingerprint():
    return digest(schema())


from collections import OrderedDict

_VALIDATED_CACHE: OrderedDict[tuple[str, bytes], bool] = OrderedDict()
_VALIDATED_CACHE_MAX = 1024


def _cache_has(kind: str, digest_bytes: bytes) -> bool:
    key = (kind, digest_bytes)
    if key in _VALIDATED_CACHE:
        _VALIDATED_CACHE.move_to_end(key)
        return True
    return False


def _cache_put(kind: str, digest_bytes: bytes) -> None:
    key = (kind, digest_bytes)
    _VALIDATED_CACHE[key] = True
    _VALIDATED_CACHE.move_to_end(key)
    while len(_VALIDATED_CACHE) > _VALIDATED_CACHE_MAX:
        _VALIDATED_CACHE.popitem(last=False)


def _inline_refs(node, defs):
    if isinstance(node, dict):
        if set(node) == {"$ref"} and isinstance(node["$ref"], str) and node["$ref"].startswith("#/$defs/"):
            target = node["$ref"].split("#/$defs/", 1)[1]
            return _inline_refs(defs[target], defs)
        return {k: _inline_refs(v, defs) for k, v in node.items()}
    if isinstance(node, list):
        return [_inline_refs(item, defs) for item in node]
    return node


@lru_cache(maxsize=64)
def _kind_validator(kind):
    base = validator()
    defs = schema()["$defs"]
    inlined = _inline_refs(defs[kind], defs)
    return type(base)(inlined)


@lru_cache(maxsize=16)
def _envelope_validator(kind):
    base = validator()
    defs = deepcopy(schema()["$defs"])
    env = deepcopy(defs[kind])
    if "payload" in env.get("properties", {}):
        env["properties"]["payload"] = {"type": "object"}
    inlined = _inline_refs(env, defs)
    return type(base)(inlined)


def _validate_v2_observation_semantics(observation, *, complete=True):
    p = v1
    p.require(observation["state_hash"] in (p.state_hash(observation), lab_logging.v2_state_hash(observation)),
              "INVALID_REQUEST", "Decision state hash changed.")
    entities = {entity["entity_id"]: entity for entity in observation["entities"]}
    p.require(len(entities) == len(observation["entities"]), "INVALID_REQUEST", "Entity IDs must be unique.")
    p.require(list(entities) == sorted(entities), "INVALID_REQUEST", "Entity table must be sorted by entity ID.")
    referenced = set()
    for side in ("self", "opponent"):
        player = observation[side]
        for key, zone in (("hero_entity_id", "hero"), ("weapon_entity_id", "weapon")):
            ids = [] if player[key] is None else [player[key]]
            for entity_id in ids:
                row = entities.get(entity_id)
                p.require(row is not None and row["controller"] == side and row["zone"] == zone and row["card_type"] == zone,
                          "INVALID_REQUEST", "Hero or weapon reference does not match the player and zone.")
                referenced.add(entity_id)
        for key, zone in (("hero_power_entity_ids", "hero_power"), ("board_entity_ids", "play"),
                          ("hand_entity_ids", "hand"), ("secret_entity_ids", "secret"), ("graveyard_entity_ids", "graveyard")):
            for index, entity_id in enumerate(player.get(key) or []):
                row = entities.get(entity_id)
                p.require(row is not None and row["controller"] == side and row["zone"] == zone and entity_id not in referenced,
                          "INVALID_REQUEST", "A zone reference is missing, duplicated or belongs to another side.")
                if zone in ("hand", "play"):
                    p.require(row["position"] == index, "INVALID_REQUEST", "Zone order and entity position disagree.")
                if zone == "hero_power":
                    p.require(row["card_type"] == "hero_power", "INVALID_REQUEST", "Hero-power zone contains another card type.")
                referenced.add(entity_id)
        p.require(len(player["board_entity_ids"]) <= observation["self"]["max_board_slots"] if side == "self" else True,
                  "INVALID_REQUEST", "Friendly board exceeds its known capacity.")
        if side == "self":
            p.require(len(player["hand_entity_ids"]) <= player["max_hand_slots"], "INVALID_REQUEST", "Friendly hand exceeds capacity.")
        for entity in entities.values():
            if entity["controller"] == "opponent":
                p.require(entity["visibility"] == "public" and entity["zone"] not in ("hand", "secret"),
                          "INVALID_REQUEST", "Opponent hidden identities cannot enter a strategy observation.")
    if observation["phase"] in ("option", "choice"):
        for entity_id, row in entities.items():
            if row["controller"] == "self" and row["zone"] == "choice":
                referenced.add(entity_id)
    choice = observation["choice"]
    if observation["phase"] in ("mulligan", "choice"):
        p.require(choice is not None, "INVALID_REQUEST", "A decision phase needs its exact current choice.")
        if observation["phase"] == "mulligan":
            p.require(choice["kind"] == "mulligan", "INVALID_REQUEST", "Choice kind and phase disagree.")
        else:
            p.require(choice["kind"] in ("general_single", "general_multi", "general_zero"),
                      "INVALID_REQUEST", "Choice kind and phase disagree.")
    else:
        p.require(choice is None, "INVALID_REQUEST", "This phase must not contain a pending choice.")
    if choice is not None:
        p.require(0 <= choice["min_selections"] <= choice["max_selections"], "INVALID_REQUEST", "Invalid choice cardinality.")
        if choice["kind"] in ("mulligan", "general_single"):
            p.require(choice["max_selections"] <= len(choice["candidate_entity_ids"]), "INVALID_REQUEST", "Invalid choice cardinality.")
        if choice["kind"] == "general_single":
            p.require(choice["min_selections"] == choice["max_selections"] == 1, "UNSUPPORTED_ACTION", "Invalid general_single bounds.")
        for entity_id in choice["candidate_entity_ids"]:
            row = entities.get(entity_id)
            if choice["kind"] == "mulligan":
                p.require(row is not None and row["controller"] == "self" and row["zone"] == "hand",
                          "INVALID_REQUEST", "Mulligan candidate must be a current visible friendly hand card.")
            else:
                p.require(row is not None,
                          "INVALID_REQUEST", "Choice candidate must be a current player-visible entity.")
            referenced.add(entity_id)
        if "chosen_entity_ids" in choice:
            p.require(len(set(choice["chosen_entity_ids"])) == len(choice["chosen_entity_ids"]),
                      "INVALID_REQUEST", "Duplicate chosen entity IDs.")
        if "mulligan_replace_entity_ids" in choice:
            p.require(choice["kind"] == "mulligan" and
                      set(choice["mulligan_replace_entity_ids"]) <= set(choice["candidate_entity_ids"]),
                      "INVALID_REQUEST", "Mulligan UI marks must refer only to current replaceable starting cards.")
        p.require(choice["source_entity_id"] is None or choice["source_entity_id"] in entities,
                  "INVALID_REQUEST", "Choice source must be player-known.")
    p.require(referenced == set(entities), "INVALID_REQUEST", "Unreferenced current entities must not leak into observations.")
    if complete and observation["phase"] not in ("terminal", "opponent_turn"):
        for side in ("self", "opponent"):
            hero = entities[observation[side]["hero_entity_id"]]["attributes"]
            p.require(all(hero[key] is not None for key in ("health", "max_health", "armor")),
                      "strategy_state_incomplete", "Current hero health and armor must be known before strategy calls.")
        p.require(observation["self"]["resources"]["mana_available"] is not None or observation["phase"] == "mulligan",
                  "strategy_state_incomplete", "Friendly current usable resources are unavailable.")
        for entity in entities.values():
            if entity["zone"] in ("hand", "play", "hero_power", "choice", "weapon"):
                p.require(entity["keywords"] is not None and entity["effects"] is not None,
                          "strategy_state_incomplete", "Relevant current keywords/effects have not been verified.")
                if entity["card_type"] == "minion":
                    p.require(all(entity["attributes"][key] is not None for key in ("attack", "health", "max_health")),
                              "strategy_state_incomplete", "Relevant minion stats are unavailable.")
            if entity["controller"] == "self" and entity["zone"] in ("hand", "hero_power"):
                p.require(entity["attributes"]["cost"] is not None and entity["attributes"]["cost_currency"] is not None,
                          "strategy_state_incomplete", "Playable card cost/currency is unavailable.")
    return entities


def validate_v2_observation(observation, *, complete=True):
    p = v1
    if not lab_logging.should_skip_jsonschema():
        errors = _kind_validator("observation").iter_errors(observation)
        p.require(next(errors, None) is None, "INVALID_REQUEST", "Invalid player-view observation.")
    return _validate_v2_observation_semantics(observation, complete=complete)


def validate_arena_starting_deck(rows, mode):
    p = v1
    p.require(mode == "arena" and type(rows) is list and 1 <= len(rows) <= 30,
              "INVALID_V2_CONTRACT", "Starting deck context is only supported for Arena.")
    ids, total = set(), 0
    for row in rows:
        p.require(type(row) is dict and set(row) == {"card_id", "count", "name", "kind", "cost", "text"},
                  "INVALID_V2_CONTRACT", "Invalid Arena starting-deck row.")
        p.require(type(row["card_id"]) is str and 1 <= len(row["card_id"]) <= 96 and row["card_id"] not in ids
                  and type(row["count"]) is int and 1 <= row["count"] <= 30
                  and type(row["name"]) is str and len(row["name"]) <= 120
                  and type(row["kind"]) is str and 1 <= len(row["kind"]) <= 32
                  and (row["cost"] is None or type(row["cost"]) is int and 0 <= row["cost"] <= 255)
                  and type(row["text"]) is str and len(row["text"]) <= 512,
                  "INVALID_V2_CONTRACT", "Invalid or duplicate Arena starting-deck card.")
        ids.add(row["card_id"])
        total += row["count"]
    p.require(total == 30, "INVALID_V2_CONTRACT", "Arena starting deck must contain exactly 30 own main-deck cards.")


def _validate_v2_semantics(value, kind):
    p = v1
    if kind == "GameSnapshot":
        for name, field in (("ObservationQuality", "quality"), ("SnapshotConsistency", "consistency"),
                            ("ControlBinding", "control")):
            parts._validate_semantics(name, value[field])
        context, control = value["context"], value["control"]
        p.require(all(context[key] == control[key] for key in (
            "observed_game_id", "match_id", "controller_session_id", "connection_generation")),
            "MATCH_CHANGED", "Snapshot context and control binding disagree.")
        ids = [row["candidate_id"] for row in value["legal_actions"]]
        actions = [p.canonical(row["action"]) for row in value["legal_actions"]]
        p.require(len(set(ids)) == len(ids) and len(set(actions)) == len(actions),
                  "INVALID_V2_CONTRACT", "Candidate IDs and semantics must be unique.")
        if value["state"]["kind"] == "traditional":
            observation = value["state"]["observation"]
            _validate_v2_observation_semantics(observation, complete=value["quality"]["state"] == "sufficient")
            if "own_starting_deck" in value["state"]:
                validate_arena_starting_deck(value["state"]["own_starting_deck"], context["mode"])
        elif value["state"]["kind"] == "partial":
            p.require(value["quality"]["state"] != "sufficient", "INVALID_V2_CONTRACT", "Partial state is not a complete decision.")
        else:
            _validate_v2_semantics(value["state"], "GameState")
        p.require(context["decision_fingerprint"] == snapshot_fingerprint(value), "STATE_STALE",
                  "Snapshot fingerprint does not bind state and complete action semantics.")
        for candidate in value["legal_actions"]:
            p.require(candidate["candidate_id"] == candidate_id(context, candidate["action"]), "STATE_STALE",
                      "Candidate identity is not bound to this decision context.")
    elif kind == "ObservationResult":
        _validate_v2_semantics(value["snapshot"], "GameSnapshot")
        snapshot = value["snapshot"]
        for name, field in (("ObservationQuality", "quality"), ("SnapshotConsistency", "consistency"),
                            ("ControlBinding", "control")):
            parts._validate_semantics(name, snapshot[field])
        expected = {"state": "sufficient", "legal_actions": "complete", "adapter": "ready", "decision": "required"}
        blockers = [dim for dim, req in expected.items() if snapshot["quality"][dim] != req]
        if snapshot["consistency"]["status"] != "coherent":
            blockers.append("consistency")
        if snapshot["control"]["status"] not in ("confirmed", "authorized_existing"):
            blockers.append("control")
        if value["result"] == "decision":
            p.require(not blockers and snapshot["context"]["decision_context_id"] is not None and
                      snapshot["legal_actions"], "INVALID_V2_CONTRACT", "Incomplete observations cannot request decisions.")
        else:
            p.require(snapshot["context"]["decision_context_id"] is None, "INVALID_V2_CONTRACT", "Only decisions have candidate authority.")
    elif kind == "ExecutionRecord":
        parts._validate_semantics("ExecutionReceipt", value["receipt"])
        for upd in value["updates"]:
            parts._validate_semantics("ExecutionUpdate", upd)
        parts._validate_semantics("ExecutionFacts", value["view"]["facts"])
        p.require(parts.execution_view(value["receipt"], value["updates"]) == value["view"],
                  "INVALID_V2_CONTRACT", "Execution view differs from its immutable history.")
    elif kind == "GameState" and value["kind"] == "mode":
        entities = {row["entity_id"]: row for row in value["entities"]}
        players = {row["player_id"]: row for row in value["players"]}
        p.require(len(entities) == len(value["entities"]) and len(players) == len(value["players"]),
                  "INVALID_V2_CONTRACT", "Mode player/entity identities must be unique.")
        for player in players.values():
            for resource in player["resources"]:
                p.require((resource["amount"] is not None) == (resource["status"] == "known"),
                          "INVALID_V2_CONTRACT", "Unknown or inapplicable resources cannot acquire a numeric default.")
            for zone in player["zones"]:
                p.require(zone["visibility"] != "hidden" or not zone["entity_ids"],
                          "INVALID_V2_CONTRACT", "Hidden zones expose counts, not hidden card identities.")
                p.require(len(set(zone["entity_ids"])) == len(zone["entity_ids"]) and all(
                    entity_id in entities for entity_id in zone["entity_ids"]),
                    "INVALID_V2_CONTRACT", "Mode zones must reference unique player-known entities.")
        for entity in entities.values():
            p.require(all(entity[key] is None or entity[key] in players for key in ("controller_player_id", "owner_player_id")),
                      "INVALID_V2_CONTRACT", "Mode entity ownership references an unknown player.")
        interaction = value["interaction"]
        if interaction is not None:
            p.require(0 <= interaction["min_selections"] <= interaction["max_selections"] <= len(interaction["candidate_entity_ids"]) and
                      all(entity_id in entities for entity_id in interaction["candidate_entity_ids"]),
                      "INVALID_V2_CONTRACT", "Interaction cardinality or visible candidate identity is invalid.")
    elif kind == "decision_request":
        _validate_v2_semantics(value["payload"], "ObservationResult")
        p.require(value["payload"]["result"] == "decision" and value["contract_id"] ==
                  value["payload"]["snapshot"]["context"]["contract_id"], "INVALID_REQUEST", "Decision has no matching contract.")
    elif kind == "event":
        payload = value["payload"]
        _validate_v2_semantics(payload, "ExecutionRecord" if "receipt" in payload else "ObservationResult" if "snapshot" in payload else
                               "PlanReport" if "steps" in payload else "MatchEnd")


def validate(value, kind):
    p = v1
    defs = schema()["$defs"]
    p.require(kind in defs, "INVALID_V2_CONTRACT", "Unknown shared v2 type.")
    if lab_logging.should_skip_jsonschema():
        try:
            raw_bytes = p.canonical(value)
            digest_bytes = hashlib.sha256(raw_bytes).digest()
            if _cache_has(kind, digest_bytes):
                return value
            _validate_v2_semantics(value, kind)
            _cache_put(kind, digest_bytes)
        except Exception as err:
            lab_logging.dump_error_json(f"v2_protocol.{kind}", value, err, schema_kind=kind)
            if isinstance(err, p.DecisionError):
                raise
            raise p.DecisionError("INVALID_V2_CONTRACT", f"Invalid shared v2 {kind}: {err}") from err
        return value
    raw_bytes = p.canonical(value)
    digest_bytes = hashlib.sha256(raw_bytes).digest()
    if _cache_has(kind, digest_bytes):
        return value
    if kind in ("decision_request", "event") and isinstance(value, dict) and isinstance(value.get("payload"), dict):
        payload = value["payload"]
        p_kind = (
            "ObservationResult" if kind == "decision_request"
            else "ExecutionRecord" if "receipt" in payload
            else "ObservationResult" if "snapshot" in payload
            else "PlanReport" if "steps" in payload
            else "MatchEnd"
        )
        env_err = next(_envelope_validator(kind).iter_errors(value), None)
        p.require(env_err is None, "INVALID_V2_CONTRACT", f"Invalid shared v2 {kind}.")
        validate(payload, p_kind)
        if kind == "decision_request":
            p.require(payload["result"] == "decision" and value["contract_id"] ==
                      payload["snapshot"]["context"]["contract_id"], "INVALID_REQUEST", "Decision has no matching contract.")
        _cache_put(kind, digest_bytes)
        return value
    error = next(_kind_validator(kind).iter_errors(value), None)
    p.require(error is None, "INVALID_V2_CONTRACT", f"Invalid shared v2 {kind}.")
    _validate_v2_semantics(value, kind)
    _cache_put(kind, digest_bytes)
    return value


def snapshot_fingerprint(snapshot):
    state = deepcopy(snapshot["state"])
    if state["kind"] == "traditional":
        state["observation"] = lab_logging.strip_volatile_observation_fields(state["observation"])
        state["card_catalog"]["cards"] = sorted(state["card_catalog"]["cards"], key=lambda row: row["card_id"])
    context = snapshot["context"]
    control = snapshot["control"]
    return digest({"state": state, "history": snapshot["history"], "quality": snapshot["quality"],
        "consistency": {key: snapshot["consistency"][key] for key in ("method", "status", "checks")},
        "control": {key: control[key] for key in ("status", "start_execution_id", "checks", "unresolved_execution_ids")},
        "actions": sorted(
        (row["action"] for row in snapshot["legal_actions"]), key=v1.canonical),
        "identity": {key: context[key] for key in ("contract_id", "observed_game_id", "match_id",
                    "controller_session_id", "connection_generation", "mode", "rules_version", "client_build")}})


def candidate_id(context, action):
    return "candidate-" + digest({"context": context, "action": action})[:48]


def validate_response(response, request):
    validate(response, "decision_response")
    snapshot = request["payload"]["snapshot"]
    v1.require(response["request_id"] == request["request_id"] and
        response["contract_id"] == request["contract_id"] and
        response["decision_context_id"] == snapshot["context"]["decision_context_id"],
        "STATE_STALE", "Response belongs to another request, connection or snapshot.")
    steps = response["actions"]
    v1.require(len(steps) <= request["max_actions"] and len({step["step_id"] for step in steps}) == len(steps),
               "INVALID_RESPONSE", "Plan exceeds its limit or duplicates step identity.")
    v1.require(bool(steps) == (response["status"] == "act") and
               (response["status"] == "wait" or response["wait_ms"] == 0),
               "INVALID_RESPONSE", "Decision status and action/wait payload disagree.")
    if steps:
        v1.require(any(row == {"candidate_id": steps[0]["candidate_id"], "action": steps[0]["action"]}
                       for row in snapshot["legal_actions"]), "ACTION_NOT_OFFERED", "First action is not the exact offered candidate.")
        v1.require(all(step["candidate_id"] is None for step in steps[1:]), "INVALID_RESPONSE",
                   "Future steps are semantic intents, not future candidate IDs.")
    return response


if __name__ == "__main__":
    print(v1.canonical(schema()).decode())
