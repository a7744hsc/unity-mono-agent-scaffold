"""Complete player-view game frames, event windows, and completeness gates."""

from copy import deepcopy
from dataclasses import dataclass, field
import secrets
import time

from . import decision_protocol_v1 as p


FIRE_TURN_COUNTER = "fire_spell_played_this_turn"


def fire_spell_played_this_turn(observation: dict) -> bool | None:
    value = ((observation.get("self") or {}).get("counters") or {}).get(FIRE_TURN_COUNTER)
    return bool(value) if type(value) is int and value in (0, 1) else None


def volcano_condition(entity: dict) -> dict | None:
    if (entity["card_id"] != "CATA_584" or entity["card_type"] != "location"
            or entity["controller"] != "self" or entity["zone"] not in ("hand", "play")):
        return None
    powered_up = entity["counters"].get("powered_up")
    known = type(powered_up) is int and powered_up in (0, 1)
    return {
        "entity_id": entity["entity_id"], "zone": entity["zone"],
        "powered_up": powered_up if known else None,
        "damage_hint": (6 if powered_up else 3) if known else None,
    }


@dataclass(frozen=True)
class PendingObservation:
    binding: dict
    phase: dict
    state_code: str
    field_quality: dict
    missing: list
    source: str
    outcome: str | None = None


@dataclass(frozen=True)
class Frame:
    observation: dict
    catalog: dict
    candidates: list
    capabilities: dict
    binding: dict
    actor_bindings: dict = field(default_factory=dict)
    outcome: str | None = None
    observation_complete: bool = True

    def checked(self):
        require_complete(self)
        return self


class TurnFireEvidence:
    """Derive a turn-local answer from native spell counts and matched submissions."""

    def __init__(self):
        self.turn: int | None = None
        self.last_total: int | None = None
        self.clear_through: int | None = None
        self.fire_seen = False
        self.pending: tuple[int, int, int, bool] | None = None

    @staticmethod
    def _count(observation: dict, key: str) -> int | None:
        value = observation["self"]["counters"].get(key)
        return value if type(value) is int and value >= 0 else None

    def submitted(self, before: dict, action: dict) -> None:
        self.pending = None
        if action["kind"] != "cast_spell" or before["active_side"] != "self":
            return
        source_id = action["source_entity_id"]
        if source_id not in before["self"]["hand_entity_ids"]:
            return
        source = next((entity for entity in before["entities"] if entity["entity_id"] == source_id), None)
        if source is None or source["controller"] != "self" or source["card_type"] != "spell":
            return
        school = source["counters"].get("is_fire_spell")
        total = self._count(before, "spells_played_this_game")
        if total is not None and type(school) is int and school in (0, 1):
            self.pending = (before["turn"], source_id, total, bool(school))

    def observe(self, observation: dict) -> bool | None:
        turn = observation["turn"]
        if turn != self.turn:
            self.turn = turn
            self.last_total = self.clear_through = None
            self.fire_seen = False
        if self.pending is not None and self.pending[0] != turn:
            self.pending = None
        if observation["active_side"] != "self":
            return None
        total = self._count(observation, "spells_played_this_game")
        if total is None:
            return None
        if self.last_total is not None and total < self.last_total:
            self.pending = None
            self.clear_through = None
            self.fire_seen = False
        self.last_total = total
        if self.clear_through is None and not self.fire_seen and self._count(observation, "cards_played_this_turn") == 0:
            self.clear_through = total
        if self.pending is not None:
            _, entity_id, prior_total, is_fire = self.pending
            if total < prior_total or total > prior_total + 1:
                self.pending = None
            elif total == prior_total + 1 and entity_id not in observation["self"]["hand_entity_ids"]:
                self.pending = None
                self.fire_seen |= is_fire
                if not is_fire and self.clear_through == prior_total:
                    self.clear_through = total
        return True if self.fire_seen else False if total == self.clear_through else None


def require_complete(frame):
    p.require(isinstance(frame, Frame), "PHASE_INTERRUPTED",
              "The client is waiting or its visible fields are incomplete; no decision or dispatch.")
    p.require(frame.observation_complete, "strategy_state_incomplete", "Only a verified complete player-view frame may enter a model request.")
    p.validate_observation(frame.observation)
    request = request_for(frame, "validation-session", "validation-match", 1,
                          {"from_seq": 0, "to_seq": 0, "events": []})
    if frame.observation["phase"] in ("main_action", "mulligan", "choice"):
        p.validate_request(request)
    return frame


def action_route(action, frame):
    """Choose a backend family without creating a reader, ledger or input."""
    if action["kind"] == "end_turn":
        return "endturn"
    if action["kind"] == "choose" and frame.actor_bindings.get("choice_ui"):
        return "rewind_choice"
    return "gameplay_actors"


def request_for(frame, session_id, match_id, decision_seq, history, previous=None, model_state=None,
                *, decision_budget_ms=10000, max_actions=8, plan_budget_ms=30000):
    remaining = frame.observation["remaining_time_ms"]
    if remaining is not None:
        p.require(remaining > 1100, "EXPIRED", "Not enough known decision time remains.")
        decision_budget_ms = min(decision_budget_ms, remaining - 1000)
        plan_budget_ms = min(plan_budget_ms, remaining - 1000)
    return {"schema_version": "1.0", "message_type": "decision_request",
        "request_id": "request-" + secrets.token_hex(16), "session_id": session_id, "match_id": match_id,
        "decision_seq": decision_seq, "mode": frame.binding.get("practice_mode", "normal_practice"),
        "client_build": frame.binding["client_build"], "decision_budget_ms": decision_budget_ms,
        "limits": {"max_actions": max_actions, "plan_budget_ms": plan_budget_ms, "max_wait_ms": 1000},
        "capabilities": deepcopy(frame.capabilities), "observation": deepcopy(frame.observation),
        "card_catalog": deepcopy(frame.catalog), "action_candidates": deepcopy(frame.candidates),
        "history": deepcopy(history), "previous_execution": deepcopy(previous), "model_state": model_state}


class History:
    def __init__(self):
        self.events = []
        self.cards = {}

    def append(self, frame, kind, actor, entity_ids=(), card_ids=(), action=None, changes=()):
        event = {"seq": self.events[-1]["seq"] + 1 if self.events else 1, "turn": frame.observation["turn"],
            "observed_at_ms": frame.observation["observed_at_ms"], "observation_id": frame.observation["observation_id"],
            "kind": kind, "actor": actor, "entity_ids": list(entity_ids), "card_ids": sorted(set(card_ids)),
            "action": deepcopy(action), "changes": deepcopy(list(changes))}
        self.events.append(event)

    def observed(self, previous, current, action=None):
        for frame in (previous, current):
            self.cards.update((row["card_id"], deepcopy(row)) for row in frame.catalog["cards"])
        before, after = previous.observation, current.observation
        old = {row["entity_id"]: row for row in before["entities"]}
        new = {row["entity_id"]: row for row in after["entities"]}
        if action is not None:
            ids = [action[key] for key in ("source_entity_id", "target_entity_id")
                   if action.get(key) is not None]
            changes = []
            for entity_id in ids:
                if entity_id in old and entity_id in new and old[entity_id]["zone"] != new[entity_id]["zone"]:
                    changes.append({"entity_id": entity_id, "field": "zone",
                                    "before": old[entity_id]["zone"], "after": new[entity_id]["zone"]})
            self.append(current, "action_effect", "self", ids, [old[i]["card_id"] for i in ids if i in old], action, changes)
        elif before["state_hash"] != after["state_hash"]:
            if before["turn"] != after["turn"]:
                self.append(current, "turn_started", after["active_side"], changes=[
                    {"entity_id": None, "field": "turn", "before": before["turn"], "after": after["turn"]}])
            for entity_id in sorted(old.keys() | new.keys()):
                left, right = old.get(entity_id), new.get(entity_id)
                known = right or left
                changes = []
                if left is None or right is None:
                    changes.append({"entity_id": entity_id, "field": "zone",
                        "before": left["zone"] if left else None, "after": right["zone"] if right else None})
                else:
                    for key in ("zone", "position", "card_id", "controller"):
                        if left[key] != right[key]:
                            changes.append({"entity_id": entity_id, "field": key, "before": left[key], "after": right[key]})
                    for key in left["attributes"]:
                        if left["attributes"][key] != right["attributes"][key]:
                            changes.append({"entity_id": entity_id, "field": key,
                                "before": left["attributes"][key], "after": right["attributes"][key]})
                if changes:
                    self.append(current, "entity_revealed" if left is None else "public_change",
                        known["controller"], [entity_id], [known["card_id"]], changes=changes)
            for side in ("self", "opponent"):
                changes = []
                for key in ("hand_count", "secret_count", "deck_count", "fatigue"):
                    if before[side].get(key) != after[side].get(key):
                        changes.append({"entity_id": None, "field": side + "_" + key,
                            "before": before[side].get(key), "after": after[side].get(key)})
                for key in before[side]["resources"]:
                    if key != "counters" and before[side]["resources"][key] != after[side]["resources"][key]:
                        changes.append({"entity_id": None, "field": side + "_" + key,
                            "before": before[side]["resources"][key], "after": after[side]["resources"][key]})
                if changes:
                    self.append(current, "public_change", side, changes=changes)

    def window(self):
        rows = self.events[-256:]
        return {"from_seq": rows[0]["seq"] if rows else 0, "to_seq": rows[-1]["seq"] if rows else 0,
                "events": deepcopy(rows)}


def from_request(request, *, binding=None):
    """For validated offline replay only; never establishes ownership of a live client."""
    p.validate_request(request)
    return Frame(deepcopy(request["observation"]), deepcopy(request["card_catalog"]),
                 deepcopy(request["action_candidates"]), deepcopy(request["capabilities"]),
                 binding or {"client_build": request["client_build"], "source": "synthetic_replay"})


def unavailable_live(reason, evidence):
    from mono_probe.error_log import emit
    emit("strategy_state_incomplete", findings=[{"category": "data_gap", "code": reason,
         "severity": "error", "path": "$.game_observation"}],
         evidence={"source": evidence, "game_input_sent": False})
    raise p.DecisionError("strategy_state_incomplete",
                          "The live strategy completeness profile is unavailable; no model request or game action.")


CAPABILITIES = {"action_kinds": ["mulligan", "play_minion", "play_weapon", "play_location", "activate_location",
                               "attack", "cast_spell", "hero_power", "choose", "end_turn"],
    "placement_modes": ["rightmost", "before_entity"], "mulligan_modes": ["keep_all"], "choice_kinds": ["general_single"],
    "attack_sources": ["minion", "hero"], "sequence_supported": True, "targeted_minion_supported": False}


def from_components(result, *, client_build, source_path, locale):
    from .bridge.runtime import cleanup_confirmed
    from . import capture_analysis
    p.require(result.get("status") == "captured" and result.get("original_process_alive") is True and
              result.get("cleanup_confirmed") is True and cleanup_confirmed(result.get("cleanup", {})),
              "CLEANUP_UNCONFIRMED", "Partial read or cleanup is unconfirmed.")
    snapshot = result["observed"]["bridge"]["snapshot"]
    parts = snapshot["components"]
    phase = parts["phase"]["data"] if parts["phase"]["status"] == "captured" else None
    p.require(phase is not None and type(phase.get("local_player_id")) is int and phase["local_player_id"] > 0 and
              phase.get("match_epoch_sha256"), "strategy_state_incomplete", "The current local phase and epoch are unavailable.")
    p.require(phase["game_type_raw"] == 1, "MATCH_CHANGED", "Only the owned Normal-AI profile is supported.")
    choice = phase["choices"]
    if choice is not None and phase["response"]["name"] == "CHOICE":
        p.require(choice.get("player_id") == phase["local_player_id"], "MATCH_CHANGED",
                  "The mandatory choice is not bound to the current local player.")
        p.require(choice.get("choice_type_name") in ("MULLIGAN", "GENERAL"), "UNSUPPORTED_ACTION",
                  "The current mandatory choice kind needs a separate handler.")
    for name in ("dynamic", "hand", "public_board", "legal_options"):
        part = parts[name]
        if part["status"] == "captured":
            epoch = part["data"].get("match_epoch_sha256")
            p.require(epoch is None or epoch == phase["match_epoch_sha256"],
                      "MATCH_CHANGED", "Components belong to different matches.")
            scene = (part["data"].get("scene") or {}).get("current_raw")
            p.require(scene is None or scene == phase["scene_raw"],
                      "MATCH_CHANGED", "Components belong to different scenes.")
    classification = capture_analysis.classify(snapshot)
    quality = capture_analysis.component_quality(snapshot)
    binding = {"client_build": client_build, "target": result["target"], "epoch": phase["match_epoch_sha256"]}
    missing = deepcopy(classification["missing"])
    missing.extend(name + ":" + row["status"] for name, row in quality["containers"].items()
                   if row["status"] not in ("complete", "not_present"))
    pending = PendingObservation(binding, deepcopy(phase), classification["state_code"], quality,
                                 missing, source_path)
    if classification["state_code"] == "TERMINAL_OBSERVED":
        pair = (phase["local_playstate"]["name"], phase["opponent_playstate"]["name"])
        outcome = {("WON", "LOST"): "win", ("LOST", "WON"): "loss", ("TIED", "TIED"): "draw"}.get(pair)
        p.require(outcome is not None, "LOCAL_SAFETY_STOP", "Complementary terminal results are unavailable.")
        return PendingObservation(binding, deepcopy(phase), classification["state_code"], quality, [], source_path, outcome)
    if classification["state_code"] not in ("WAIT_SELF_ACTION", "WAIT_SELF_MULLIGAN", "WAIT_SELF_CHOICE",
                                           "WAIT_OPPONENT_ACTION"):
        return pending
    if any(parts[name]["status"] != "captured" for name in ("dynamic", "hand", "public_board", "legal_options", "rich")):
        return pending
    if any(quality["containers"][name]["status"] != "complete" for name in ("hand", "local_board", "opponent_board")):
        return pending
    native = {"status": "strategy_fields_captured", "target": result["target"], "cleanup": result["cleanup"],
              "original_process_alive": True, "snapshot": {
                  "strategy": parts["rich"]["data"], "visible": {
                      name: parts[name]["data"] for name in ("dynamic", "hand", "public_board", "legal_options")}}}
    frame = from_native(native, client_build=client_build, source_path=source_path, locale=locale)
    ui = parts.get("choice_ui")
    rewind_cards = any(row["card_id"] in ("TIME_000ta", "TIME_000tb") and row["zone"] == "choice"
                       for row in frame.observation["entities"])
    if rewind_cards and (ui is None or ui["status"] != "captured" or ui["data"]["active"] is not True):
        return PendingObservation(binding, deepcopy(phase), classification["state_code"], quality,
                                  missing + ["rewind_ui_binding_required"], source_path)
    if ui and ui["status"] == "captured" and ui["data"]["active"]:
        data = ui["data"]
        p.require(frame.observation["phase"] == "choice" and data["choice_id"] == frame.observation["choice"]["choice_id"] and
                  [row["entity_id"] for row in data["candidate_bindings"]] ==
                  frame.observation["choice"]["candidate_entity_ids"],
                  "strategy_state_incomplete", "Rewind buttons do not match the current choice.")
        frame.actor_bindings["choice_ui"] = deepcopy(data)
    return frame


def from_native(result, *, client_build, source_path, locale):
    """Map only complete, source-bound native rich facts; never fill real-client fields from fixtures."""
    from .bridge.runtime import cleanup_confirmed
    p.require(result.get("status") == "strategy_fields_captured" and result.get("original_process_alive") is True and
              cleanup_confirmed(result.get("cleanup", {})), "strategy_state_incomplete", "Native rich read or cleanup is unconfirmed.")
    snapshot = result["snapshot"]
    visible, rich = snapshot["visible"], snapshot["strategy"]
    dynamic, options = visible["dynamic"], visible["legal_options"]
    p.require(rich["game_type_raw"] == 1 and rich["mission_id"] > 0,
              "MATCH_CHANGED", "The captured client is not in the bound Normal AI scenario.")
    p.require(dynamic.get("local_binding") is not None, "strategy_state_incomplete", "No unique current local identity.")
    epoch = dynamic.get("match_epoch_sha256")
    if epoch is None and dynamic.get("match_uuid") is not None:
        import hashlib
        epoch = hashlib.sha256(dynamic["match_uuid"].encode()).hexdigest()
    p.require(epoch is not None, "strategy_state_incomplete", "The current match is not bound.")
    # All currently required hand/board rows must be complete, not merely present.
    hand = visible["hand"].get("local_hand")
    board = visible["public_board"].get("boards") or {}
    state = dynamic["model_state"]["name"]
    p.require(state in ("RUNNING", "COMPLETE"), "strategy_state_incomplete", "Current game model state is not verified.")
    coverage = hand is not None and hand["complete_within_hand_zone"] is True and not hand["truncated"] and \
              all(board.get(side) is not None and board[side]["complete_within_play_zone"] is True and
                  not board[side]["truncated"] for side in ("local", "opponent"))
    p.require(state == "COMPLETE" or coverage,
              "strategy_state_incomplete", "Hand or public board is incomplete; do not send a partial strategy request.")
    p.require(options["truncated"] is False, "strategy_state_incomplete", "Current action/choice packet was truncated.")
    packet_choice = options["choices"]
    choice = None
    if state == "COMPLETE":
        phase = "terminal"
    elif packet_choice is not None:
        kind = packet_choice["choice_type_name"]
        p.require(kind in ("MULLIGAN", "GENERAL"), "UNSUPPORTED_ACTION", "Unsupported mandatory choice kind.")
        phase = "mulligan" if kind == "MULLIGAN" else "choice"
        ids = rich["choice_entity_ids"]
        packet_ids = rich.get("choice_packet_entity_ids", ids)
        p.require(len(packet_ids) == packet_choice["entities"]["source_count"] and
                  len(set(packet_ids)) == len(packet_ids) and len(set(ids)) == len(ids) and
                  set(ids) <= set(packet_ids),
                  "strategy_state_incomplete", "Choice UI and packet are not fully bound.")
        if phase == "mulligan":
            p.require(len(packet_ids) - len(ids) in (0, 1) and
                      set(packet_ids) == set(rich["self"]["hand_entity_ids"]),
                      "strategy_state_incomplete", "Mulligan packet must bind the full hand, excluding at most its verified bonus card.")
        else:
            p.require(ids == packet_ids, "strategy_state_incomplete", "GENERAL choice coverage must remain complete and ordered.")
        if phase == "mulligan":
            p.require(packet_choice["count_min"] == 0 and packet_choice["count_max"] >= len(ids),
                      "UNSUPPORTED_ACTION", "Only standard bounded replacement mulligans are supported.")
        choice = {"choice_id": packet_choice["choice_id"], "kind": "mulligan" if phase == "mulligan" else "general_single",
            "source_entity_id": packet_choice["source_entity_id"], "min_selections": packet_choice["count_min"],
            "max_selections": len(ids) if phase == "mulligan" else packet_choice["count_max"], "candidate_entity_ids": ids}
        if phase == "mulligan" and "mulligan_replace_entity_ids" in rich:
            choice["mulligan_replace_entity_ids"] = deepcopy(rich["mulligan_replace_entity_ids"])
    else:
        flags = options["phase"]
        if flags["local_current_tag"] and not flags["opponent_current_tag"] and flags["game_busy"] is False and \
                flags.get("step_tag") == 10 and (flags["response"] or {}).get("name") == "OPTION":
            phase = "main_action"
        elif flags["opponent_current_tag"] and not flags["local_current_tag"]:
            phase = "opponent_turn"
        else:
            raise p.DecisionError("strategy_phase_transition", "Local phase is in transition; acquire a stable frame.")
    entities = sorted(deepcopy(rich["entities"]), key=lambda row: row["entity_id"])
    entity_map = {row["entity_id"]: row for row in entities}
    players = {side: deepcopy(rich[side]) for side in ("self", "opponent")}
    view_zones = (("self", "hand", hand["cards"]), ("self", "play", board["local"]["cards"]),
                  ("opponent", "play", board["opponent"]["cards"])) if coverage else ()
    for side, zone, rows in view_zones:
        expected = [row for row in entities if row["controller"] == side and row["zone"] == zone]
        p.require(len(rows) == len(expected) and all(row.get("readable") is True for row in rows),
                  "strategy_state_incomplete", "Rendered identity coverage differs from rich facts.")
        for row in rows:
            entity = entity_map.get(row["entity_id"])
            p.require(entity is not None and entity["controller"] == side and entity["zone"] == zone and
                      entity["card_id"] == row["card_id"] and
                      (zone != "play" or row["stats_definition_consistent"] is True),
                      "strategy_state_incomplete", "Rich identities must match the verified player-visible card definitions.")
        positions = [row["ui_position"] for row in rows]
        p.require(all(type(position) is int and position > 0 for position in positions) and
                  len(set(positions)) == len(positions), "strategy_state_incomplete", "Current visual ordering is ambiguous.")
        ordered = sorted(rows, key=lambda row: row["ui_position"])
        players[side]["hand_entity_ids" if zone == "hand" else "board_entity_ids"] = [row["entity_id"] for row in ordered]
        for position, row in enumerate(ordered):
            entity_map[row["entity_id"]]["position"] = position
    if choice is not None and choice["source_entity_id"] not in entity_map:
        choice["source_entity_id"] = None
    observation = {"observation_id": "observation-" + secrets.token_hex(16),
        "observed_at_ms": time.time_ns() // 1_000_000, "state_hash": "0" * 64, "turn": rich["turn"],
        "phase": phase, "active_side": "self" if options["phase"]["local_current_tag"] else
            "opponent" if options["phase"]["opponent_current_tag"] else None,
        "remaining_time_ms": None, "self": players["self"], "opponent": players["opponent"],
        "entities": entities, "choice": choice}
    capacity = (board.get("local") or {}).get("slot_capacity")
    if capacity is not None:
        p.require(capacity["maximum_effective"] is not None, "strategy_state_incomplete", "Friendly slot limit is unavailable.")
        observation["self"]["max_board_slots"] = capacity["maximum_effective"]
    candidates = []
    option_bindings = {}
    ambiguous_actions = set()
    capabilities = deepcopy(CAPABILITIES)
    capabilities["placement_sides"] = ["self", "opponent"]
    unsupported = []

    def offer(action, option_index):
        key = p.canonical(action).decode()
        if key in ambiguous_actions:
            return
        if key in option_bindings:
            if option_bindings[key] != option_index:
                ambiguous_actions.add(key)
                del option_bindings[key]
                unsupported.append({"code": "ambiguous_action_option_binding", "action": action})
            return
        candidates.append(action)
        option_bindings[key] = option_index

    if choice is not None:
        if phase == "mulligan":
            masks = range(1)
            if "mulligan_replace_entity_ids" in choice:
                p.require(0 < len(ids) <= 4, "strategy_state_incomplete", "Replaceable starting hand must be bounded.")
                capabilities["mulligan_modes"].append("replace_subset")
                masks = range(1 << len(ids))
            candidates.extend({"kind": "mulligan", "choice_id": choice["choice_id"],
                               "replace_entity_ids": [entity_id for index, entity_id in enumerate(ids) if mask & (1 << index)]}
                              for mask in masks)
        else:
            p.require(choice["min_selections"] == choice["max_selections"] == 1, "UNSUPPORTED_ACTION", "Only single public choices are supported.")
            candidates.extend({"kind": "choose", "choice_id": choice["choice_id"], "entity_ids": [entity_id]}
                              for entity_id in choice["candidate_entity_ids"])
    elif phase == "main_action":
        packet = options["packet"]
        p.require(packet is not None and not packet["options"]["truncated"], "strategy_state_incomplete", "No complete current options packet.")
        rows = packet["options"]["rows"]
        indices = [row["option_index"] for row in rows]
        p.require(all(type(index) is int and index >= 0 for index in indices) and
                  len(set(indices)) == len(indices), "strategy_state_incomplete",
                  "Current option indices must be distinct explicit integers.")
        # A special hand-play branch makes the whole entity ineligible for the ordinary placement actor.
        special_hand_sources = {row["main"]["entity_id"] for row in rows
            if row["type_name"] == "POWER" and row.get("main") is not None and
            row["main"].get("readable") is True and row["main"].get("power_keyword_raw") not in (0, 218, 4690)}
        for option in rows:
            if option["type_name"] == "END_TURN":
                offer({"kind": "end_turn"}, option["option_index"])
                continue
            main, subs = option["main"], option["subs"]
            if option["type_name"] != "POWER" or main is None or main.get("readable") is not True or \
                    (main.get("cached_error") or {}).get("cached_valid") is not True or \
                    subs is None or subs["truncated"]:
                continue
            if subs["source_count"] != 0:
                unsupported.append({"code": "sub_options_not_supported", "entity_id": main["entity_id"]})
                continue
            source = entity_map.get(main["entity_id"])
            if source is None or source["controller"] != "self":
                continue
            if source["zone"] == "hand" and source["card_type"] in ("minion", "location") and \
                    source["entity_id"] in special_hand_sources:
                unsupported.append({"code": "alternate_hand_placement_not_supported",
                    "entity_id": source["entity_id"], "option_index": option["option_index"],
                    "power_keyword_raw": main["power_keyword_raw"]})
                continue
            targets = main["targets"]
            p.require(targets is not None and not targets["truncated"], "strategy_state_incomplete", "Action target coverage is incomplete.")
            eligible = [row["entity_id"] for row in targets["rows"] if row.get("readable") is True and
                        row.get("entity_id") in entity_map and (row.get("cached_error") or {}).get("cached_valid") is True and
                        entity_map[row["entity_id"]]["card_type"] in ("minion", "hero") and
                        entity_map[row["entity_id"]]["zone"] in ("play", "hero")]
            offered = []
            if source["zone"] == "hand" and source["card_type"] in ("minion", "location"):
                opposing = main["power_keyword_raw"] == 4690
                side = "opponent" if opposing else "self"
                slots = (board.get("opponent") or {}).get("slot_capacity") if opposing else capacity
                if opposing and source["card_type"] != "minion":
                    unsupported.append({"code": "opposing_location_not_supported", "entity_id": source["entity_id"]})
                    continue
                if opposing and (slots is None or type(slots.get("maximum_effective")) is not int or
                                 type(slots.get("remaining_slots")) is not int):
                    unavailable_live("opposing_slot_capacity_unavailable", source_path)
                if targets["source_count"] == 0 and slots["remaining_slots"] > 0 and main["power_keyword_raw"] in (0, 218, 4690):
                    for placement in [{"mode": "rightmost"}] + [
                            {"mode": "before_entity", "entity_id": entity_id}
                            for entity_id in observation[side]["board_entity_ids"]]:
                        if opposing:
                            placement["side"] = "opponent"
                        offered.append({"kind": "play_minion" if source["card_type"] == "minion" else "play_location",
                                           "source_entity_id": source["entity_id"], "placement": placement})
                elif targets["source_count"]:
                    unsupported.append({"code": "targeted_hand_placement_not_supported", "entity_id": source["entity_id"]})
            elif source["zone"] == "hand" and source["card_type"] == "weapon" and main["power_keyword_raw"] == 0:
                if targets["source_count"] == 0:
                    offered.append({"kind": "play_weapon", "source_entity_id": source["entity_id"]})
            elif (source["zone"], source["card_type"]) in (("play", "minion"), ("hero", "hero")) and main["power_keyword_raw"] == 0:
                offered.extend({"kind": "attack", "source_entity_id": source["entity_id"], "target_entity_id": entity_id}
                    for entity_id in eligible if entity_map[entity_id]["controller"] == "opponent")
            elif source["zone"] == "play" and source["card_type"] == "location" and main["power_keyword_raw"] == 0:
                cooldown = source["counters"].get("location_cooldown")
                durability = source["attributes"]["durability"]
                if cooldown == 0 and durability is not None and durability > 0:
                    offered.extend({"kind": "activate_location", "source_entity_id": source["entity_id"], "target_entity_id": entity_id}
                                      for entity_id in (eligible if targets["source_count"] else [None]))
                else:
                    unsupported.append({"code": "location_state_not_ready", "entity_id": source["entity_id"]})
            elif (source["zone"], source["card_type"]) in (("hand", "spell"), ("hero_power", "hero_power")) and main["power_keyword_raw"] == 0:
                kind = "cast_spell" if source["card_type"] == "spell" else "hero_power"
                offered.extend({"kind": kind, "source_entity_id": source["entity_id"], "target_entity_id": entity_id}
                    for entity_id in (eligible if targets["source_count"] else [None]))
            for action in offered:
                offer(action, option["option_index"])
        candidates = [action for action in candidates if p.canonical(action).decode() not in ambiguous_actions]
    observation["state_hash"] = p.state_hash(observation)
    binding = {"client_build": client_build, "target": result["target"], "epoch": epoch}
    catalog = {"version": "client-" + client_build, "locale": locale, "cards": rich["catalog"]}
    actor_bindings = {"options_id": (options.get("packet") or {}).get("options_id"), "options": option_bindings,
                      "unsupported_options": unsupported}
    outcome = None
    if phase == "terminal":
        states = dynamic["player_states"]
        pair = (states["local"]["name"], states["opponent"]["name"])
        outcome = {("WON", "LOST"): "win", ("LOST", "WON"): "loss", ("TIED", "TIED"): "draw"}.get(pair)
        p.require(outcome is not None, "LOCAL_SAFETY_STOP", "Complementary terminal player results were not confirmed.")
    frame = Frame(observation, catalog, candidates, capabilities, binding, actor_bindings, outcome, coverage)
    if phase in ("main_action", "mulligan", "choice"):
        try:
            require_complete(frame)
        except p.DecisionError:
            unavailable_live("strategy_complete_profile_refused", source_path)
    else:
        p.validate_observation(observation, complete=False)
    return frame
