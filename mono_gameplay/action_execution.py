"""Ordered exact action steps with fresh state binding and unknown-result quarantine."""

from copy import deepcopy
from dataclasses import dataclass
import secrets
import time
from typing import Protocol

from . import decision_protocol_v1 as p, job_progress as progress
from .game_observation import Frame, PendingObservation, require_complete


@dataclass(frozen=True)
class ActionResult:
    outcome: str
    code: str
    evidence: dict


class Driver(Protocol):
    scope: str

    def capture(self) -> Frame | PendingObservation: ...

    def dispatch(self, action: dict, frame: Frame) -> ActionResult: ...


def same_binding(first, latest):
    p.require(first.binding == latest.binding, "MATCH_CHANGED", "Process lifetime or match ownership changed.")


def pending_change(before, after):
    """Only authoritative phase changes invalidate a plan before fields recover."""
    old, phase = before.observation, after.phase
    turn = phase.get("turn")
    if type(turn) is int and turn != old["turn"]:
        return "TURN_CHANGED"
    local, other = phase.get("local_current_tag"), phase.get("opponent_current_tag")
    side = "self" if local and not other else "opponent" if other and not local else None
    if side is not None and side != old["active_side"]:
        return "TURN_CHANGED"
    if (phase.get("model_state") or {}).get("name") == "COMPLETE":
        return "PHASE_INTERRUPTED"
    if old["phase"] == "main_action" and (phase.get("step") or {}).get("name") in (
            "MAIN_READY", "MAIN_START", "MAIN_START_TRIGGERS", "MAIN_END", "MAIN_CLEANUP", "MAIN_NEXT",
            "FINAL_WRAPUP", "FINAL_GAMEOVER"):
        return "PHASE_INTERRUPTED"
    response = (phase.get("response") or {}).get("name")
    choice = phase.get("choices") if response == "CHOICE" else None
    previous = old["choice"]
    if choice is not None:
        if previous is None or choice.get("choice_id") != previous["choice_id"]:
            return "PHASE_INTERRUPTED"
        kind = "MULLIGAN" if previous["kind"] == "mulligan" else "GENERAL"
        if choice.get("choice_type_name") != kind:
            return "PHASE_INTERRUPTED"
        ids = choice.get("candidate_entity_ids")
        if kind == "GENERAL" and ids is not None and ids != previous["candidate_entity_ids"]:
            return "PHASE_INTERRUPTED"
    elif previous is not None and response in ("OPTION", "OPTION_TARGET", "OPTION_REVERSE_TARGET", "SUB_OPTION"):
        return "PHASE_INTERRUPTED"
    if response in ("OPTION_TARGET", "OPTION_REVERSE_TARGET", "SUB_OPTION"):
        return "PHASE_INTERRUPTED"
    return None


_SEQUENCE_CONTINUABLE_KINDS = frozenset({
    "play_minion",
    "play_location",
    "play_weapon",
    "cast_spell",
    "attack",
    "hero_power",
    "activate_location",
})
_HAND_PLAY_KINDS = frozenset({"play_minion", "play_location", "play_weapon", "cast_spell"})
_BOARD_PLAY_KINDS = frozenset({"play_minion", "play_location"})
_MANA_SPEND_KINDS = frozenset({"play_minion", "play_location", "play_weapon", "cast_spell", "hero_power"})
_ALLOWED_SELF_COUNTERS = frozenset({
    "rope_active",
    "rope_remaining_ms",
    "cards_played_this_turn",
    "minions_played_this_turn",
    "spells_played_this_turn",
    "hero_power_uses_this_turn",
})
_OPPONENT_BLOCKING_KEYWORDS = frozenset({"taunt", "divine_shield", "stealth", "immune", "elusive"})
_SELF_DISABLING_KEYWORDS = frozenset({"frozen", "dormant"})


def _resource_counters_compatible(before: dict | None, after: dict | None, max_corpse_gain: int) -> bool:
    left = before or {}
    right = after or {}
    if left == right:
        return True
    for key in left.keys() | right.keys():
        if key == "corpses_available":
            old_val, new_val = left.get(key), right.get(key)
            if type(old_val) is not int or type(new_val) is not int:
                return False
            if not (0 <= new_val - old_val <= max_corpse_gain):
                return False
        elif left.get(key) != right.get(key):
            return False
    return True


def sequence_change(before, after, action):
    """Detect turn/phase interrupts or genuine new information between planned steps.

    Deterministic state updates (auras, AOE/location/weapon effects, minion deaths,
    expected mana spending, turn counters, rope ticks) are allowed to continue;
    subsequent steps are still exact-matched against fresh legal_actions by bind_intent().
    """
    old, new = before.observation, after.observation
    if new["turn"] != old["turn"] or new["active_side"] != old["active_side"]:
        return "TURN_CHANGED"
    if new["phase"] != old["phase"] or new["choice"] != old["choice"]:
        return "PHASE_INTERRUPTED"

    kind = action.get("kind")
    if kind not in _SEQUENCE_CONTINUABLE_KINDS:
        return "NEW_INFORMATION"
    source_id = action.get("source_entity_id")

    previous = {row["entity_id"]: row for row in old["entities"]}
    current = {row["entity_id"]: row for row in new["entities"]}
    # Any newly spawned/drawn/generated entity ID is genuine new information.
    if current.keys() - previous.keys():
        return "NEW_INFORMATION"

    # Opponent meta-state, secrets, resources, and unexpected board additions always interrupt.
    old_opp, new_opp = old["opponent"], new["opponent"]
    old_opp_board = set(old_opp["board_entity_ids"])
    new_opp_board = set(new_opp["board_entity_ids"])
    if new_opp_board - old_opp_board:
        return "NEW_INFORMATION"
    opp_board_deaths = len(old_opp_board - new_opp_board)
    for key in (
        "hero_entity_id",
        "hero_power_entity_ids",
        "weapon_entity_id",
        "hand_count",
        "deck_count",
        "secret_count",
        "fatigue",
        "counters",
    ):
        if old_opp.get(key) != new_opp.get(key):
            return "NEW_INFORMATION"
    opp_res_before, opp_res_after = old_opp["resources"], new_opp["resources"]
    if any(
        opp_res_before.get(k) != opp_res_after.get(k)
        for k in (opp_res_before.keys() | opp_res_after.keys())
        if k != "counters"
    ) or not _resource_counters_compatible(
        opp_res_before.get("counters"), opp_res_after.get("counters"), opp_board_deaths
    ):
        return "NEW_INFORMATION"
    old_opp_gy = old_opp.get("graveyard_entity_ids")
    new_opp_gy = new_opp.get("graveyard_entity_ids")
    if old_opp_gy is not None and new_opp_gy is not None:
        old_opp_gy_set, new_opp_gy_set = set(old_opp_gy), set(new_opp_gy)
        if old_opp_gy_set - new_opp_gy_set:
            return "NEW_INFORMATION"
        if (new_opp_gy_set - old_opp_gy_set) - (old_opp_board - new_opp_board):
            return "NEW_INFORMATION"

    # Self player structural invariants.
    old_self, new_self = old["self"], new["self"]
    for key in (
        "hero_entity_id",
        "hero_power_entity_ids",
        "deck_count",
        "initial_deck",
        "max_board_slots",
        "max_hand_slots",
        "fatigue",
    ):
        if old_self.get(key) != new_self.get(key):
            return "NEW_INFORMATION"

    old_hand = old_self["hand_entity_ids"]
    new_hand = new_self["hand_entity_ids"]
    if set(new_hand) - set(old_hand):
        return "NEW_INFORMATION"
    expected_hand = (
        [eid for eid in old_hand if eid != source_id]
        if (kind in _HAND_PLAY_KINDS and source_id in old_hand)
        else old_hand
    )
    if new_hand != expected_hand:
        return "NEW_INFORMATION"

    old_sec, new_sec = set(old_self["secret_entity_ids"]), set(new_self["secret_entity_ids"])
    if new_sec != old_sec and not (kind == "cast_spell" and new_sec == old_sec | {source_id}):
        return "NEW_INFORMATION"

    if new_self["weapon_entity_id"] != old_self["weapon_entity_id"]:
        weapon_played = kind == "play_weapon" and new_self["weapon_entity_id"] == source_id
        weapon_broke = (
            kind == "attack"
            and source_id == old_self["hero_entity_id"]
            and new_self["weapon_entity_id"] is None
        )
        if not (weapon_played or weapon_broke):
            return "NEW_INFORMATION"

    old_board = set(old_self["board_entity_ids"])
    new_board = set(new_self["board_entity_ids"])
    allowed_added_board = {source_id} if kind in _BOARD_PLAY_KINDS else set()
    if (new_board - old_board) - allowed_added_board:
        return "NEW_INFORMATION"
    if kind in _BOARD_PLAY_KINDS and source_id not in new_board:
        return "NEW_INFORMATION"

    old_self_gy = old_self.get("graveyard_entity_ids")
    new_self_gy = new_self.get("graveyard_entity_ids")
    if old_self_gy is not None and new_self_gy is not None:
        old_gy_set, new_gy_set = set(old_self_gy), set(new_self_gy)
        if old_gy_set - new_gy_set:
            return "NEW_INFORMATION"
        allowed_self_gy = set(old_board - new_board)
        if old_self["weapon_entity_id"] is not None and new_self["weapon_entity_id"] != old_self["weapon_entity_id"]:
            allowed_self_gy.add(old_self["weapon_entity_id"])
        if kind == "cast_spell" and source_id is not None:
            allowed_self_gy.add(source_id)
        if (new_gy_set - old_gy_set) - allowed_self_gy:
            return "NEW_INFORMATION"

    old_counters = old_self.get("counters") or {}
    new_counters = new_self.get("counters") or {}
    for key in (old_counters.keys() | new_counters.keys()) - _ALLOWED_SELF_COUNTERS:
        if old_counters.get(key) != new_counters.get(key):
            return "NEW_INFORMATION"

    # Self mana/resources invariants.
    self_board_deaths = len(old_board - new_board)
    resources_before, resources_after = old_self["resources"], new_self["resources"]
    if not _resource_counters_compatible(
        resources_before.get("counters"), resources_after.get("counters"), self_board_deaths
    ):
        return "NEW_INFORMATION"
    if kind in _MANA_SPEND_KINDS:
        source = previous.get(source_id)
        if source is None:
            return "NEW_INFORMATION"
        attrs = source["attributes"]
        if attrs.get("cost_currency") != "mana" or type(attrs.get("cost")) is not int:
            return "NEW_INFORMATION"
        if (
            type(resources_before.get("mana_available")) is not int
            or type(resources_after.get("mana_available")) is not int
            or resources_after["mana_available"] != resources_before["mana_available"] - attrs["cost"]
        ):
            return "NEW_INFORMATION"
        allowed_resources = {"mana_available", "mana_used", "temporary_mana", "overload_next_turn", "counters"}
        if any(resources_before[k] != resources_after[k] for k in resources_before if k not in allowed_resources):
            return "NEW_INFORMATION"
    else:
        if any(
            resources_before.get(k) != resources_after.get(k)
            for k in (resources_before.keys() | resources_after.keys())
            if k != "counters"
        ):
            return "NEW_INFORMATION"

    # Vanished entities are only acceptable if they died from play/weapon or resolved as cast_spell.
    for entity_id in previous.keys() - current.keys():
        old_ent = previous[entity_id]
        if old_ent["zone"] in ("play", "weapon"):
            continue
        if entity_id == source_id and kind == "cast_spell" and old_ent["zone"] == "hand":
            continue
        return "NEW_INFORMATION"

    # Surviving entity invariants: no transforms, no steals, no unexpected zone transitions or blocking keywords.
    for entity_id in previous.keys() & current.keys():
        left, right = previous[entity_id], current[entity_id]
        if (
            left["card_id"] != right["card_id"]
            or left["card_type"] != right["card_type"]
            or left["controller"] != right["controller"]
        ):
            return "NEW_INFORMATION"
        if left["zone"] != right["zone"]:
            pair = (left["zone"], right["zone"])
            allowed_transition = (
                pair in (("play", "graveyard"), ("weapon", "graveyard"))
                or (entity_id == source_id and kind in _BOARD_PLAY_KINDS and pair == ("hand", "play"))
                or (entity_id == source_id and kind == "play_weapon" and pair == ("hand", "weapon"))
                or (entity_id == source_id and kind == "cast_spell" and pair in (("hand", "graveyard"), ("hand", "secret")))
            )
            if not allowed_transition:
                return "NEW_INFORMATION"
        left_kw = set(left.get("keywords") or ())
        right_kw = set(right.get("keywords") or ())
        gained_kw = right_kw - left_kw
        if right["controller"] == "opponent" and right["zone"] in ("play", "hero"):
            if gained_kw & _OPPONENT_BLOCKING_KEYWORDS:
                return "NEW_INFORMATION"
        if right["controller"] == "self" and right["zone"] in ("play", "hero"):
            if gained_kw & _SELF_DISABLING_KEYWORDS:
                return "NEW_INFORMATION"
            if left["attributes"].get("silenced") is False and right["attributes"].get("silenced") is True:
                return "NEW_INFORMATION"
            if left["attributes"].get("dormant") is False and right["attributes"].get("dormant") is True:
                return "NEW_INFORMATION"
    return None


class Executor:
    def __init__(self, driver: Driver, store, history, *, clock=time.monotonic, sleep=None):
        self.driver, self.store, self.history, self.clock = driver, store, history, clock
        self.sleep = sleep or time.sleep

    def complete_read(self, reference, deadline, initial=None):
        observed = initial
        while True:
            if observed is None:
                p.require(self.clock() < deadline, "PLAN_TIME_BUDGET", "Plan expired while waiting for readable state.")
                observed = self.driver.capture()
            same_binding(reference, observed)
            if not isinstance(observed, PendingObservation):
                return observed
            changed = pending_change(reference, observed)
            p.require(changed is None, changed or "PHASE_INTERRUPTED",
                      "The observed turn or mandatory interaction changed; the old plan is no longer applicable.")
            remaining = deadline - self.clock()
            p.require(remaining > 0, "PLAN_TIME_BUDGET", "Plan expired while waiting for required visible fields.")
            progress.emit("observation_retry", state_code=observed.state_code, missing=observed.missing,
                          source=observed.source, game_input_sent=False)
            self.sleep(min(.25, remaining))
            observed = None

    def execute(self, request, response, original):
        p.validate_response(response, request)
        results = []
        latest = original
        status, code = "completed", "OK"
        report = {"schema_version": "1.0", "message_type": "execution_report",
            "event_id": "report-" + secrets.token_hex(16), "session_id": request["session_id"],
            "match_id": request["match_id"], "request_id": request["request_id"],
            "decision_id": response["decision_id"], "status": status, "code": code,
            "step_results": results, "last_observation": None, "history": self.history.window()}
        if response["status"] in ("wait", "stop"):
            report.update(status="stopped" if response["status"] == "stop" else "completed",
                          code="STOP_REQUESTED" if response["status"] == "stop" else "WAIT_COMPLETE")
            return report
        deadline = self.clock() + request["limits"]["plan_budget_ms"] / 1000
        failure = None
        after_incomplete = False
        for index, step in enumerate(response["actions"]):
            step_label = f"{index + 1}/{len(response['actions'])} ({step['step_id']})"
            action_label = progress.action_summary(step["action"], latest)
            row = {**deepcopy(step), "outcome": "skipped", "code": "DEPENDENCY_NOT_CONFIRMED",
                   "before_observation_id": None, "after_observation_id": None}
            if failure is not None:
                progress.emit("step_skipped", step=step_label, action=action_label, outcome="skipped", code=failure)
                results.append(row)
                continue
            claimed = None
            try:
                progress.emit("step_preflight", step=step_label, action=action_label)
                p.require(self.clock() < deadline, "PLAN_TIME_BUDGET", "Plan execution budget expired.")
                fresh = self.complete_read(original if index == 0 else latest, deadline)
                require_complete(fresh)
                row["before_observation_id"] = fresh.observation["observation_id"]
                if index == 0:
                    p.require(fresh.observation["state_hash"] == original.observation["state_hash"],
                              "STATE_STALE", "Decision state changed during model inference.")
                else:
                    p.require(fresh.observation["state_hash"] == latest.observation["state_hash"],
                              "STATE_STALE", "State changed outside the preceding confirmed action.")
                p.require(step["action"] in fresh.candidates, "ACTION_NO_LONGER_LEGAL", "The exact semantic action is no longer offered.")
                p.check_action(step["action"], fresh.observation, fresh.capabilities)
                p.require(self.clock() < deadline, "PLAN_TIME_BUDGET", "Plan expired during fresh preflight.")
                latest = fresh
                action_label = progress.action_summary(step["action"], fresh)
                claimed = self.store.claim_step(request, response, step)
                progress.emit("step_dispatch", step=step_label, action=action_label, synthetic=self.driver.scope == "synthetic")
                outcome = self.driver.dispatch(deepcopy(step["action"]), fresh)
                p.require(isinstance(outcome, ActionResult), "EFFECT_UNKNOWN", "Actor returned no structured action result.")
                p.require(outcome.outcome in ("not_dispatched", "effect_confirmed", "commit_confirmed", "effect_unknown", "cleanup_unconfirmed"),
                          "EFFECT_UNKNOWN", "Actor outcome is invalid.")
                p.require(outcome.code in p.validator().schema["$defs"]["code"]["enum"],
                          "EFFECT_UNKNOWN", "Actor returned an unknown outcome code.")
                self.store.artifact(response["decision_id"] + "." + step["step_id"] + ".actor.json", outcome.evidence)
                row.update(outcome=outcome.outcome, code=outcome.code)
                if outcome.outcome in ("effect_unknown", "cleanup_unconfirmed"):
                    failure = "EFFECT_UNKNOWN" if outcome.outcome == "effect_unknown" else "CLEANUP_UNCONFIRMED"
                elif outcome.outcome == "not_dispatched":
                    failure = outcome.code
                else:
                    p.require(outcome.code == "OK", "EFFECT_UNKNOWN", "Actor did not confirm the requested effect contract.")
                    # Preserve the committed actor result before taking any new probe.
                    self.store.finish_step(claimed, row)
                    claimed = None
                    after = self.driver.capture()
                    same_binding(original, after)
                    if isinstance(after, PendingObservation):
                        after_incomplete = True
                        if index == len(response["actions"]) - 1:
                            results.append(row)
                            progress.emit("step_result", step=step_label, action=action_label,
                                          outcome=row["outcome"], code=row["code"])
                            continue
                        after = self.complete_read(fresh, deadline, initial=after)
                        after_incomplete = False
                    p.validate_observation(after.observation, complete=False)
                    latest = after
                    row["after_observation_id"] = latest.observation["observation_id"]
                    self.history.observed(fresh, latest, step["action"])
                    if index < len(response["actions"]) - 1:
                        failure = sequence_change(fresh, latest, step["action"])
                if claimed is not None:
                    self.store.finish_step(claimed, row)
                    claimed = None
            except (Exception, KeyboardInterrupt) as error:
                from mono_probe.probe import describe_error
                detail = describe_error(error, "strategy_step")
                failure = error.code if isinstance(error, p.DecisionError) else "LOCAL_SAFETY_STOP"
                if claimed is not None:
                    row.update(outcome="effect_unknown", code="EFFECT_UNKNOWN")
                    self.store.finish_step(claimed, row)
                    failure = "EFFECT_UNKNOWN"
                elif row["outcome"] not in ("effect_confirmed", "commit_confirmed"):
                    row.update(outcome="not_dispatched", code=failure if failure in p.validator().schema["$defs"]["code"]["enum"] else "LOCAL_SAFETY_STOP")
                self.store.artifact("failure-" + secrets.token_hex(16) + ".json", {"error": detail, "step_id": step["step_id"]})
            progress.emit("step_result", step=step_label, action=action_label, outcome=row["outcome"], code=row["code"])
            results.append(row)
        if failure is not None:
            status, code = "interrupted", failure
        report.update(status=status, code=code if code in p.validator().schema["$defs"]["code"]["enum"] else "LOCAL_SAFETY_STOP",
                      last_observation=None if after_incomplete else
                          deepcopy(latest.observation if latest.observation_complete else original.observation),
                      history=self.history.window())
        p.validate_report(report, response)
        progress.emit("plan_result", status=report["status"], code=report["code"], actions=len(results))
        return report
