"""Game-to-decision adapter: public snapshots, exact candidates, execution facts."""

from copy import deepcopy
import json
import time

from mono_probe.process import ProbeError
from . import lab_logging, game_observation as observations, decision_protocol_v1 as p
from . import decision_contract_v2 as contract, decision_protocol_v2 as wire

MIN_DISPATCH_REMAINING_MS = 1100


def _volcano_damage_witness(before: dict, after: dict | None, entity_id: int) -> tuple[int | None, str]:
    """Compare only an isolated, nonlethal enemy-hero health/armor change."""
    if (after is None or before["turn"] != after["turn"]
            or after["phase"] != "main_action" or after["active_side"] != "self"):
        return None, "no_same_turn_main_action_readback"
    prior = {entity["entity_id"]: entity for entity in before["entities"]}
    later = {entity["entity_id"]: entity for entity in after["entities"]}
    current_source = later.get(entity_id)
    durability = prior[entity_id]["attributes"]["durability"]
    if (current_source is None or current_source["card_id"] != prior[entity_id]["card_id"]
            or current_source["controller"] != "self" or type(durability) is not int or durability < 1
            or not (
                current_source["zone"] == "play" and current_source["attributes"]["durability"] == durability - 1
                or current_source["zone"] == "graveyard" and durability == 1
            )):
        return None, "location_spend_unconfirmed"
    old_opp, new_opp = before["opponent"], after["opponent"]
    if any(opp["board_entity_ids"] or opp["secret_count"] != 0 for opp in (old_opp, new_opp)):
        return None, "other_enemy_targets_or_secrets"
    hero_id = old_opp["hero_entity_id"]
    old_hero, new_hero = prior.get(hero_id), later.get(hero_id)
    if (hero_id != new_opp["hero_entity_id"] or old_hero is None or new_hero is None
            or old_hero["card_id"] != new_hero["card_id"]):
        return None, "enemy_hero_changed"
    totals = []
    for hero in (old_hero, new_hero):
        health, armor = (hero["attributes"][key] for key in ("health", "armor"))
        if (type(health) is not int or health <= 0 or type(armor) is not int or armor < 0
                or hero.get("effects") != [] or {"immune", "divine_shield"}.intersection(hero["keywords"])):
            return None, "enemy_hero_damage_ambiguous"
        totals.append(health + armor)
    if totals[0] <= totals[1]:
        return None, "no_observable_hero_loss"
    return totals[0] - totals[1], "isolated_hero_health_and_armor"


class GameAdapter:
    def __init__(
        self,
        driver,
        store,
        binding,
        *,
        controller_session_id=None,
        connection_generation=None,
        observation_sink=None,
        clock=time.monotonic,
    ):
        contract.validate("ControlBinding", binding)
        self.driver, self.store = driver, store
        self.clock = clock
        self.control = deepcopy(binding)
        if controller_session_id is not None:
            self.control["controller_session_id"] = controller_session_id
        if connection_generation is not None:
            self.control["connection_generation"] = connection_generation
        self.contract_id = None
        self.history = observations.History()
        self.turn_fire = observations.TurnFireEvidence()
        self.last_frame = None
        self.last_result = None
        self.candidates = {}
        self.initial_binding = None
        self.execution_frame = None
        self.execution_frame_id = None
        self.execution_action = None
        self.active_execution = None
        self.sampled_mouse_preview_execution_id = None
        self.observation_sink = observation_sink
        self.binding_key = self.control["match_id"] or "unbound:" + self.control["controller_session_id"]
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS game_adapter_events (sequence INTEGER PRIMARY KEY AUTOINCREMENT, event_json TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS game_adapter_binding (match_id TEXT PRIMARY KEY, generation INTEGER NOT NULL, controller TEXT NOT NULL)")
            row = db.execute("SELECT generation,controller FROM game_adapter_binding WHERE match_id=?", (self.binding_key,)).fetchone()
            if row is not None:
                p.require(row["generation"] <= self.control["connection_generation"] and
                          (row["generation"] != self.control["connection_generation"] or
                           row["controller"] == self.control["controller_session_id"]),
                          "MATCH_CHANGED", "Connection generation cannot regress or change controller identity in place.")
            if row is None:
                db.execute("INSERT INTO game_adapter_binding VALUES(?,?,?)",
                           (self.binding_key, self.control["connection_generation"], self.control["controller_session_id"]))
            elif row["generation"] < self.control["connection_generation"]:
                # Check durable execution barriers before a new controller can issue any input.
                for execution in db.execute("SELECT execution_id FROM v2_executions"):
                    prior = self.store._execution(db, execution["execution_id"])["view"]
                    p.require(
                        prior is not None and not contract.execution_blocks_future_input(prior),
                        "EFFECT_UNKNOWN",
                        "Unresolved execution survives reconnect.",
                    )
                db.execute("UPDATE game_adapter_binding SET generation=?,controller=? WHERE match_id=?",
                           (self.control["connection_generation"], self.control["controller_session_id"], self.binding_key))

    def bind_contract(self, contract_id):
        p.require(type(contract_id) is str and (self.contract_id is None or self.contract_id == contract_id),
                  "VERSION_UNSUPPORTED", "Contract cannot change within an adapter session.")
        self.contract_id = contract_id

    def _context(self, frame):
        return {"contract_id": self.contract_id, "snapshot_id": wire.new_id("snapshot"), "decision_context_id": None,
            "observed_game_id": self.control["observed_game_id"], "match_id": self.control["match_id"],
            "controller_session_id": self.control["controller_session_id"],
            "connection_generation": self.control["connection_generation"], "client_build": frame.binding["client_build"],
            "mode": frame.binding.get("mode") or frame.binding.get("practice_mode", "normal_practice"),
            "rules_version": "client-" + frame.binding["client_build"], "decision_fingerprint": "0" * 64}

    @staticmethod
    def _state(frame):
        if isinstance(frame, observations.PendingObservation):
            kind = {"TERMINAL_OBSERVED": "terminal", "MENU_OBSERVED": "menu", "CLIENT_LOADING": "loading",
                "WAIT_MATCH_READY": "match_ready", "WAIT_SELF_MULLIGAN": "mulligan", "WAIT_SELF_CHOICE": "choice",
                "WAIT_SELF_ACTION": "main_action", "WAIT_SELF_TARGET": "target", "WAIT_SELF_OPTION": "option",
                "WAIT_OPPONENT_ACTION": "opponent_turn", "WAIT_RESOLUTION": "resolving",
                "WAIT_TURN_START": "resolving", "WAIT_TURN_END": "resolving",
                "WAIT_MULLIGAN_PROGRESS": "resolving", "WAIT_GAME_END": "resolving"}.get(frame.state_code, "unknown")
            local, other = frame.phase.get("local_current_tag"), frame.phase.get("opponent_current_tag")
            active = "self" if local == 1 and other == 0 else "opponent" if other == 1 and local == 0 else \
                "none" if local == other == 0 else "unknown"
            choice = frame.phase.get("choices")
            containers = [{"name": name, **deepcopy(value)}
                for name, value in frame.field_quality.get("containers", {}).items()]
            if frame.missing:
                containers.append({
                    "name": "required_fields",
                    "status": "partial",
                    "rows": len(frame.missing),
                    "readable": 0,
                    "reasons": deepcopy(frame.missing),
                })
            facts = {"model_state": (frame.phase.get("model_state") or {}).get("name"),
                "self_playstate": (frame.phase.get("local_playstate") or {}).get("name"),
                "opponent_playstate": (frame.phase.get("opponent_playstate") or {}).get("name"),
                "input_permitted": frame.phase.get("input_permitted"), "active_side": active,
                "choice_status": "unknown" if "choices" not in frame.phase else "absent" if choice is None else "known",
                "choice": None if choice is None else {"choice_id": choice["choice_id"], "kind": choice["choice_type_name"],
                    "source_entity_id": choice["source_entity_id"] if type(choice["source_entity_id"]) is int and
                                        choice["source_entity_id"] > 0 else None, "min_selections": choice["count_min"],
                    "max_selections": choice["count_max"], "candidate_entity_ids": deepcopy(choice["candidate_entity_ids"])},
                "containers": containers}
            return {"kind": "partial", "phase": kind, "turn": frame.phase.get("turn"), "outcome": frame.outcome, "facts": facts}
        state = {"kind": "traditional", "observation": deepcopy(frame.observation),
                 "card_catalog": deepcopy(frame.catalog), "interaction_rules": deepcopy(frame.capabilities)}
        if frame.binding.get("mode") == "arena" and "own_starting_deck" in frame.binding:
            state["own_starting_deck"] = deepcopy(frame.binding["own_starting_deck"])
        return state

    def _guard(self, frame):
        p.require(isinstance(frame, observations.Frame), "strategy_state_incomplete", "No full component projection.")
        state = self._state(frame)
        observation = state["observation"]
        semantic = deepcopy(observation)
        semantic["catalog"] = state["card_catalog"]
        semantic["interaction_rules"] = state["interaction_rules"]
        if "own_starting_deck" in state:
            semantic["own_starting_deck"] = state["own_starting_deck"]
        return contract.semantic_guard(match={key: frame.binding.get(key) for key in
            ("epoch", "mode", "format", "practice_mode", "mission_id", "client_build", "match", "source")},
            connection={"controller_session_id": self.control["controller_session_id"],
                        "generation": self.control["connection_generation"], "target": frame.binding.get("target")},
            phase={key: observation[key] for key in ("turn", "phase", "active_side")},
            interaction=observation["choice"], state=semantic, legal_actions=frame.candidates)

    def _capture(self, *, deadline=None):
        with self.store.connect() as db:
            row = db.execute("SELECT generation,controller FROM game_adapter_binding WHERE match_id=?",
                             (self.binding_key,)).fetchone()
        p.require(row is not None and row["generation"] == self.control["connection_generation"] and
                  row["controller"] == self.control["controller_session_id"], "MATCH_CHANGED", "This controller connection was superseded.")
        capture = getattr(type(self.driver), "capture_for_readiness", None) if deadline is not None else None
        frame = capture(self.driver, deadline) if capture is not None else self.driver.capture()
        p.require(isinstance(frame, (observations.Frame, observations.PendingObservation)),
                  "strategy_state_incomplete", "Reader returned no structured player-view state.")
        if self.initial_binding is None:
            self.initial_binding = deepcopy(frame.binding)
        p.require(frame.binding == self.initial_binding, "MATCH_CHANGED", "Process or owned game binding changed.")
        return frame

    def observe(self, *, deadline=None):
        p.require(self.contract_id is not None, "VERSION_UNSUPPORTED", "Handshake must precede observation.")
        try:
            extra_reads = 1 if getattr(self.driver, "fast_coherent_double_read", False) else 2
            req_len = extra_reads + 1
            capture_args = {"deadline": deadline} if deadline is not None else {}
            frames = [self._capture(**capture_args)]
            if isinstance(frames[0], observations.Frame) or frames[0].state_code == "TERMINAL_OBSERVED":
                frames.extend(self._capture(**capture_args) for _ in range(extra_reads))
            frame = frames[-1]
            full = all(isinstance(item, observations.Frame) for item in frames) and len(frames) == req_len
            refs = [item.observation["observation_id"] for item in frames if isinstance(item, observations.Frame)]
            sample_slice = frames[1:-1] if extra_reads > 1 else [frames[0]]
            consistency = contract.compare_guards(self._guard(frames[0]), self._guard(frame),
                sample_guards=[self._guard(item) for item in sample_slice], observation_refs=refs) if full else \
                contract.legacy_consistency(wire.new_id("partial-observation"))
            state = self._state(frame)
            if state["kind"] == "partial" and state["phase"] == "terminal" and not (
                    len(frames) == req_len and all(isinstance(item, observations.PendingObservation) and
                    item.state_code == "TERMINAL_OBSERVED" and item.outcome == frame.outcome for item in frames)):
                state["outcome"] = None
            phase = frame.observation["phase"] if isinstance(frame, observations.Frame) else state["phase"]
            required = phase in ("main_action", "mulligan", "choice", "target", "option")
            gaps = deepcopy(frame.actor_bindings.get("unsupported_options", [])) if isinstance(frame, observations.Frame) else []
            if isinstance(frame, observations.Frame) and phase == "mulligan" and \
                    "mulligan_replace_entity_ids" not in (frame.observation["choice"] or {}):
                gaps.append({"code": "mulligan_replace_coverage_unknown"})
            extra_gaps = getattr(self.driver, "coverage_gaps", lambda _: [])(frame)
            gaps.extend(extra_gaps)
            unresolved = []
            quarantined = []
            with self.store.connect() as db:
                for row in db.execute("SELECT execution_id FROM v2_executions"):
                    if row["execution_id"] == self.active_execution:
                        continue
                    record = self.store._execution(db, row["execution_id"])
                    if record["view"] is not None and record["view"]["facts"]["progress"] == "superseded":
                        quarantined.append(row["execution_id"])
                    elif record["view"] is None or contract.execution_blocks_future_input(record["view"]):
                        unresolved.append(row["execution_id"])
            control = deepcopy(self.control)
            if quarantined:
                control["quarantined_execution_ids"] = quarantined
            if unresolved:
                control.update(status="observed", unresolved_execution_ids=unresolved)
                control["checks"]["prior_executions"] = "unknown"
            quality = {"state": "sufficient" if full and frame.observation_complete else "incomplete",
                "legal_actions": "incomplete" if gaps else "complete" if full else "unknown",
                "adapter": "blocked" if unresolved else "ready",
                "decision": "unknown" if phase in ("unknown", "loading", "connecting", "reconnecting", "disconnected") else
                            "required" if required else "not_required", "gaps": [
                    {"dimension": "legal_actions", "code": row["code"], "path": "/legal_actions", "blocks_decision": True}
                    for row in gaps]}
            if unresolved:
                quality["gaps"].append({"dimension": "adapter", "code": "prior_execution_unknown",
                                       "path": "/control/unresolved_execution_ids", "blocks_decision": True})
            if isinstance(frame, observations.PendingObservation) and frame.missing:
                gap = ("choice_dark_gift_unavailable" if "rich:strategy_choice_dark_gift_unready" in frame.missing
                       else "required_fields_unavailable")
                quality["gaps"].append({"dimension": "state", "code": gap,
                                        "path": "/state", "blocks_decision": True})
            if self.last_frame is not None and isinstance(frame, observations.Frame) and \
                    self.last_frame.binding == frame.binding:
                self.history.observed(self.last_frame, frame)
            if isinstance(frame, observations.Frame):
                self.history.cards.update((row["card_id"], deepcopy(row)) for row in frame.catalog["cards"])
                state["card_catalog"]["cards"] = [deepcopy(self.history.cards[key]) for key in sorted(self.history.cards)]
                self.last_frame = frame
                if full and frame.observation_complete and consistency["status"] == "coherent":
                    observation = state["observation"]
                    played = self.turn_fire.observe(observation)
                    if played is not None:
                        observation["self"]["counters"][observations.FIRE_TURN_COUNTER] = int(played)
                        observation["state_hash"] = lab_logging.v2_state_hash(observation)
            context = self._context(frame)
            actions = frame.candidates if isinstance(frame, observations.Frame) else []
            snapshot = {"context": context, "state": state, "history": self.history.window(),
                "legal_actions": [{"candidate_id": "unbound", "action": deepcopy(action)} for action in actions],
                "quality": quality, "consistency": consistency, "control": control}
            blockers = contract.decision_blockers(quality, consistency, control)
            if not blockers and actions:
                context["decision_context_id"] = wire.new_id("context")
            context["decision_fingerprint"] = wire.snapshot_fingerprint(snapshot)
            snapshot["legal_actions"] = [{"candidate_id": wire.candidate_id(context, action), "action": deepcopy(action)}
                                        for action in actions]
            result = {"result": "decision" if context["decision_context_id"] else
                "observation" if not required and full else "incomplete", "snapshot": snapshot, "error_code": None}
            wire.validate(result, "ObservationResult")
            self.last_result = deepcopy(result)
            self.candidates = {row["candidate_id"]: (deepcopy(row["action"]), deepcopy(context))
                               for row in snapshot["legal_actions"]} if result["result"] == "decision" else {}
            self._event(result)
            if lab_logging.is_debug_enabled() and state["kind"] == "traditional":
                observation = state["observation"]
                for entity in observation["entities"]:
                    condition = observations.volcano_condition(entity)
                    if condition is not None:
                        lab_logging.debug("gameplay.volcano", "native condition observed",
                                          match_id=context["match_id"], snapshot_id=context["snapshot_id"],
                                          observation_id=observation["observation_id"],
                                          epoch=frame.binding.get("epoch"),
                                          turn=observation["turn"], phase=observation["phase"], condition=condition,
                                          fire_spell_played_this_turn=observation["self"]["counters"].get(
                                              observations.FIRE_TURN_COUNTER))
            if self.observation_sink is not None:
                self.observation_sink(result)
            return deepcopy(result)
        except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
            lab_logging.dump_error_json(
                "adapter.observe",
                {"last_frame": getattr(self.last_frame, "observation", None)},
                error,
                schema_kind="ObservationResult",
            )
            raise p.DecisionError("INVALID_V2_CONTRACT", f"Unexpected observation structure: {error}") from error
        except ProbeError as error:
            if isinstance(error, p.DecisionError) and error.code in ("INVALID_V2_CONTRACT", "INVALID_REQUEST", "INVALID_RESPONSE"):
                lab_logging.dump_error_json(
                    "adapter.observe",
                    {"last_frame": getattr(self.last_frame, "observation", None)},
                    error,
                    schema_kind="ObservationResult",
                )
            from mono_probe.probe import describe_error
            lab_logging.warning("game_adapter", "observation failed; emitting technical_failure", code=error.code, message=str(error))
            self.store.artifact(wire.new_id("observation-failure") + ".json", describe_error(error, "game_adapter_observe"))
            self.candidates = {}
            control = deepcopy(self.control)
            control["status"] = "observed" if control["observed_game_id"] else "unbound"
            control["checks"] = dict.fromkeys(contract.BINDING_CHECKS, "unknown")
            binding = self.initial_binding or {"client_build": getattr(self.driver, "build", "unknown")}
            pending = observations.PendingObservation(binding, {}, "READ_FAILED", {}, ["read_failed"], "v2-observe")
            context = self._context(pending)
            failed_state = self._state(pending)
            failed_state["phase"] = "unknown"
            snapshot = {"context": context, "state": failed_state,
                "history": self.history.window(), "legal_actions": [], "quality": {
                    "state": "unavailable", "legal_actions": "unknown", "adapter": "blocked", "decision": "unknown",
                    "gaps": [{"dimension": "adapter", "code": "observation_failed", "path": "/state", "blocks_decision": True}]},
                "consistency": contract.legacy_consistency(wire.new_id("failed-observation")), "control": control}
            context["decision_fingerprint"] = wire.snapshot_fingerprint(snapshot)
            result = {"result": "technical_failure", "snapshot": snapshot, "error_code": error.code}
            wire.validate(result, "ObservationResult")
            self.last_result = deepcopy(result)
            self._event(result)
            if self.observation_sink is not None:
                self.observation_sink(result)
            return result

    def bind_intent(self, action, context):
        wire.validate(action, "GameAction")
        p.require(self.last_result is not None and self.last_result["result"] == "decision" and
                  self.last_result["snapshot"]["context"] == context, "STATE_STALE", "No current decision for the next intent.")
        matches = [row for row in self.last_result["snapshot"]["legal_actions"] if row["action"] == action]
        p.require(len(matches) == 1, "ACTION_NO_LONGER_LEGAL", "Next intent has no unique current semantic candidate.")
        return deepcopy(matches[0])

    def continuation_code(self, action, after):
        from . import action_execution
        if self.execution_frame is None or after["result"] != "decision" or self.last_frame is None:
            return "PHASE_INTERRUPTED"
        return action_execution.sequence_change(self.execution_frame, self.last_frame, action)

    def probe_input_readiness(self, action, context, *, timeout_s):
        probe = getattr(type(self.driver), "probe_input_readiness", None)
        if probe is None:
            return None
        p.require(self.last_result is not None and self.last_result["result"] == "decision"
                  and self.last_result["snapshot"]["context"] == context and self.last_frame is not None,
                  "STATE_STALE", "No current decision frame for the input readiness read.")
        return probe(self.driver, action, self.last_frame, timeout_s=timeout_s)

    def execute(self, action_ref, expected_context, execution_id, *, decision_id, step_id, deadline=None,
                suppress_mouse_preview=False):
        p.require(type(action_ref) is str, "STATE_STALE", "No current candidate reference.")
        known = self.candidates.get(action_ref)
        old_context = deepcopy(expected_context)
        action = deepcopy(known[0]) if known else None
        # A duplicate execution is looked up before invalidating its old candidate.
        existing = self.store.find_execution(execution_id)
        if existing is not None:
            intent = existing["intent"]
            p.require(intent["context"] == old_context and intent["decision_id"] == decision_id and
                      intent["step_id"] == step_id and intent["action_ref"] == action_ref,
                      "REQUEST_ID_CONFLICT", "Execution ID was reused for another intention.")
            p.require(existing["receipt"] is not None, "EFFECT_UNKNOWN", "Execution was claimed; never dispatch it again.")
            return wire.validate({key: existing[key] for key in ("receipt", "updates", "view")}, "ExecutionRecord")
        self.store.require_resolved()
        p.require(known is not None and known[1] == old_context, "STATE_STALE", "Candidate is from another snapshot.")
        intent = {"execution_id": execution_id, "match_id": old_context["match_id"], "decision_id": decision_id,
            "step_id": step_id, "controller_session_id": old_context["controller_session_id"],
            "connection_generation": old_context["connection_generation"], "action": action,
            "action_ref": action_ref, "context": old_context}
        p.require(self.store.claim_execution(intent), "EFFECT_UNKNOWN", "Execution was already claimed; no retry.")
        self.active_execution = execution_id
        evidence_ref = wire.new_id("actor-evidence")
        facts = {"dispatch": "not_dispatched", "submission": "not_submitted", "effect": "not_applicable", "progress": "unknown"}
        snapshot = self.last_result["snapshot"]
        native_started = False
        code = "OK"
        try:
            if (
                getattr(self.driver, "skip_python_pre_execute_recapture", False)
                and self.last_frame is not None
                and self.last_result is not None
                and self.last_result["snapshot"]["context"] == old_context
            ):
                p.require(action in self.last_frame.candidates,
                          "ACTION_NO_LONGER_LEGAL", "The exact semantic branch is no longer legal.")
                frame = self.last_frame
                snapshot = deepcopy(self.last_result["snapshot"])
                snapshot["context"]["snapshot_id"] = wire.new_id("snapshot")
            elif (
                getattr(self.driver, "fast_pre_execute_check", False)
                and self.last_frame is not None
                and self.last_result is not None
                and self.last_result["snapshot"]["context"] == old_context
            ):
                quick_frame = self._capture()
                p.require(
                    isinstance(quick_frame, observations.Frame)
                    and quick_frame.observation_complete
                    and not quick_frame.actor_bindings.get("unsupported_options")
                    and not getattr(self.driver, "coverage_gaps", lambda _: [])(quick_frame)
                    and self._guard(quick_frame) == self._guard(self.last_frame),
                    "STATE_STALE",
                    "Game or action semantics changed before execution.",
                )
                p.require(action in quick_frame.candidates,
                          "ACTION_NO_LONGER_LEGAL", "The exact semantic branch is no longer legal.")
                self.last_frame = quick_frame
                frame = quick_frame
                snapshot = deepcopy(self.last_result["snapshot"])
                snapshot["context"]["snapshot_id"] = wire.new_id("snapshot")
            else:
                fresh = self.observe()
                snapshot = fresh["snapshot"]
                p.require(fresh["result"] == "decision" and snapshot["context"]["decision_fingerprint"] ==
                          old_context["decision_fingerprint"], "STATE_STALE", "Game or action semantics changed before execution.")
                p.require(action in [row["action"] for row in snapshot["legal_actions"]],
                          "ACTION_NO_LONGER_LEGAL", "The exact semantic branch is no longer legal.")
                frame = self.last_frame
            remaining = frame.observation["remaining_time_ms"]
            p.require(
                remaining is None or remaining > MIN_DISPATCH_REMAINING_MS,
                "EXPIRED",
                "No verified decision time remains.",
            )
            p.require(deadline is None or self.clock() < deadline, "PLAN_TIME_BUDGET", "Plan expired during fresh observation.")
            self.execution_frame = frame
            self.execution_frame_id = execution_id
            self.execution_action = deepcopy(action)
            native_started = True
            dispatch_execution = getattr(type(self.driver), "dispatch_execution", None)
            result = (dispatch_execution(self.driver, deepcopy(action), frame, execution_id, deadline=deadline,
                                         suppress_mouse_preview=suppress_mouse_preview)
                      if dispatch_execution is not None else self.driver.dispatch(deepcopy(action), frame))
            from .action_execution import ActionResult
            p.require(isinstance(result, ActionResult), "EFFECT_UNKNOWN", "Native adapter returned no structured outcome.")
            p.require(result.outcome in ("not_dispatched", "effect_confirmed", "commit_confirmed",
                      "interaction_progress_confirmed", "client_send_path_confirmed",
                      "effect_unknown", "cleanup_unconfirmed") and
                      result.code in p.validator().schema["$defs"]["code"]["enum"],
                      "EFFECT_UNKNOWN", "Native adapter returned an invalid outcome/code.")
            p.require(result.outcome not in ("effect_unknown", "cleanup_unconfirmed") or result.code != "OK",
                      "EFFECT_UNKNOWN", "Unknown execution cannot claim an OK code.")
            code = result.code
            if result.outcome == "not_dispatched":
                facts.update(dispatch="not_dispatched", submission="not_submitted", effect="not_applicable")
                if (code == "ACTION_NO_LONGER_LEGAL" and result.evidence.get("dispatch_attempt_count") == 0
                        and result.evidence.get("transient_refusal") is True):
                    code = "CLIENT_INPUT_NOT_READY"
            elif result.outcome == "interaction_progress_confirmed":
                p.require(result.code == "OK", "EFFECT_UNKNOWN", "Confirmed interaction progress has a failure code.")
                facts.update(dispatch="dispatched", submission="not_submitted", effect="not_applicable", progress="awaiting_input")
            elif result.outcome in ("effect_confirmed", "commit_confirmed", "client_send_path_confirmed"):
                p.require(result.code == "OK", "EFFECT_UNKNOWN", "Confirmed native outcome has a failure code.")
                facts.update(dispatch="dispatched", submission="confirmed",
                             effect="confirmed" if result.outcome == "effect_confirmed" else "unknown")
            else:
                facts.update(dispatch="unknown", submission="unknown", effect="unknown")
                if type(result.evidence.get("dispatch_attempt_count")) is int and result.evidence["dispatch_attempt_count"] == 1:
                    facts["dispatch"] = "dispatched"
            evidence = result.evidence
            samples = ((evidence.get("mouse_subphase") or {}).get("latest") or {}).get("samples")
            if type(samples) is int and samples > 0:
                self.sampled_mouse_preview_execution_id = execution_id
        except (Exception, KeyboardInterrupt) as error:
            from mono_probe.probe import describe_error
            evidence = describe_error(error, "game_adapter_execute")
            code = evidence["code"]
            if native_started:
                facts.update(dispatch="unknown", submission="unknown", effect="unknown")
        finally:
            self.active_execution = None
        self.store.artifact(evidence_ref + ".json", evidence)
        receipt = {"execution_id": execution_id, "match_id": old_context["match_id"],
            "controller_session_id": old_context["controller_session_id"],
            "connection_generation": old_context["connection_generation"], "decision_id": decision_id, "step_id": step_id,
            "revision": 0, "code": code, "facts": facts, "evidence_refs": [evidence_ref],
            "observation_refs": list(dict.fromkeys([old_context["snapshot_id"], snapshot["context"]["snapshot_id"]]))}
        self.store.finish_execution(execution_id, receipt)
        if facts["submission"] == "confirmed":
            self.turn_fire.submitted(self.execution_frame.observation, action)
        record = self.execution(execution_id)
        self._event(record)
        if facts["dispatch"] == "not_dispatched":
            message = "client input not ready; action not dispatched" if code == "CLIENT_INPUT_NOT_READY" else "action not dispatched"
            readiness = readiness_stage = None
            for stage in ("last_poll", "inspect"):
                bridge = (evidence.get(stage) or {}).get("bridge") or {}
                latest = bridge.get("latest")
                if isinstance(latest, dict) and isinstance(latest.get("input_readiness"), dict):
                    readiness = latest["input_readiness"]
                    readiness_stage = "recheck" if stage == "last_poll" else "inspect"
                    break
            lab_logging.warning("game_adapter", message, action=action["kind"], code=code,
                                decision_id=decision_id, step_id=step_id, evidence_ref=evidence_ref,
                                native_reason=evidence.get("reason"),
                                native_request_id=evidence.get("request_id"),
                                input_readiness_stage=readiness_stage,
                                input_readiness=readiness,
                                actor_attempts=evidence.get("actor_attempts"),
                                actor_elapsed_ms=evidence.get("actor_elapsed_ms"))
        return record

    def execution(self, execution_id):
        value = self.store.execution(execution_id)
        p.require(value["receipt"] is not None, "EFFECT_UNKNOWN", "Execution has no final dispatch receipt.")
        return wire.validate({key: value[key] for key in ("receipt", "updates", "view")}, "ExecutionRecord")

    def record_update(self, update):
        self.store.append_update(update)
        record = self.execution(update["execution_id"])
        self._event(record)
        return record

    def execution_progressed(self, execution_id, action, result) -> bool:
        """Verify logical post-action progress before treating an effect=unknown submission as stable."""
        record = self.execution(execution_id)
        facts = record["view"]["facts"]
        if facts["submission"] != "confirmed" or facts["effect"] != "unknown":
            return True
        if result["result"] == "technical_failure":
            return True
        state = result["snapshot"]["state"]
        phase = state["observation"]["phase"] if state["kind"] == "traditional" else state["phase"]
        if phase in ("terminal", "opponent_turn"):
            return True
        if result["result"] != "decision":
            return False
        before_frame, after_frame = self.execution_frame, self.last_frame
        if before_frame is None or after_frame is None or state["kind"] != "traditional":
            return True
        before_obs, after_obs = before_frame.observation, state["observation"]
        if after_obs["phase"] != before_obs["phase"]:
            return True
        if after_obs["phase"] in ("mulligan", "choice", "target", "option"):
            return after_frame.observation["state_hash"] != before_obs["state_hash"]
        b_opt = (before_frame.actor_bindings or {}).get("options_id")
        a_opt = (after_frame.actor_bindings or {}).get("options_id")
        if type(b_opt) is int and type(a_opt) is int and a_opt == b_opt:
            return False
        if after_obs["turn"] != before_obs["turn"] or after_obs["active_side"] != before_obs["active_side"]:
            return True
        after_ents = {e["entity_id"]: e for e in after_obs["entities"]}
        mana_avail = after_obs["self"]["resources"].get("mana_available")
        if type(mana_avail) is int:
            for cand in after_frame.candidates:
                if cand.get("kind") in ("play_minion", "cast_spell", "play_weapon", "play_location", "play_hero", "hero_power") and cand.get("payment") is None:
                    ent = after_ents.get(cand.get("source_entity_id"))
                    cost = (ent.get("attributes") or {}).get("cost") if ent is not None else None
                    currency = (ent.get("attributes") or {}).get("cost_currency") if ent is not None else None
                    if currency == "mana" and type(cost) is int and mana_avail < cost:
                        return False
        if not isinstance(action, dict):
            return True
        before_ents = {e["entity_id"]: e for e in before_obs["entities"]}
        kind = action.get("kind")
        src_id = action.get("source_entity_id")
        if kind == "attack" and type(src_id) is int:
            in_play = src_id in (after_obs["self"].get("board_entity_ids") or []) or src_id == after_obs["self"].get("hero_entity_id")
            if not in_play:
                return True
            b_src, a_src = before_ents.get(src_id), after_ents.get(src_id)
            if b_src is not None and a_src is not None:
                b_atks = (b_src.get("counters") or {}).get("attacks_this_turn")
                a_atks = (a_src.get("counters") or {}).get("attacks_this_turn")
                if type(b_atks) is int and type(a_atks) is int and a_atks > b_atks:
                    return True
                if not b_src["attributes"].get("exhausted") and a_src["attributes"].get("exhausted"):
                    return True
                return False
        if kind in ("play_minion", "play_weapon", "play_location", "play_hero", "cast_spell", "trade", "forge") and type(src_id) is int:
            if src_id not in (after_obs["self"].get("hand_entity_ids") or []):
                return True
            return after_ents.get(src_id) != before_ents.get(src_id) or after_obs["self"]["resources"] != before_obs["self"]["resources"]
        if kind == "hero_power" and type(src_id) is int:
            if src_id not in (after_obs["self"].get("hero_power_entity_ids") or []):
                return True
            a_src = after_ents.get(src_id)
            if a_src is not None and a_src["attributes"].get("exhausted") is True and not (before_ents.get(src_id) or {}).get("attributes", {}).get("exhausted"):
                return True
            return (after_obs["self"]["resources"] != before_obs["self"]["resources"]
                    or after_frame.observation["state_hash"] != before_obs["state_hash"])
        if kind == "activate_location" and type(src_id) is int:
            if src_id not in (after_obs["self"].get("board_entity_ids") or []):
                return True
            return after_ents.get(src_id) != before_ents.get(src_id)
        return True

    def observe_execution(self, execution_id, result):
        """Append only observed progress; never infer submission or random effects."""
        wire.validate(result, "ObservationResult")
        record = self.execution(execution_id)
        snapshot = result["snapshot"]
        p.require(snapshot["context"]["match_id"] == record["receipt"]["match_id"],
                  "MATCH_CHANGED", "Progress observation belongs to another logical match.")
        if record["view"]["facts"]["submission"] != "confirmed" or result["result"] == "technical_failure":
            return record
        state = snapshot["state"]
        phase = state["observation"]["phase"] if state["kind"] == "traditional" else state["phase"]
        progressed = self.execution_progressed(execution_id, self.execution_action, result)
        progress = "terminal" if phase == "terminal" else "awaiting_input" if phase in (
            "mulligan", "choice", "target", "option") else "resolving" if not progressed else \
            "stable" if result["result"] == "decision" or phase == "opponent_turn" else \
            "resolving" if phase == "resolving" else None
        if progress is None:
            return record
        facts = {**record["view"]["facts"], "progress": progress}
        if facts == record["view"]["facts"]:
            return record
        update = {"event_id": wire.new_id("execution-update"), "execution_id": execution_id,
            "match_id": record["receipt"]["match_id"], "receipt_sha256": record["view"]["receipt_sha256"],
            "revision": record["view"]["revision"] + 1, "facts": facts,
            "evidence_refs": [snapshot["context"]["snapshot_id"]], "observation_refs": [snapshot["context"]["snapshot_id"]]}
        updated = self.record_update(update)
        if (lab_logging.is_debug_enabled() and progress != "resolving" and self.execution_frame_id == execution_id
                and self.execution_action["kind"] == "activate_location"):
            self._log_volcano_readback(execution_id, snapshot)
        return updated

    def _log_volcano_readback(self, execution_id: str, snapshot: dict) -> None:
        before = self.execution_frame.observation
        entity_id = self.execution_action["source_entity_id"]
        source = next((e for e in before["entities"] if e["entity_id"] == entity_id), None)
        condition = observations.volcano_condition(source) if source is not None else None
        if condition is None:
            return
        after = (snapshot["state"].get("observation")
                 if snapshot["consistency"]["status"] == "coherent" else None)
        observed, witness = _volcano_damage_witness(before, after, entity_id)
        hint = condition["damage_hint"]
        comparison = ("not_comparable" if observed is None else "unknown_marker" if hint is None else
                      "agrees_with_hint" if observed == hint else "differs_from_hint")
        context = snapshot["context"]
        lab_logging.debug("gameplay.volcano", "activation readback",
                          match_id=context["match_id"], epoch=self.execution_frame.binding.get("epoch"),
                          turn=before["turn"], execution_id=execution_id,
                          before_observation=before["observation_id"], after_snapshot=context["snapshot_id"],
                          condition=condition, observed_hero_loss=observed, witness=witness, comparison=comparison)

    def report_plan(self, report):
        wire.validate(report, "PlanReport")
        self._event(report)

    def finish_match(self, result):
        wire.validate(result, "ObservationResult")
        p.require(result == self.last_result, "STATE_STALE", "Terminal must be the current adapter observation.")
        snapshot, state = result["snapshot"], result["snapshot"]["state"]
        phase = state["observation"]["phase"] if state["kind"] == "traditional" else state["phase"]
        outcome = self.last_frame.outcome if state["kind"] == "traditional" and self.last_frame is not None else state.get("outcome")
        p.require(phase == "terminal" and outcome in ("win", "loss", "draw"),
                  "EFFECT_UNKNOWN", "No independently confirmed terminal outcome.")
        event = {"match_id": snapshot["context"]["match_id"], "outcome": outcome,
                 "observation_ref": snapshot["context"]["snapshot_id"]}
        with self.store.connect() as db:
            for row in db.execute("SELECT event_json FROM game_adapter_events ORDER BY sequence"):
                old = json.loads(row[0])["payload"]
                if "outcome" in old and old["match_id"] == event["match_id"]:
                    p.require(old["outcome"] == outcome, "MATCH_CHANGED", "Confirmed terminal result changed.")
                    return old
        self._event(event)
        return event

    def _event(self, payload):
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            sequence = db.execute("SELECT COALESCE(MAX(sequence),0)+1 FROM game_adapter_events").fetchone()[0]
            event = {"schema_version": wire.VERSION, "message_type": "event", "contract_id": self.contract_id,
                     "event_id": wire.new_id("event"), "sequence": sequence, "payload": deepcopy(payload)}
            wire.validate(event, "event")
            db.execute("INSERT INTO game_adapter_events VALUES(?,?)", (sequence, p.canonical(event).decode()))
            # Same transaction as the event log: crashes cannot lose an event between log and outbox.
            db.execute("INSERT INTO v2_outbox(event_id,route,message_json) VALUES(?,?,?)",
                       (event["event_id"], "/v2/events", p.canonical(event).decode()))

    def read_events(self, cursor=0):
        with self.store.connect() as db:
            maximum = db.execute("SELECT COALESCE(MAX(sequence),0) FROM game_adapter_events").fetchone()[0]
            p.require(type(cursor) is int and 0 <= cursor <= maximum, "EVENT_CURSOR_GAP", "Unknown event cursor.")
            rows = db.execute("SELECT event_json FROM game_adapter_events WHERE sequence>? ORDER BY sequence LIMIT 256", (cursor,)).fetchall()
        events = [json.loads(row[0]) for row in rows]
        return {"cursor": events[-1]["sequence"] if events else cursor, "events": events, "gap": False}


class LiveDriver:
    """Use the verified owned reader/actors, never adopt an arbitrary running client."""

    def __init__(self, driver):
        self.driver = driver
        self.scope = driver.scope
        self.build = driver.build
        self.raw = None

    def capture(self):
        from . import private_store
        frame = self.driver.capture()
        self.raw = private_store.read(self.driver.failure_recorder.recent[-1])
        p.require(self.raw["status"] == "captured" and self.raw["main_thread_read"] and
                  self.raw["cleanup_confirmed"] is True, "CLEANUP_UNCONFIRMED", "No complete main-thread component evidence.")
        return frame

    def dispatch(self, action, frame):
        # Existing actor performs its own fresh main-thread revalidation immediately before its handler.
        return self.driver.dispatch(action, frame)

    def coverage_gaps(self, frame):
        return option_coverage_gaps(self.raw, frame)


TRANSIENT_LEGAL_ACTION_GAP_CODES = frozenset({
    "option_read_incomplete",
    "option_legality_unknown",
    "target_legality_unknown",
    "mulligan_replace_coverage_unknown",
    "location_state_not_ready",
    "board_slot_transition_unready",
    # Continuation phase (SUB_OPTION / OPTION_TARGET) UI fade-in lag before Actors materialize
    "continuation_continuation_row_not_visible",
    "continuation_continuation_cached_error_unknown",
    "target_continuation_identity_or_cache_unavailable",
    # Multi-choice / zero-choice GENERAL banner & Confirm NormalButton slide-in lag
    "general_choice_choice_selection_not_fully_visible",
    "general_choice_choice_exclusions_unknown",
    "general_choice_choice_selected_candidate_binding_incomplete",
    "general_choice_choice_candidate_not_visible",
    "general_choice_choice_ui_binding_unavailable",
    "general_choice_choice_confirm_control_unbound",
    "general_toggle_candidate_or_exclusion_unknown",
    "general_toggle_selected_changed",
    "general_confirm_control_unbound",
    "general_confirm_button_unready",
})


def frame_legal_action_gaps(raw, frame):
    """Collect legal-action coverage gaps on a projected Frame without dispatching."""
    if not isinstance(frame, observations.Frame):
        return []
    gaps = deepcopy(frame.actor_bindings.get("unsupported_options", []))
    if frame.observation["phase"] == "mulligan" and \
            "mulligan_replace_entity_ids" not in (frame.observation["choice"] or {}):
        gaps.append({"code": "mulligan_replace_coverage_unknown"})
    if raw is not None and frame.observation["phase"] == "main_action":
        gaps.extend(option_coverage_gaps(raw, frame))
    return gaps


def option_coverage_gaps(raw, frame):
    """Shared read-only coverage assessment; never resolves an unbound entity or dispatches."""
    if not isinstance(frame, observations.Frame) or frame.observation["phase"] != "main_action":
        return []
    packet = raw["observed"]["bridge"]["snapshot"]["components"]["legal_options"]["data"]["packet"]
    bound = set(frame.actor_bindings["options"].values())
    ignored = set(frame.actor_bindings.get("ignored_option_indices") or ())
    two_phase_subs = set(frame.actor_bindings.get("two_phase_sub_options") or ())
    two_phase_targets = set(frame.actor_bindings.get("two_phase_target_options") or ())
    transient_unready = set(frame.actor_bindings.get("transient_unready_options") or ())
    entity_map = {row["entity_id"]: row for row in frame.observation.get("entities", [])}

    def _visible_target_ok(eid: int) -> bool:
        ent = entity_map.get(eid)
        if ent is None:
            return False
        if ent["controller"] in ("self", "opponent") and ent["zone"] in ("hero", "play", "weapon", "hero_power"):
            return ent["card_type"] in ("hero", "minion", "location", "weapon", "hero_power")
        return ent["controller"] == "self" and ent["zone"] in ("hand", "secret")

    gaps = []
    rows = packet["options"]
    if rows["truncated"] or rows["source_count"] != rows["processed"] or rows["processed"] != len(rows["rows"]):
        gaps.append({"code": "option_coverage_incomplete"})
    for option in packet["options"]["rows"]:
        opt_idx = option["option_index"]
        main = option["main"]
        subs = option.get("subs")
        if option["type_name"] != "END_TURN" and (subs is None or subs.get("truncated") is not False or
                subs.get("source_count") != subs.get("processed") or subs.get("processed") != len(subs.get("rows", []))):
            gaps.append({"code": "sub_option_coverage_incomplete"})
        elif subs and subs.get("source_count", 0) > 0:
            if any((row.get("cached_error") or {}).get("cached_valid") is None for row in subs["rows"]):
                gaps.append({"code": "option_legality_unknown"})
            elif any((row.get("cached_error") or {}).get("cached_valid") is True for row in subs["rows"]) and \
                    opt_idx not in two_phase_subs and opt_idx not in ignored and opt_idx not in transient_unready:
                gaps.append({"code": "sub_options_not_supported"})
        if opt_idx in ignored:
            continue
        if option["type_name"] == "END_TURN":
            valid = True
        elif main is None or main.get("readable") is not True:
            if ((main or {}).get("cached_error") or {}).get("cached_valid") is not False:
                gaps.append({"code": "option_read_incomplete"})
            continue
        else:
            valid = (main.get("cached_error") or {}).get("cached_valid")
            if valid is None:
                gaps.append({"code": "option_legality_unknown"})
        if valid is True and opt_idx not in bound and opt_idx not in transient_unready:
            gaps.append({"code": "legal_option_unmapped"})
        if option["type_name"] == "END_TURN":
            continue
        if valid is True and main is not None:
            targets = main.get("targets")
            if targets is None or targets["truncated"] or targets["source_count"] != targets["processed"] or \
                    targets["processed"] != len(targets["rows"]):
                gaps.append({"code": "target_coverage_incomplete"})
                continue
            if opt_idx in transient_unready:
                if not (subs and subs.get("source_count", 0) > 0):
                    gaps.append({"code": "target_legality_unknown"})
                continue
            if opt_idx in two_phase_targets:
                has_valid_visible = False
                for target in targets["rows"]:
                    if target.get("readable") is not True:
                        if (target.get("cached_error") or {}).get("cached_valid") is not False:
                            gaps.append({"code": "target_legality_unknown"})
                    else:
                        allowed = (target.get("cached_error") or {}).get("cached_valid")
                        if allowed is None:
                            gaps.append({"code": "target_legality_unknown"})
                        elif allowed is True:
                            if _visible_target_ok(target["entity_id"]):
                                has_valid_visible = True
                            else:
                                gaps.append({"code": "legal_target_unmapped"})
                if targets["source_count"] > 0 and not has_valid_visible:
                    gaps.append({"code": "legal_target_unmapped"})
                continue
            mapped = {action.get("target_entity_id") for action in frame.candidates if
                frame.actor_bindings["options"].get(p.canonical(action).decode()) == opt_idx}
            for target in targets["rows"]:
                if target.get("readable") is not True:
                    if (target.get("cached_error") or {}).get("cached_valid") is not False:
                        gaps.append({"code": "target_legality_unknown"})
                else:
                    allowed = (target.get("cached_error") or {}).get("cached_valid")
                    if allowed is None:
                        gaps.append({"code": "target_legality_unknown"})
                    elif allowed is True and target["entity_id"] not in mapped:
                        gaps.append({"code": "legal_target_unmapped"})
    return gaps


class GameplaySessionBoundary:
    """Offline v2 contract wrapper over GameAdapter (observe / execute with local ACK flush)."""

    def __init__(self, adapter: GameAdapter, contract_id: str | None = None, *, in_process_ack: bool = True):
        self.adapter = adapter
        self.in_process_ack = in_process_ack
        if self.adapter.contract_id is None:
            self.adapter.bind_contract(contract_id or wire.new_id("contract"))

    def flush_local_acks(self) -> int:
        count = 0
        for _route, msg in self.adapter.store.pending_messages():
            payload = msg["payload"]
            exec_id = payload["receipt"]["execution_id"] if "receipt" in payload else None
            rev = payload["view"]["revision"] if "receipt" in payload else None
            ack = {
                "schema_version": wire.VERSION,
                "message_type": "ack",
                "contract_id": msg["contract_id"],
                "event_id": msg["event_id"],
                "payload_sha256": wire.digest(payload),
                "execution_id": exec_id,
                "revision": rev,
            }
            wire.validate(ack, "ack")
            self.adapter.store.ack_message(msg["event_id"], ack)
            count += 1
        return count

    def observe(self) -> dict:
        result = self.adapter.observe()
        if self.in_process_ack:
            self.flush_local_acks()
        return result

    def execute(self, candidate_id: str, expected_context: dict) -> dict:
        if self.in_process_ack:
            self.flush_local_acks()
        exec_id = wire.new_id("execution")
        record = self.adapter.execute(
            candidate_id,
            expected_context,
            exec_id,
            decision_id=wire.new_id("decision"),
            step_id=wire.new_id("step"),
        )
        if self.in_process_ack:
            self.flush_local_acks()
        facts = record["view"]["facts"]
        if facts["dispatch"] == "dispatched" and facts["submission"] in ("confirmed", "not_submitted") and record["receipt"]["code"] == "OK":
            after = self.adapter.observe()
            record = self.adapter.observe_execution(exec_id, after)
            if self.in_process_ack:
                self.flush_local_acks()
        return record
