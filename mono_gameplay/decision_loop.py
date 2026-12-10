"""Per-match decision loop: observe, request policy, execute, and ACK facts."""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import time

from mono_probe.process import ProbeError
from . import action_execution, job_control, lab_logging, game_observation as observations, decision_protocol_v1 as p
from . import game_adapter as adapters, policy_client as clients
from . import decision_contract_v2 as parts, decision_protocol_v2 as wire, decision_store as stores

MAX_TERMINAL_WAITS = 36
MAX_TRANSIENT_GAP_WAITS = 12
MAX_UNCHANGED_REFUSALS = 8
MAX_INPUT_READY_RETRIES = 2
INPUT_READY_RETRY_DELAY_S = .06
INPUT_READINESS_POLL_S = .25
INPUT_CONVERGENCE_BUDGET_S = 20.0
MAX_EXPIRED_STATE_WAITS = 80
MAX_LOADING_WAITS = 80


class DecisionSession:
    def __init__(self, client, adapter, *, clock=time.monotonic, sleep=time.sleep):
        self.client, self.adapter = client, adapter
        self.clock, self.sleep = clock, sleep
        self.contract = None
        self._reusable_observation = None
        self._pending_effect_check = None
        with adapter.store.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS v2_decision_sequences (match_id TEXT PRIMARY KEY, sequence INTEGER NOT NULL)")

    def next_sequence(self):
        match_id = self.adapter.control["match_id"]
        with self.adapter.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT sequence FROM v2_decision_sequences WHERE match_id=?", (match_id,)).fetchone()
            sequence = row[0] + 1 if row else 1
            db.execute("INSERT OR REPLACE INTO v2_decision_sequences VALUES(?,?)", (match_id, sequence))
        return sequence

    def open(self):
        self.contract = self.client.handshake()
        self.adapter.bind_contract(self.contract["contract_id"])
        self.client.flush()

    def report_plan(self, request, response, status, records, code):
        steps = []
        executions = dict(records)
        for step in response["actions"]:
            record = executions.get(step["step_id"])
            facts = record["view"]["facts"] if record else None
            outcome = "skipped" if facts is None else "not_dispatched" if facts["dispatch"] == "not_dispatched" else \
                "executed" if (facts["submission"] == "confirmed" or
                               (facts["dispatch"] == "dispatched" and facts["submission"] == "not_submitted" and
                                record["receipt"]["code"] == "OK")) else "unknown"
            steps.append({"step_id": step["step_id"], "execution_id": record["receipt"]["execution_id"] if record else None,
                          "outcome": outcome, "code": "OK" if outcome == "executed" else code})
        self.adapter.report_plan({"request_id": request["request_id"], "decision_id": response["decision_id"],
                                  "status": status, "code": code, "steps": steps})
        self.client.flush()
        return {"status": status, "code": code, "records": [record for _, record in records]}

    def decide_once(self, result, *, budget_ms=20000, max_actions=8, match_deadline=math.inf):
        with lab_logging.runtime_mode(skip_jsonschema=True):
            return self._decide_once_impl(result, budget_ms=budget_ms, max_actions=max_actions,
                                          match_deadline=match_deadline)

    def _wait_for_input(self, current, action, deadline, *, seq, step_index, match_deadline):
        """Only observe until this intent is ready, invalidated, or its wait cannot be resolved."""
        origin = current["snapshot"]
        original_observation = origin["state"]["observation"]
        context = origin["context"]
        semantic = self._input_wait_state(origin)
        observed = current
        waited = None
        invalidated = None
        expired_plan = False
        watchdog = min(deadline + INPUT_CONVERGENCE_BUDGET_S, match_deadline)
        while True:
            job_control.check_stop()
            snapshot = observed["snapshot"]
            state = snapshot["state"]
            observation = state["observation"] if state["kind"] == "traditional" else state
            facts = state.get("facts") or {}
            turn = observation.get("turn")
            phase = observation.get("phase")
            p.require(observed["result"] != "technical_failure",
                      observed["error_code"] or "LOCAL_SAFETY_STOP", "Observation failed while waiting for native input.")
            if (phase in ("terminal", "menu") or
                    (snapshot["consistency"]["status"] == "coherent" and (
                        phase in ("opponent_turn", "choice", "target", "option", "mulligan")
                        or facts.get("active_side") == "opponent"
                        or (type(turn) is int and turn > original_observation["turn"])))):
                return observed, "PHASE_INTERRUPTED"
            current_context = snapshot["context"]
            p.require(all(current_context[k] == context[k] for k in ("match_id", "connection_generation",
                                                                      "controller_session_id")),
                      "MATCH_CHANGED", "Match or controller changed while waiting for input.")
            if observed["result"] == "decision" and self._input_wait_state(snapshot) != semantic:
                return observed, "STATE_STALE"
            if self.clock() >= watchdog:
                lab_logging.warning("decision_loop", "input readiness wait unresolved at watchdog",
                                    seq=seq, step_index=step_index, readiness=waited, invalidated=invalidated)
                return observed, "input_wait_unresolved"
            if not expired_plan and self.clock() >= deadline:
                expired_plan = True
                lab_logging.info("decision_loop", "old plan expired; observing without input",
                                 seq=seq, step_index=step_index)
            if observed["result"] == "decision":
                read_deadline = watchdog if expired_plan else min(deadline, watchdog)
                readiness = self.adapter.probe_input_readiness(
                    action, current_context, timeout_s=min(4.0, max(0.001, read_deadline - self.clock())))
                remaining = observation.get("remaining_time_ms")
                time_expired = type(remaining) is int and remaining <= adapters.MIN_DISPATCH_REMAINING_MS
                if readiness is None:
                    return observed, "EXPIRED" if time_expired else None
                status = readiness["status"]
                if readiness.get("own_main_action") is True and time_expired and status in ("ready", "waiting"):
                    return observed, "EXPIRED"
                if status == "ready":
                    if self.clock() >= watchdog:
                        return observed, "input_wait_unresolved"
                    if invalidated is not None:
                        return observed, "STATE_STALE"
                    if expired_plan or self.clock() >= deadline:
                        return observed, "PLAN_TIME_BUDGET"
                    if waited is not None:
                        lab_logging.info("decision_loop", "native input became ready", seq=seq, step_index=step_index)
                    return observed, None
                if status == "refused":
                    raise p.DecisionError("UNSUPPORTED_ACTION", f"Native input readiness failed: {readiness['reason']}.")
                p.require(status in ("waiting", "changed", "invalidated", "recovering"),
                          "LOCAL_SAFETY_STOP", "Unknown input readiness status.")
                if status in ("invalidated", "recovering"):
                    invalidated = readiness
                if waited is None or waited["reason"] != readiness["reason"]:
                    lab_logging.info("decision_loop", "waiting for native input without dispatch",
                                     seq=seq, step_index=step_index, readiness=readiness)
                waited = readiness
            if (self.clock() + 4.0 < watchdog
                    and callable(probe_disconnect := getattr(self.adapter.driver, "probe_disconnect_status", None))):
                probe_disconnect()
            self.sleep(min(INPUT_READINESS_POLL_S, max(0, watchdog - self.clock())))
            if self.clock() >= watchdog:
                continue
            observed = self.adapter.observe(deadline=watchdog)
            self.client.flush()

    @staticmethod
    def _input_wait_state(snapshot):
        state = snapshot["state"]
        return ({**state, "observation": lab_logging.strip_volatile_observation_fields(state["observation"])},
                sorted(p.canonical(candidate["action"]) for candidate in snapshot["legal_actions"]))

    def _decide_once_impl(self, result, *, budget_ms=20000, max_actions=8, match_deadline=math.inf):
        t0 = self.clock()
        self._reusable_observation = None
        wire.validate(result, "ObservationResult")
        self.client.flush()
        seq = self.next_sequence()
        request = {"schema_version": wire.VERSION, "message_type": "decision_request",
            "request_id": wire.new_id("request"), "contract_id": self.contract["contract_id"],
            "decision_seq": seq, "decision_budget_ms": budget_ms, "plan_budget_ms": 30000, "max_actions": max_actions,
            "payload": deepcopy(result)}
        response = self.client.decide(request)
        if response["status"] != "act":
            if response["status"] == "wait":
                lab_logging.debug("decision_loop", "policy requested wait", seq=seq, wait_ms=response["wait_ms"])
                self.sleep(response["wait_ms"] / 1000)
            else:
                lab_logging.warning("decision_loop", "policy requested stop", seq=seq, reason=response.get("reason"))
            return self.report_plan(request, response, response["status"], [],
                                    "WAIT_COMPLETE" if response["status"] == "wait" else "STOP_REQUESTED")
        records = []
        current = result
        deadline = min(match_deadline, self.clock() + request["plan_budget_ms"] / 1000)
        for index, step in enumerate(response["actions"]):
            job_control.check_stop()
            if self.clock() >= deadline:
                lab_logging.warning("decision_loop", "plan time budget expired", seq=seq, step_index=index)
                return self.report_plan(request, response, "interrupted", records, "PLAN_TIME_BUDGET")
            context = current["snapshot"]["context"]
            if index:
                # Future intents are bound by the adapter to a NEW actual candidate.
                try:
                    candidate = self.adapter.bind_intent(step["action"], context)
                except p.DecisionError as error:
                    from mono_probe.probe import describe_error
                    describe_error(error, "v2_plan_binding")
                    lab_logging.debug("decision_loop", "tail intent rebinding stopped", seq=seq, code=error.code)
                    return self.report_plan(request, response, "interrupted", records, error.code)
            else:
                candidate = {"candidate_id": step["candidate_id"], "action": step["action"]}
            suppress_mouse_preview = False
            for attempt in range(MAX_INPUT_READY_RETRIES + 1):
                job_control.check_stop()
                state = current["snapshot"]["state"]
                if state["kind"] == "traditional" and state["observation"]["phase"] == "main_action":
                    try:
                        ready, interrupted = self._wait_for_input(
                            current, step["action"], deadline, seq=seq, step_index=index, match_deadline=match_deadline)
                    except (ProbeError, p.DecisionError) as error:
                        code = error.code if isinstance(error, p.DecisionError) else "PHASE_INTERRUPTED"
                        self.report_plan(request, response, "interrupted", records, code)
                        raise
                    if interrupted == "input_wait_unresolved":
                        self.report_plan(request, response, "interrupted", records, "CLIENT_INPUT_NOT_READY")
                        raise p.DecisionError("LOCAL_SAFETY_STOP",
                                              "Native input readiness remained unresolved; no further input.")
                    if interrupted is not None:
                        self._reusable_observation = ready
                        lab_logging.info("decision_loop", "discarded waiting action", seq=seq, code=interrupted)
                        return self.report_plan(request, response, "interrupted", records, interrupted)
                    if ready is not current:
                        current = ready
                        context = current["snapshot"]["context"]
                        candidate = self.adapter.bind_intent(step["action"], context)
                # The durable ledger admits one execution per step ID; preserve each refused attempt.
                attempt_step = wire.new_id("retry") if attempt else step["step_id"]
                record = self.adapter.execute(candidate["candidate_id"], context, wire.new_id("execution"),
                    decision_id=response["decision_id"], step_id=attempt_step, deadline=deadline,
                    suppress_mouse_preview=suppress_mouse_preview)
                records.append((step["step_id"], record))
                self.client.flush()
                facts = record["view"]["facts"]
                if (record["receipt"]["code"] != "CLIENT_INPUT_NOT_READY" or
                        (facts["dispatch"], facts["submission"]) != ("not_dispatched", "not_submitted")):
                    break
                suppress_mouse_preview |= (
                    self.adapter.sampled_mouse_preview_execution_id == record["receipt"]["execution_id"]
                )
                if attempt == MAX_INPUT_READY_RETRIES or self.clock() + INPUT_READY_RETRY_DELAY_S >= deadline:
                    return {**self.report_plan(request, response, "interrupted", records, "CLIENT_INPUT_NOT_READY"),
                            "input_retry_exhausted": context["decision_fingerprint"]}
                self.sleep(INPUT_READY_RETRY_DELAY_S)
                job_control.check_stop()
                fresh = self.adapter.observe()
                self.client.flush()
                fresh_context = fresh["snapshot"]["context"]
                if (fresh["result"] != "decision" or
                        fresh_context["decision_fingerprint"] != context["decision_fingerprint"]):
                    self._reusable_observation = fresh
                    break
                remaining = fresh["snapshot"]["state"]["observation"]["remaining_time_ms"]
                if type(remaining) is int and remaining <= adapters.MIN_DISPATCH_REMAINING_MS:
                    self._reusable_observation = fresh
                    break
                if self.clock() >= deadline:
                    return {**self.report_plan(request, response, "interrupted", records, "CLIENT_INPUT_NOT_READY"),
                            "input_retry_exhausted": context["decision_fingerprint"]}
                try:
                    candidate = self.adapter.bind_intent(step["action"], fresh_context)
                except p.DecisionError as error:
                    if error.code not in ("STATE_STALE", "ACTION_NO_LONGER_LEGAL"):
                        raise
                    return self.report_plan(request, response, "interrupted", records, error.code)
                current, context = fresh, fresh_context
            if facts["dispatch"] == "unknown" or facts["submission"] == "unknown":
                lab_logging.warning("decision_loop", "execution outcome unknown; halting immediately", seq=seq, action=step["action"])
                self.report_plan(request, response, "interrupted", records, "EFFECT_UNKNOWN")
                raise p.DecisionError("EFFECT_UNKNOWN", "Execution is unknown; keep its ID and stop all further input.")
            if facts["dispatch"] == "not_dispatched":
                return self.report_plan(request, response, "interrupted", records, record["receipt"]["code"])
            exec_id = record["receipt"]["execution_id"]
            has_more_steps = index < len(response["actions"]) - 1
            wait_cap = min(deadline, self.clock() + 5.0)
            while True:
                current = self.adapter.observe()
                records[-1] = (step["step_id"], self.adapter.observe_execution(exec_id, current))
                self.client.flush()
                if self.adapter.execution_progressed(exec_id, step["action"], current):
                    self._pending_effect_check = None
                    break
                if current["result"] != "decision":
                    self._pending_effect_check = (exec_id, deepcopy(step["action"]))
                    if not has_more_steps or self.clock() >= wait_cap:
                        break
                    self.sleep(0.06)
                    continue
                cur_state = current["snapshot"]["state"]
                rem_ms = cur_state["observation"].get("remaining_time_ms") if cur_state["kind"] == "traditional" else None
                if type(rem_ms) is int and rem_ms <= adapters.MIN_DISPATCH_REMAINING_MS:
                    break
                if self.clock() >= wait_cap:
                    self.report_plan(request, response, "interrupted", records, "STATE_STALE")
                    raise p.DecisionError(
                        "STATE_STALE",
                        "Submitted action did not reflect in logical game state within readiness budget; halting without replay.",
                    )
                self.sleep(0.06)
            if has_more_steps:
                changed = self.adapter.continuation_code(step["action"], current)
                if changed is not None:
                    return self.report_plan(request, response, "interrupted", records, changed)
        if getattr(self.adapter.driver, "reuse_post_execution_observation", False) and (
            not records or self.adapter.execution_progressed(exec_id, response["actions"][-1]["action"], current)
        ):
            self._reusable_observation = deepcopy(current)
        elapsed_ms = int(round((self.clock() - t0) * 1000))
        kinds = [s["action"].get("kind") for s in response["actions"]]
        obs_dict = result["snapshot"]["state"].get("observation") if result["snapshot"]["state"].get("kind") == "traditional" else {}
        lab_logging.info("decision_loop", "decision executed", seq=seq, turn=(obs_dict or {}).get("turn"), actions=kinds, elapsed_ms=elapsed_ms)
        return self.report_plan(request, response, "executed", records, "OK")

    def _consume_reusable_observation(self):
        cached = self._reusable_observation
        self._reusable_observation = None
        return cached

    def run(self, *, max_decisions=100, max_seconds=1800):
        with lab_logging.runtime_mode(skip_jsonschema=True):
            return self._run_impl(max_decisions=max_decisions, max_seconds=max_seconds)

    def _run_impl(self, *, max_decisions=100, max_seconds=1800):
        p.require(type(max_decisions) is int and max_decisions > 0 and type(max_seconds) in (int, float) and
                  math.isfinite(max_seconds) and 0 < max_seconds <= 7200,
                  "PLAN_TIME_BUDGET", "Use a bounded positive decision/time window.")
        if self.contract is None:
            self.open()
        self._reusable_observation = None
        self._pending_effect_check = None
        summary = {"protocol": wire.VERSION, "status": "running", "decisions": 0, "executions": 0,
                   "scope": self.adapter.driver.scope, "game_completed": False}
        deadline = self.clock() + max_seconds
        waits = refusals = terminal_waits = transient_gap_waits = loading_waits = 0
        last_refusal = None
        expired_fingerprint = None
        expired_state_waits = 0
        input_retry_exhausted = None
        input_retry_waits = 0
        probe_disconnect = getattr(self.adapter.driver, "probe_disconnect_status", None)
        while self.clock() < deadline and summary["decisions"] < max_decisions:
            job_control.check_stop()
            self.client.flush()
            self.adapter.store.require_resolved()
            reused = self._consume_reusable_observation()
            result = reused if reused is not None else self.adapter.observe()
            self.client.flush()
            p.require(result["result"] != "technical_failure", result["error_code"] or "LOCAL_SAFETY_STOP",
                      "V2 adapter reported a technical observation failure; no input.")
            snapshot = result["snapshot"]
            state = snapshot["state"]
            phase = state["observation"]["phase"] if state["kind"] == "traditional" else state["phase"]
            if phase == "terminal":
                terminal_outcome = (
                    self.adapter.last_frame.outcome
                    if state["kind"] == "traditional" and getattr(self.adapter, "last_frame", None) is not None
                    else state.get("outcome")
                )
                if terminal_outcome in ("win", "loss", "draw"):
                    end = self.adapter.finish_match(result)
                    self.client.flush()
                    summary.update(status="completed", game_completed=True, outcome=end["outcome"])
                    return summary
                terminal_waits += 1
                p.require(terminal_waits <= MAX_TERMINAL_WAITS, "EFFECT_UNKNOWN", "No independently confirmed terminal outcome.")
                self.sleep(.25)
                continue
            terminal_waits = 0
            if result["result"] != "decision":
                if callable(probe_disconnect):
                    probe_disconnect()
                if phase == "loading":
                    if loading_waits >= MAX_LOADING_WAITS:
                        raise p.DecisionError(
                            "PHASE_INTERRUPTED",
                            "Client remained in loading without entering gameplay past bounded wait window.",
                        )
                    loading_waits += 1
                else:
                    loading_waits = 0
                if snapshot["quality"]["legal_actions"] == "incomplete":
                    legal_gap_codes = {
                        row["code"] for row in snapshot["quality"]["gaps"] if row["dimension"] == "legal_actions"
                    }
                    p.require(
                        bool(legal_gap_codes) and legal_gap_codes <= adapters.TRANSIENT_LEGAL_ACTION_GAP_CODES,
                        "UNSUPPORTED_ACTION",
                        "A legal game action is not fully mapped; fix the adapter instead of hiding it.",
                    )
                    transient_gap_waits += 1
                    p.require(
                        transient_gap_waits <= MAX_TRANSIENT_GAP_WAITS,
                        "UNSUPPORTED_ACTION",
                        "A legal game action remained unreadable past the animation window; fix the adapter instead of hiding it.",
                    )
                else:
                    transient_gap_waits = 0
                self.sleep(.25)
                continue
            loading_waits = 0
            transient_gap_waits = 0
            if self._pending_effect_check is not None:
                p_exec_id, p_action = self._pending_effect_check
                if self.adapter.execution_progressed(p_exec_id, p_action, result):
                    self._pending_effect_check = None
                else:
                    self.sleep(0.06)
                    continue
            fingerprint = snapshot["context"]["decision_fingerprint"]
            remaining = state["observation"].get("remaining_time_ms")
            time_expired = type(remaining) is int and remaining <= adapters.MIN_DISPATCH_REMAINING_MS
            if expired_fingerprint is not None:
                if fingerprint == expired_fingerprint and time_expired:
                    expired_state_waits += 1
                    p.require(
                        expired_state_waits <= MAX_EXPIRED_STATE_WAITS,
                        "LOCAL_SAFETY_STOP",
                        "Expired decision state did not advance; preserve evidence without recomputing or resending.",
                    )
                    self.sleep(.25)
                    continue
                if fingerprint == expired_fingerprint and not time_expired:
                    lab_logging.info(
                        "decision_loop",
                        "turn timer reset cleared expired-state wait",
                        remaining_ms=remaining,
                        fingerprint=fingerprint,
                    )
                expired_fingerprint = None
                expired_state_waits = 0
            if time_expired:
                expired_fingerprint = fingerprint
                expired_state_waits = 0
                lab_logging.warning(
                    "decision_loop",
                    "decision time expired; waiting for state advance without policy or input",
                    remaining_ms=remaining,
                    fingerprint=fingerprint,
                )
                self.sleep(.25)
                continue
            if fingerprint == input_retry_exhausted:
                input_retry_waits += 1
                p.require(input_retry_waits < MAX_UNCHANGED_REFUSALS, "LOCAL_SAFETY_STOP",
                          "Client input remained unavailable in the same state after bounded retries; no further input.")
                self.sleep(.25)
                continue
            input_retry_exhausted, input_retry_waits = None, 0
            summary["decisions"] += 1
            outcome = self.decide_once(result, match_deadline=deadline)
            summary["executions"] += len(outcome["records"])
            if outcome["status"] == "stop":
                summary["status"] = "policy_stopped"
                return summary
            waits = waits + 1 if outcome["status"] == "wait" else 0
            p.require(waits <= 10, "PLAN_TIME_BUDGET", "Repeated strategy waits exhausted their bound.")
            if outcome["status"] == "interrupted":
                input_retry_exhausted = outcome.get("input_retry_exhausted")
                if callable(probe_disconnect):
                    probe_disconnect(force=True)
                key = fingerprint
                if outcome["code"] == "EXPIRED":
                    expired_fingerprint = key
                    expired_state_waits = 0
                refusals = refusals + 1 if key == last_refusal else 1
                last_refusal = key
                p.require(refusals < MAX_UNCHANGED_REFUSALS, "LOCAL_SAFETY_STOP", "Same unchanged state refused repeatedly; preserve evidence.")
                if refusals > 1:
                    self.sleep(.35)
            else:
                refusals, last_refusal = 0, None
        raise p.DecisionError("PLAN_TIME_BUDGET", "V2 session expired without an independently confirmed terminal.")


class SyntheticDriver:
    """Public v2 integration fixture with explicit synthetic receipts; no game connection."""

    scope = "synthetic_v2"

    def __init__(self):
        fixture = p.loads(
            (p.ROOT / "docs/strategy-api/examples/decision-request.synthetic.json").read_bytes(),
            p.REQUEST_BYTES,
        )
        self.frame = observations.from_request(
            fixture,
            binding={"client_build": "synthetic-build", "source": "synthetic", "match": "synthetic-match-A"},
        )
        self.backend = self
        self.captures = self.dispatches = 0

    def capture(self):
        self.captures += 1
        observation = p.new_observation(
            self.frame.observation,
            f"synthetic-live-{self.captures}",
            time.time_ns() // 1_000_000,
        )
        return replace(self.frame, observation=observation)

    def dispatch(self, action, frame):
        p.require(
            frame.binding == self.frame.binding and action in self.frame.candidates,
            "ACTION_NO_LONGER_LEGAL",
            "Synthetic scenario does not offer that exact action.",
        )
        self.dispatches += 1
        observation = deepcopy(self.frame.observation)
        entities = {row["entity_id"]: row for row in observation["entities"]}
        if action["kind"] == "play_minion":
            entity_id = action["source_entity_id"]
            observation["self"]["hand_entity_ids"].remove(entity_id)
            observation["self"]["board_entity_ids"].append(entity_id)
            entity = entities[entity_id]
            observation["self"]["resources"]["mana_available"] -= entity["attributes"]["cost"]
            observation["self"]["resources"]["mana_used"] += entity["attributes"]["cost"]
            entity.update(zone="play", visibility="public", position=len(observation["self"]["board_entity_ids"]) - 1)
            entity["attributes"].update(exhausted=True, attacks_remaining=0)
        elif action["kind"] == "attack":
            entities[action["source_entity_id"]]["attributes"].update(exhausted=True, attacks_remaining=0)
            entities[action["target_entity_id"]]["attributes"]["health"] -= entities[action["source_entity_id"]]["attributes"]["attack"]
        elif action["kind"] == "end_turn":
            observation.update(phase="terminal", active_side=None)
        else:
            raise p.DecisionError(
                "UNSUPPORTED_ACTION",
                "Synthetic fixture only exercises minion, attack and end-turn.",
            )
        self.frame = replace(
            self.frame,
            observation=p.new_observation(
                observation,
                f"synthetic-after-{self.dispatches}",
                time.time_ns() // 1_000_000,
            ),
            candidates=[row for row in self.frame.candidates if row != action and row["kind"] != "hero_power"],
            outcome="loss" if action["kind"] == "end_turn" else None,
        )
        return action_execution.ActionResult(
            "effect_confirmed",
            "OK",
            {
                "scope": "synthetic_only",
                "real_game_input_sent": False,
                "action": action,
                "dispatch_count": self.dispatches,
            },
        )


def synthetic_binding():
    return {"status": "confirmed", "observed_game_id": "synthetic-game", "match_id": "synthetic-match",
        "controller_session_id": wire.new_id("controller"), "connection_generation": 1,
        "start_execution_id": "synthetic-start", "unresolved_execution_ids": [],
        "checks": dict.fromkeys(parts.BINDING_CHECKS, "verified"), "evidence_refs": ["synthetic-owned-start"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--live", action="store_true", help="Explicitly start a NEW owned practice match; never resumes unknown input.")
    mode.add_argument("--resume", metavar="RECORDS", help="Resume a resolved v2-owned match in the same live client; never resends Start.")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8765")
    parser.add_argument("--records", default=str(p.ROOT / "local/strategy-v2-loop" / wire.new_id("run")))
    parser.add_argument("--opponent-class")
    parser.add_argument("--difficulty", choices=("normal", "expert"), default="normal")
    parser.add_argument("--max-decisions", type=int, default=100)
    parser.add_argument("--max-seconds", type=float, default=1800)
    args = parser.parse_args(argv)
    if args.max_decisions <= 0 or not math.isfinite(args.max_seconds) or not 0 < args.max_seconds <= 7200:
        parser.error("Use positive max-decisions and finite max-seconds in (0,7200]; no game has been started.")
    if args.resume and (args.opponent_class is not None or not (Path(args.resume) / "v2-owned-identity.json").is_file()):
        parser.error("Resume needs an existing v2-owned journal and cannot change its opponent.")
    journal = stores.DecisionStore(args.resume or args.records)
    client = clients.PolicyClient(args.endpoint, journal)
    adapter = None
    try:
        names = ("decision_loop.py", "game_adapter.py", "decision_protocol_v2.py", "decision_contract_v2.py",
                 "policy_client.py", "decision_store.py", "policies/cannon_warrior/rules.py")
        journal.artifact(wire.new_id("v2-sources") + ".json", {
            "schema_sha256": wire.fingerprint(), "schema": wire.schema(),
            "sources": {name: (Path(__file__).parent / name).read_text() for name in names}})
        welcome = client.handshake()
        client.flush()
        if args.synthetic:
            adapter = adapters.GameAdapter(SyntheticDriver(), journal, synthetic_binding())
            session = DecisionSession(client, adapter)
            session.contract = welcome
            adapter.bind_contract(welcome["contract_id"])
            result = session.run(max_decisions=args.max_decisions, max_seconds=args.max_seconds)
        else:
            raise p.DecisionError(
                "UNSUPPORTED_ACTION",
                "Live matches are owned by game_service and match_lifecycle; use service_stack or job_match_scheduler.",
            )
    except (Exception, KeyboardInterrupt) as error:
        from mono_probe.probe import describe_error
        result = {"status": "stopped", "protocol": wire.VERSION, "error": describe_error(error, "decision_loop")}
    journal.artifact(wire.new_id("session-result") + ".json", result)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
