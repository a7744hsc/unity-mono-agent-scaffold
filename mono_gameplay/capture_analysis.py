"""Evidence-based capture classification and coverage; never grants game input."""

from collections import Counter

CLASSIFIER = "component_phase_v2"
STEP_NAMES = {1: "BEGIN_FIRST", 2: "BEGIN_SHUFFLE", 3: "BEGIN_DRAW", 4: "BEGIN_MULLIGAN",
              6: "MAIN_READY", 9: "MAIN_START", 10: "MAIN_ACTION", 12: "MAIN_END",
              13: "MAIN_NEXT", 14: "FINAL_WRAPUP", 15: "FINAL_GAMEOVER", 16: "MAIN_CLEANUP",
              17: "MAIN_START_TRIGGERS"}


def component_quality(snapshot):
    """Keep block availability distinct from containers and individual visible rows."""
    components = snapshot["components"]
    containers = {}

    def describe(name, block, container, rows_key, complete_key=None):
        source = components[block]
        if source["status"] != "captured":
            containers[name] = {"status": "not_captured", "rows": 0, "readable": 0,
                                "reasons": [source["reason"]]}
            return
        if container is None:
            data = source["data"]
            reasons = data.get("unknown") or []
            if name in ("local_board", "opponent_board"):
                other = "opponent_" if name == "local_board" else "local_"
                reasons = [reason for reason in reasons if not reason.startswith(other)]
            containers[name] = {"status": "unavailable", "rows": 0, "readable": 0,
                                "reasons": reasons or ["container_unavailable"]}
            return
        rows = container[rows_key]
        readable = sum(row.get("readable") is True for row in rows)
        complete = readable == len(rows) and container.get("truncated") is False
        coverage = container.get(complete_key) is True if complete_key else \
            container["processed"] == container["source_count"] == len(rows)
        complete = complete and coverage
        reasons = sorted({row.get("reason") or "row_unreadable" for row in rows if row.get("readable") is not True})
        if container.get("truncated") is not False:
            reasons.append("container_truncated_or_unknown")
        if not complete and not reasons:
            reasons.append("container_coverage_incomplete")
        containers[name] = {"status": "complete" if complete else "partial",
                            "rows": len(rows), "readable": readable, "reasons": reasons}

    hand = components["hand"]
    hand_data = hand["data"] if hand["status"] == "captured" else {}
    describe("hand", "hand", hand_data.get("local_hand"), "cards", "complete_within_hand_zone")
    board = components["public_board"]
    boards = (board["data"].get("boards") or {}) if board["status"] == "captured" else {}
    for side in ("local", "opponent"):
        describe(side + "_board", "public_board", boards.get(side), "cards", "complete_within_play_zone")
    options = components["legal_options"]
    choice = options["data"].get("choices") if options["status"] == "captured" else None
    describe("choice_candidates", "legal_options", choice["entities"] if choice else None, "rows")
    if options["status"] == "captured" and choice is None:
        containers["choice_candidates"] = {"status": "not_present", "rows": 0, "readable": 0, "reasons": []}
    if "choice_ui" in components:
        ui = components["choice_ui"]
        if ui["status"] != "captured":
            describe("choice_buttons", "choice_ui", None, "rows")
        elif ui["data"]["active"]:
            bindings = ui["data"]["candidate_bindings"]
            describe("choice_buttons", "choice_ui", {"source_count": 2, "processed": len(bindings),
                     "truncated": False, "rows": [{"readable": True} for _ in bindings]}, "rows")
        else:
            containers["choice_buttons"] = {"status": "not_present", "rows": 0, "readable": 0, "reasons": []}
    return {"format": "visible_container_quality_v1", "containers": containers}


class FieldCoverage:
    def __init__(self):
        self.samples = 0
        self.containers = {}
        self.rows = {}
        self.gaps = Counter()

    def observe(self, snapshot):
        quality = component_quality(snapshot)
        self.samples += 1
        for name, row in quality["containers"].items():
            self.containers.setdefault(name, Counter())[row["status"]] += 1
            counts = self.rows.setdefault(name, Counter())
            counts.update(observed=row["rows"], readable=row["readable"], unreadable=row["rows"] - row["readable"])
            self.gaps.update(name + ":" + reason for reason in row["reasons"])
        return quality

    def export(self):
        return {"format": "visible_container_coverage_v1", "component_samples": self.samples,
                "container_counts": {name: dict(counts) for name, counts in self.containers.items()},
                "row_counts": {name: dict(counts) for name, counts in self.rows.items()},
                "gap_counts": dict(self.gaps)}


def classify(snapshot):
    components = snapshot["components"]
    available = {name: row["data"] for name, row in components.items() if row["status"] == "captured"}
    result = {"classifier": CLASSIFIER, "state_code": "UNCLASSIFIED", "phase": "unknown",
              "turn_owner": "unknown", "input_owner": "unknown", "input_status": "not_checked",
              "action_submission": "not_observed", "game_input_allowed": False,
              "evidence": [], "missing": [name + ":" + row["reason"] for name, row in components.items()
                                         if row["status"] != "captured"],
              "observation_quality": "partial" if len(available) != len(components) else "captured",
              "input_permission_verified": False, "suggested_action_types": []}
    phase = available.get("phase")
    if phase is None:
        dynamic = available.get("dynamic")
        if dynamic and dynamic.get("model_state", {}).get("name") == "COMPLETE":
            result.update(state_code="TERMINAL_OBSERVED", phase="terminal", input_owner="none",
                          epoch=dynamic.get("match_epoch_sha256"))
            result["evidence"].append("dynamic.COMPLETE_phase_unavailable")
        result["missing"].append("phase_unavailable")
        return result
    result["epoch"] = phase["match_epoch_sha256"]
    result["raw_step"] = phase["step"]
    result["input_status"] = "permitted_observed" if phase["input_permitted"] is True else \
        "blocked_observed" if phase["input_permitted"] is False else "unknown"
    if phase["game_type_raw"] not in (1, 5, 42):
        result["state_code"] = "UNSUPPORTED_MODE"
        return result
    model = phase["model_state"]["name"]
    if model == "COMPLETE":
        result.update(state_code="TERMINAL_OBSERVED", phase="terminal", input_owner="none")
        result["evidence"].append("phase.model_state.COMPLETE")
        return result
    local, other = phase["local_current_tag"], phase["opponent_current_tag"]
    if local and other:
        result["missing"].append("conflicting_turn_owners")
        return result
    if local and not other:
        result["turn_owner"] = "self"
    elif other and not local:
        result["turn_owner"] = "opponent"
    step = phase["step"]["name"]
    choice = phase["choices"]
    if choice and phase["response"]["name"] == "CHOICE":
        result.update(state_code="WAIT_SELF_MULLIGAN" if choice["choice_type_name"] == "MULLIGAN" else "WAIT_SELF_CHOICE",
                      phase="mulligan" if choice["choice_type_name"] == "MULLIGAN" else "choice", input_owner="self")
        result["evidence"].append("raw_local_choice_packet_not_render_readiness")
        if "rich" not in available:
            result["missing"].append("rendered_choice_details_unavailable")
        return result
    transition_groups = {
        "WAIT_MATCH_READY": {"BEGIN_FIRST", "BEGIN_SHUFFLE", "BEGIN_DRAW", "BEGIN_REPLACE", "BEGIN_SECOND"},
        "WAIT_MULLIGAN_PROGRESS": {"BEGIN_MULLIGAN"},
        "WAIT_TURN_START": {"MAIN_BEGIN", "MAIN_READY", "MAIN_START", "MAIN_START_TRIGGERS"},
        "WAIT_TURN_END": {"MAIN_END", "MAIN_CLEANUP", "MAIN_NEXT"},
        "WAIT_GAME_END": {"FINAL_WRAPUP", "FINAL_GAMEOVER"},
    }
    for code, names in transition_groups.items():
        if step in names:
            result.update(state_code=code, phase=code.lower().removeprefix("wait_"), input_owner="none")
            result["evidence"].append("authenticated_STEP." + step)
            return result
    if phase["game_busy"] is True:
        result.update(state_code="WAIT_RESOLUTION", phase="resolving", input_owner="none")
        result["evidence"].append("phase.game_busy")
    elif result["turn_owner"] == "opponent":
        result.update(state_code="WAIT_OPPONENT_ACTION", phase="opponent_turn", input_owner="opponent")
        result["evidence"].append("opponent_current_no_local_choice")
    elif result["turn_owner"] == "self" and step == "MAIN_ACTION":
        response = phase["response"]["name"]
        names = {"OPTION": ("WAIT_SELF_ACTION", "main_action"), "OPTION_TARGET": ("WAIT_SELF_TARGET", "target"),
                 "OPTION_REVERSE_TARGET": ("WAIT_SELF_TARGET", "reverse_target"),
                 "SUB_OPTION": ("WAIT_SELF_OPTION", "option"), "NONE": ("WAIT_INPUT_PROGRESS", "input_progress")}
        if response in names:
            code, kind = names[response]
            result.update(state_code=code, phase=kind, input_owner="none" if response == "NONE" else "self")
            result["evidence"].append("MAIN_ACTION.response." + response)
            if response == "OPTION" and phase["input_permitted"] is False:
                result["state_code"] = "WAIT_INPUT_READY"
                result["evidence"].append("input_permitted_false")
            if response == "NONE":
                result["missing"].append("progress_reason_not_proven_no_submission_inferred")
        else:
            result["missing"].append("response_unclassified")
    else:
        result["missing"].append("phase_unclassified")
    return result


class Coverage:
    def __init__(self):
        self.epochs = {}

    def observe(self, classification, elapsed_ms, raw_snapshot=None):
        epoch = classification.get("epoch")
        if not epoch:
            return
        row = self.epochs.setdefault(epoch, {"epoch": epoch, "first_ms": elapsed_ms, "last_ms": elapsed_ms,
                                           "states": [], "turns": [], "mulligan_observed": False,
                                           "terminal_observed": False, "menu_after_terminal": False})
        row["last_ms"] = elapsed_ms
        code = classification["state_code"]
        if code not in row["states"]:
            row["states"].append(code)
        row["mulligan_observed"] |= code in ("WAIT_SELF_MULLIGAN", "WAIT_MULLIGAN_PROGRESS")
        row["terminal_observed"] |= code == "TERMINAL_OBSERVED"
        phase = ((raw_snapshot or {}).get("components", {}).get("phase") or {}).get("data")
        if phase and phase["turn"] is not None and phase["turn"] not in row["turns"]:
            row["turns"].append(phase["turn"])

    def menu(self):
        if self.epochs:
            row = next(reversed(self.epochs.values()))
            row["menu_after_terminal"] |= row["terminal_observed"]

    def export(self):
        return {"epochs": list(self.epochs.values()), "fully_observed_game_lifecycles": sum(
            row["mulligan_observed"] and row["terminal_observed"] and row["menu_after_terminal"]
            for row in self.epochs.values()), "recording_finished_is_not_game_completed": True,
            "manual_actions_observed": False}


def legacy_components(snapshot):
    visible = snapshot["visible"]
    dynamic, options = visible["dynamic"], visible.get("legal_options")
    components = {name: {"status": "unavailable", "data": None, "reason": "not_in_legacy_record"}
                  for name in ("phase", "dynamic", "hand", "public_board", "legal_options", "rich")}
    for name in ("dynamic", "hand", "public_board", "legal_options"):
        if visible.get(name) is not None:
            components[name] = {"status": "captured", "data": visible[name], "reason": None}
    if not options or not dynamic.get("local_binding"):
        return {"components": components}
    flags = options["phase"]
    raw_step = flags["step_tag"]
    choice = options["choices"]
    phase = {"match_epoch_sha256": dynamic.get("match_epoch_sha256"), "step": {
                "raw": raw_step, "name": STEP_NAMES.get(raw_step)},
             "scene_raw": dynamic["scene"]["current_raw"], "turn": dynamic.get("turn"),
             "model_state": dynamic["model_state"], "game_type_raw": snapshot["strategy"]["game_type_raw"],
             "response": flags["response"] or {"name": None, "raw": None},
             "local_current_tag": flags["local_current_tag"], "opponent_current_tag": flags["opponent_current_tag"],
             "game_busy": flags["game_busy"], "input_permitted": None,
             "choices": choice, "actions_allowed": False}
    components["phase"] = {"status": "captured", "data": phase, "reason": None}
    components["rich"] = {"status": "captured", "data": snapshot["strategy"], "reason": None}
    return {"scope": "legacy_read_reinterpretation_not_new_observation", "components": components}
