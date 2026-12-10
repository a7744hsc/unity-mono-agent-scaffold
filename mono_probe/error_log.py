"""Private append-only probe diagnostics; collecting evidence never operates the client."""

import argparse
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import stat
import sys
import time
import traceback

from .process import ProbeError

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "local/probe-errors"
CONTEXT = ContextVar("probe_error_context", default={})
MAX_FINDINGS = 128
MAX_RECORD_BYTES = 256 * 1024
CAPABILITY_GAPS = frozenset((
    "input_permission_not_checked", "current_ui_selection_not_in_profile",
    "choice_rendered_identity_not_in_profile", "not_in_visible_frame",
))
EXPECTED_ABSENCE = frozenset((
    "not_loaded_gameplay", "not_active_or_playstate_unknown", "not_active_or_playstate_unknown_or_inconsistent",
    "state_tag_not_read_or_missing", "playstate_not_read_or_missing",
    "turn_hero_mana_not_active_or_unverified", "local_hand_unavailable", "public_board_unavailable",
))
TRANSIENT = frozenset((
    "source_changed", "model_changed_during_read", "card_transition_or_zone_changed",
    "card_actor_not_shown_or_ready", "actor_missing", "actor_entity_binding_or_assets_pending",
    "actor_hidden_or_card_binding_changed", "local_play_layout_updating", "opponent_play_layout_updating",
    "hand_layout_updating", "local_hand_zone_not_ready", "response_blocked", "response_packet_blocked",
    "game_state_busy", "not_stable_local_main_action",
))


def _private_directory(path):
    path = Path(path)
    if path.exists() or path.is_symlink():
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ProbeError("error_log_privacy", "Diagnostics require owned private, unlinked directories.")
        return
    if path == LOCAL:
        parent = path.parent
        if parent.is_symlink() or parent.exists() and not parent.is_dir():
            raise ProbeError("error_log_privacy", "The local evidence root must be a real directory.")
    else:
        _private_directory(path.parent)
    try:
        path.mkdir(mode=0o700, parents=path == LOCAL, exist_ok=False)
    except FileExistsError:
        _private_directory(path)


def _write(path, record):
    encoded = (json.dumps(record, ensure_ascii=True, allow_nan=False, indent=2) + "\n").encode()
    if len(encoded) > MAX_RECORD_BYTES:
        raise ProbeError("error_log_size", "Diagnostic record exceeded its bounded private envelope.")
    _private_directory(LOCAL)
    _private_directory(path.parent)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(encoded)


def emit(kind, *, findings, evidence=None, exception=None, stage=None):
    stamp = datetime.now(timezone.utc)
    event_id = secrets.token_hex(16)
    record = {"schema": 1, "event_id": event_id, "kind": kind,
        "recorded_at_ms": time.time_ns() // 1_000_000, "context": dict(CONTEXT.get()),
        "stage": stage, "findings": findings[:MAX_FINDINGS], "findings_truncated": len(findings) > MAX_FINDINGS,
        "evidence": evidence, "game_input_sent": False, "fresh_probe_performed": False,
        "automatic_code_repair_performed": False}
    if exception is not None:
        record["exception"] = exception
    log_target = record["context"].get("target")
    if type(log_target) is dict:
        record["target_lifetime_sha256"] = hashlib.sha256(
            json.dumps(log_target, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    path = LOCAL / stamp.strftime("%Y-%m-%d") / (event_id + ".json")
    _write(path, record)
    return path


def _failure(error):
    issue = {"code": "probe_error_log_write_failed", "type": type(error).__name__,
             "message": str(error).replace(str(Path.home()), "~")[:1200]}
    print(json.dumps(issue), file=sys.stderr, flush=True)
    return issue


def record_exception(error, description):
    """Keep the original exception authoritative, including when diagnostics cannot be saved."""
    try:
        emit("exception", stage=description["stage"],
             findings=[{"category": "exception", "severity": "error", "code": description["code"], "path": "$"}],
             exception={**description, "traceback": "".join(
                 traceback.format_exception(type(error), error, error.__traceback__))[-32768:].replace(str(Path.home()), "~")})
    except Exception as logging_error:
        return _failure(logging_error)
    return None


def findings(value):
    result = []
    seen = set()
    remaining = 12000

    def add(category, code, path, severity="warning"):
        key = (category, str(code), path)
        if key not in seen:
            seen.add(key)
            result.append({"category": category, "code": str(code)[:160], "path": path[:1024], "severity": severity})

    def availability(code, path, inactive):
        if code in CAPABILITY_GAPS:
            add("capability_gap", code, path, "info")
        elif inactive and code in EXPECTED_ABSENCE:
            add("expected_absence", code, path, "info")
        elif code in TRANSIENT or any(word in code for word in ("layout_updating", "assets_pending", "transition_or_zone")):
            add("transient", code, path)
        else:
            add("data_gap", code, path)

    def walk(item, path="$", depth=0, inactive=False):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 16:
            add("diagnostic_limit", "inspection_truncated", path)
            return
        if type(item) is list:
            for index, row in enumerate(item[:512]):
                walk(row, f"{path}[{index}]", depth + 1, inactive)
            if len(item) > 512:
                add("diagnostic_limit", "inspection_rows_truncated", path)
            return
        if type(item) is not dict:
            return
        if item.get("reason") in ("not_loaded_gameplay", "not_active_or_playstate_unknown") or \
                item.get("active_model") is False:
            inactive = True
        scene = item.get("scene")
        if type(scene) is dict and type(scene.get("current_raw")) is int and scene["current_raw"] != 4:
            inactive = True
        if type(item.get("error")) is int and item["error"] > 0:
            add("native_error", "native_error_" + str(item["error"]), path + ".error", "error")
        elif type(item.get("error")) is dict and item["error"]:
            add("exception", item["error"].get("code", "unknown_error"), path + ".error", "error")
        for key in ("errors", "cleanup_errors"):
            for index, error in enumerate(item.get(key, []) if type(item.get(key)) is list else []):
                if type(error) is dict:
                    add("cleanup_error", error.get("code", "cleanup_unconfirmed"), f"{path}.{key}[{index}]", "error")
        for key in ("agent_unload", "session_detach"):
            if item.get(key) == "unconfirmed":
                add("cleanup_error", key + "_unconfirmed", path + "." + key, "error")
        if item.get("detached") is False:
            add("cleanup_error", "native_hooks_not_detached", path, "error")
        if "original_process_alive" in item and item["original_process_alive"] is not True:
            add("lifetime_unconfirmed", "original_process_not_confirmed", path + ".original_process_alive", "error")
        if item.get("lease_outcome") == "unknown":
            add("action_unknown", "action_outcome_unknown", path + ".lease_outcome", "error")
        if item.get("state") in ("failed", "unknown"):
            add("managed_failure", item.get("reason", item["state"]), path, "error")
        elif item.get("state") in ("invalid", "invalidated") and type(item.get("reason")) is str:
            availability(item["reason"], path + ".reason", inactive)
        elif item.get("state") == "rejected" and type(item.get("reason")) is str:
            code = item["reason"]
            if code in TRANSIENT:
                add("transient", code, path + ".reason")
            else:
                add("safety_refusal", code, path + ".reason", "info")
        if item.get("passed") is False:
            add("verification_failure", "verification_failed", path, "error")
        if item.get("readable") is False and type(item.get("reason")) is str:
            availability(item["reason"], path + ".reason", inactive)
        if item.get("readable") is True:
            for key in ("entity_id", "card_id", "card_type_raw", "zone_position", "current_cost_value"):
                if key in item and item[key] is None:
                    add("data_gap", key + "_unavailable", path + "." + key)
            if item.get("card_type_raw") == 4 and item.get("stats_definition_consistent") is True:
                for key in ("attack_tag", "health_tag"):
                    if key in item and item[key] is None:
                        add("data_gap", key + "_unavailable", path + "." + key)
        for key in ("damage_tag", "predamage_tag", "armor_tag"):
            if key in item and item[key] is None:
                add("raw_tag_absent", key + "_absent_semantics_unverified", path + "." + key, "info")
        if item.get("truncated") is True:
            add("incomplete", "data_truncated", path + ".truncated")
        for key in ("complete_within_hand_zone", "complete_within_play_zone", "stats_definition_consistent"):
            if item.get(key) is False:
                add("incomplete", key, path + "." + key)
        if type(item.get("unknown")) is list:
            for reason in item["unknown"]:
                if type(reason) is str:
                    availability(reason, path + ".unknown", inactive)
        for key, child in item.items():
            if key not in ("unknown", "sources", "files") and type(child) in (dict, list):
                walk(child, path + "." + str(key), depth + 1, inactive)

    walk(value)
    return result


def record_result(path, value):
    """Called after the original private artifact is saved; never rewrite or normalize it."""
    if type(value) is not dict or "attempt" in path.name or ".intent." in path.name or \
            path.name in ("sources.json", "repair-report.json"):
        return None
    issues = findings(value)
    if not issues:
        return None
    target = value.get("target")
    epoch = value.get("expected_epoch") or value.get("epoch")
    context = {**CONTEXT.get()}
    if target is not None:
        context["target"] = target
    if epoch is not None:
        context["expected_epoch"] = epoch
    token = CONTEXT.set(context)
    try:
        evidence = {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "snapshot_is_historical_not_action_permission": True}
        return emit("probe_result", findings=issues, evidence=evidence)
    except Exception as error:
        issue = _failure(error)
        raise ProbeError(issue["code"], "Original result was saved, but its diagnostic journal failed; stop before further input.") from error
    finally:
        CONTEXT.reset(token)


def record_report(value):
    """Cover bounded legacy probes that return a report instead of a private result path."""
    try:
        issues = findings(value)
        if issues:
            emit("probe_report", findings=issues, evidence={
                "scope": "bounded_legacy_probe_report", "target": value.get("target"),
                "status": value.get("status"), "cleanup": value.get("cleanup"),
                "observations_are_historical": True})
    except Exception as error:
        return _failure(error)
    return None


def summarize(*, run_id=None, game_id=None):
    groups = {}
    paths = sorted(LOCAL.glob("*/*.json"))
    for path in paths:
        _private_directory(LOCAL)
        _private_directory(path.parent)
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077 or info.st_size > MAX_RECORD_BYTES:
            raise ProbeError("error_log_privacy", "Diagnostic files must be owned private bounded regular files.")
        record = json.loads(path.read_text())
        context = record.get("context", {})
        if (run_id is not None and context.get("run_id") != run_id) or \
                (game_id is not None and context.get("game_id") != game_id):
            continue
        for finding in record.get("findings", []):
            key = (finding["category"], finding["code"])
            group = groups.setdefault(key, {**{k: finding[k] for k in ("category", "code", "severity")},
                "count": 0, "evidence": [], "repair_review_required": finding["category"] not in ("expected_absence", "safety_refusal")})
            group["count"] += 1
            if len(group["evidence"]) < 8:
                group["evidence"].append({"event": str(path.relative_to(LOCAL)), "source": record.get("evidence"),
                                         "field": finding["path"]})
    return {"schema": 1, "run_id": run_id, "game_id": game_id, "groups": list(groups.values()),
            "automatic_code_repair_performed": False, "client_operated": False,
            "expected_absence_is_not_a_probe_failure": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("report",))
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(summarize(run_id=args.run_id), indent=2))
        return 0
    except Exception as error:
        print(json.dumps({"status": "blocked", "code": "error_log_report_failed", "message": str(error)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
