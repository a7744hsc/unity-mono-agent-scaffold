"""Read-only historical checks for scoped decision-contract semantics."""

import argparse
from collections import Counter
import hashlib
import json
import os
import stat

from mono_probe.probe import describe_error
from mono_probe.process import ProbeError
from . import decision_contract_v2 as contract, decision_protocol_v1 as p, private_store as store
from .bridge.runtime import cleanup_confirmed

MAX_EVENT_BYTES = 8 * 1024 * 1024
ROLES = ("recording", "read", "close", "start", "connection", "recovery")


def _timeline_events(directory):
    path = directory / "states.jsonl"
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        p.require(
            stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "INVALID_V2_EVIDENCE",
            "Timeline must be a private owned regular file.",
        )
        while True:
            line = stream.readline(MAX_EVENT_BYTES + 1)
            if not line:
                break
            p.require(len(line) <= MAX_EVENT_BYTES and line.endswith(b"\n"), "INVALID_V2_EVIDENCE", "Timeline event incomplete or oversized.")
            yield store.loads(line, MAX_EVENT_BYTES)


def audit_samples(rows):
    states, decisions = Counter(), Counter()
    samples = legacy = 0
    for row in rows:
        if row["type"] != "sample":
            continue
        samples += 1
        p.require(row["sample_sequence"] == samples, "INVALID_V2_EVIDENCE", "Recorded samples are not contiguous.")
        classification = row["classification"]
        states[classification["state_code"]] += 1
        owner = classification["input_owner"]
        decision = "required" if owner == "self" else "not_required" if owner in ("none", "opponent") else "unknown"
        quality = contract.validate("ObservationQuality", {
            "state": "incomplete" if row["probes"] else "unavailable",
            "legal_actions": "unknown", "adapter": "unknown" if all(
                probe["cleanup_confirmed"] is True and probe["original_process_alive"] is True
                for probe in row["probes"]) and row["probes"] else "blocked",
            "decision": decision, "gaps": []})
        consistency = contract.legacy_consistency("historical-sample-" + str(samples))
        p.require(consistency["status"] == "unknown", "INVALID_V2_EVIDENCE", "Historical coherence was invented.")
        decisions[quality["decision"]] += 1
        legacy += row["atomic_combined_snapshot"] is False
    p.require(samples > 0, "INVALID_V2_EVIDENCE", "Recording contains no samples.")
    return {"samples": samples, "non_atomic_samples": legacy, "consistency_unknown": samples,
            "state_counts": dict(states), "decision_counts": dict(decisions),
            "v2_complete_action_coverage_inferred": False}


def audit_cleanup(read, close, read_sha256):
    p.require(read["status"] == "captured" and read["cleanup_confirmed"] is False and
              close["status"] == "original_visible_helper_closed" and close["original_sha256"] == read_sha256 and
              close["target"] == read["target"] and close["closed"]["bridge"]["closed"] is True and
              cleanup_confirmed(close["cleanup"]) and close["game_input_sent"] is False,
              "INVALID_V2_EVIDENCE", "Expected an exact captured-read / verified-close evidence pair.")
    quality = {"state": "incomplete", "legal_actions": "unknown", "adapter": "blocked",
               "decision": "unknown", "gaps": []}
    contract.validate("ObservationQuality", quality)
    restored = {**quality, "adapter": "unknown"}
    contract.validate("ObservationQuality", restored)
    return {"state_read": True, "adapter_before": quality["adapter"], "adapter_after_close": restored["adapter"],
            "cleanup_blocker_cleared": True, "old_snapshot_reused": False, "fresh_observation_still_required": True}


def audit_start(start, connection):
    bridge = start["last_observed"]["bridge"]
    phase = connection["observed"]["bridge"]["snapshot"]
    p.require(start["status"] == "blocked" and start["stage"] == "start" and
              start["lease_outcome"] == "unknown" and start["dispatch_attempt_count"] == 1 and
              bridge["dispatch_attempts"] == 1 and bridge["guards_passed_at_dispatch"] is True and
              start["error"]["code"] == "command_protocol" and start["error"]["message"] == "Native limits exceeded." and
              connection["status"] == "connection_fields_captured" and
              cleanup_confirmed(connection["cleanup"]) and cleanup_confirmed(start["cleanup"]) and
              connection["target"] == start["target"],
              "INVALID_V2_EVIDENCE", "Expected the original unconfirmed Start and its independent same-client observation.")
    p.require(phase["game_state_present"] is True and phase["match_epoch_sha256"],
              "INVALID_V2_EVIDENCE", "Independent observation has no game identity.")
    facts = contract.validate("ExecutionFacts", {"dispatch": "dispatched", "submission": "unknown",
                                               "effect": "unknown", "progress": "unknown"})
    binding = contract.validate("ControlBinding", {
        "status": "observed", "observed_game_id": "historical-observed-game", "match_id": None,
        "controller_session_id": "historical-audit", "connection_generation": 1,
        "start_execution_id": "historical-start", "unresolved_execution_ids": ["historical-start"],
        "checks": {**dict.fromkeys(contract.BINDING_CHECKS, "unknown"), "connection": "verified"},
        "evidence_refs": ["historical-start-evidence", "historical-connection-evidence"]})
    return {"facts": facts, "control_status": binding["status"], "owned_match_confirmed": False,
            "start_replayed": False}


def audit_recovery(recovery):
    p.require(recovery["status"] == "completed" and recovery["same_match_resumed"] is True and
              recovery["client_rebound"] is True and recovery["start_resent"] is False and
              recovery["original_json_unchanged"] is True and recovery["all_acks"] is True and
              recovery["eligible_comparable"] is False,
              "INVALID_V2_EVIDENCE", "Expected a preserved, independently rebound same-match recovery.")
    return {"logical_matches": 1, "connection_changed": True, "start_replayed": False,
            "original_history_preserved": True, "eligible_comparable": False}


def local_source(name):
    p.require(type(name) is str, "INVALID_V2_EVIDENCE", "Evidence path must be a string.")
    path = (p.ROOT / name).absolute()
    p.require(path.resolve() == path and path.is_relative_to(p.ROOT / "local"),
              "INVALID_V2_EVIDENCE", "Historical evidence stays under the original ignored local directory.")
    return path


def digest(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        p.require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
                  "INVALID_V2_EVIDENCE", "Evidence must be a private owned regular file.")
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(manifest):
    p.require(type(manifest) is dict and set(manifest) == set(ROLES),
              "INVALID_V2_EVIDENCE", "Specify exactly the six historical source roles.")
    paths = {role: local_source(name) for role, name in manifest.items()}
    timeline = local_source(str(paths["recording"] / "states.jsonl"))
    files = {"timeline": timeline,
             "recording_manifest": local_source(str(paths["recording"] / "manifest.json")),
             "recording_result": local_source(str(paths["recording"] / "result.json")),
             **{key: path for key, path in paths.items() if key != "recording"}}
    implementation_paths = [contract.SCHEMA_PATH, p.ROOT / "mono_gameplay/decision_contract_v2.py",
                            p.ROOT / "mono_gameplay/decision_contract_replay.py"]
    implementation = {str(path.relative_to(p.ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in implementation_paths}
    before = {key: digest(path) for key, path in files.items()}
    values = {key: store.read(path) for key, path in files.items() if key != "timeline"}
    p.require(values["recording_result"]["timeline_sha256"] == before["timeline"] and
              values["recording_result"]["all_cleanup_confirmed"] is True,
              "INVALID_V2_EVIDENCE", "Recording no longer matches its preserved result or has unconfirmed cleanup.")
    result = {
        "recording": audit_samples(_timeline_events(paths["recording"])),
        "read_cleanup": audit_cleanup(values["read"], values["close"], before["read"]),
        "unconfirmed_start": audit_start(values["start"], values["connection"]),
        "reconnected_match": audit_recovery(values["recovery"]),
    }
    p.require(before == {key: digest(path) for key, path in files.items()},
              "INVALID_V2_EVIDENCE", "Historical evidence changed during the audit.")
    p.require(implementation == {str(path.relative_to(p.ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in implementation_paths},
              "INVALID_V2_EVIDENCE", "Contract implementation changed during the audit.")
    return {"status": "historical_contract_checks_passed", "scope": "offline_contract_parts_not_live_v2",
            "real_game_input_sent": False, "source_sha256": before, "implementation_sha256": implementation,
            "sources_unchanged": True, "cases": result}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Private JSON mapping the six evidence roles to local paths.")
    parser.add_argument("--output", required=True, help="New private result JSON under local/.")
    args = parser.parse_args(argv)
    try:
        result = run(store.read(local_source(args.manifest)))
        store.write(local_source(args.output), result)
    except (ProbeError, OSError, KeyError, TypeError, ValueError) as error:
        detail = describe_error(error, "decision_contract_replay")
        print(json.dumps({"status": "failed", "error": detail, "real_game_input_sent": False}))
        return 1
    print(json.dumps({"status": result["status"], "samples": result["cases"]["recording"]["samples"],
                      "sources_unchanged": True, "real_game_input_sent": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
