"""Export private v2 match journals into versioned model-training episodes."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import subprocess
import tempfile
from typing import Any, Iterable

from . import decision_protocol_v1 as p, decision_protocol_v2 as wire, private_store
from .policies import random as random_policy


ROOT = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = "hearthstone-training-episode-v1"
OUTCOME_REWARD = {"win": 1.0, "loss": -1.0, "draw": 0.0}
ASSISTANCE_VALUES = ("none", "manual", "unknown")


class TrainingDatasetError(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TrainingDatasetError(message)


def _owned_file(path: Path) -> Path:
    path = path.absolute()
    _require(path.exists() and not path.is_symlink(), f"Required private artifact is missing or is a link: {path}")
    info = path.lstat()
    _require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid(),
             f"Training sources must be owned regular files: {path}")
    return path


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with _owned_file(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_file(path: Path) -> dict[str, Any]:
    value = private_store.read(_owned_file(path))
    _require(type(value) is dict, f"Expected JSON object: {path}")
    return value


def _json(raw: str | bytes) -> dict[str, Any]:
    value = json.loads(raw)
    _require(type(value) is dict, "Journal row must contain a JSON object.")
    return value


def _db(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(f"file:{_owned_file(path)}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    return db


def _git_identity() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout)
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _write_gzip(path: Path, rows: Iterable[dict[str, Any]]) -> tuple[int, str]:
    count = 0
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            for row in rows:
                zipped.write(p.canonical(row) + b"\n")
                count += 1
        raw.flush()
        os.fsync(raw.fileno())
    return count, _sha(path)


def _events(controller_db: Path) -> list[dict[str, Any]]:
    with _db(controller_db) as db:
        rows = db.execute("SELECT sequence,event_json FROM game_adapter_events ORDER BY sequence").fetchall()
    events = [_json(row["event_json"]) for row in rows]
    _require(bool(events), "Controller journal has no v2 adapter events.")
    _require(all(event.get("sequence") == row["sequence"] for event, row in zip(events, rows)),
             "Adapter event sequence changed inside its journal.")
    return events


def _match_id(events: list[dict[str, Any]]) -> str:
    found = {
        payload["snapshot"]["context"]["match_id"]
        for event in events
        for payload in (event.get("payload"),)
        if type(payload) is dict
        and type(payload.get("snapshot")) is dict
        and type(payload["snapshot"].get("context")) is dict
        and payload["snapshot"]["context"].get("match_id")
    }
    _require(len(found) == 1, f"Expected one logical match in controller events, found {len(found)}.")
    return next(iter(found))


def _service_rows(policy_db: Path, match_id: str):
    with _db(policy_db) as db:
        exchanges = db.execute(
            "SELECT body,response_json FROM v2_exchanges WHERE route='/v2/decide'"
        ).fetchall()
        receipt_rows = db.execute("SELECT execution_id,record_json FROM v2_service_receipts").fetchall()
        end = db.execute("SELECT body FROM v2_service_ends WHERE match_id=?", (match_id,)).fetchone()
    decisions = []
    for row in exchanges:
        request, response = _json(row["body"]), _json(row["response_json"])
        context = ((request.get("payload") or {}).get("snapshot") or {}).get("context") or {}
        if context.get("match_id") == match_id:
            decisions.append((request, response))
    decisions.sort(key=lambda pair: pair[0]["decision_seq"])
    _require([r["decision_seq"] for r, _ in decisions] == list(range(1, len(decisions) + 1)),
             "Decision sequence is not contiguous from 1.")
    receipts = {}
    for row in receipt_rows:
        record = _json(row["record_json"])
        if (record.get("receipt") or {}).get("match_id") == match_id:
            receipts[row["execution_id"]] = record
    return decisions, receipts, _json(end["body"]) if end is not None else None


def _slot(snapshot: dict[str, Any], chosen: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        encoded = random_policy.encode_snapshot(snapshot)
    except p.DecisionError as error:
        return {
            "status": "unavailable",
            "encoder": random_policy.VERSION,
            "action_space_size": random_policy.ACTION_SPACE_SIZE,
            "code": error.code,
            "reason": str(error),
        }
    mapping = {row["candidate_id"]: idx for idx, row in encoded.slot_to_candidate.items()}
    return {
        "status": "available",
        "encoder": random_policy.VERSION,
        "action_space_size": random_policy.ACTION_SPACE_SIZE,
        "global_features": list(encoded.global_features),
        "entity_features": [list(row) for row in encoded.entity_features],
        "entity_mask": list(encoded.entity_mask),
        "entity_meta": list(encoded.entity_meta),
        "action_mask": list(encoded.action_mask),
        "candidate_slots": mapping,
        "selected_slots": [mapping[row["candidate_id"]] for row in chosen if row.get("candidate_id") in mapping],
    }


def _decision_rows(episode_id, pairs, receipts, events, outcome):
    snapshot_sequences = {}
    plan_executions = {}
    terminal_sequence = None
    for event in events:
        payload = event["payload"]
        if type(payload) is dict and type(payload.get("snapshot")) is dict:
            snapshot_sequences[payload["snapshot"]["context"]["snapshot_id"]] = event["sequence"]
        if type(payload) is dict and "steps" in payload:
            plan_executions[payload["decision_id"]] = {
                step["step_id"]: step["execution_id"] for step in payload["steps"] if step["execution_id"] is not None
            }
        if type(payload) is dict and payload.get("outcome") in OUTCOME_REWARD:
            terminal_sequence = event["sequence"]
    by_decision: dict[str, list[dict[str, Any]]] = {}
    for record in receipts.values():
        by_decision.setdefault(record["receipt"]["decision_id"], []).append(record)
    episode_return = OUTCOME_REWARD.get(outcome)
    rows = []
    for index, (request, response) in enumerate(pairs):
        snapshot = request["payload"]["snapshot"]
        try:
            wire.validate_response(response, request)
        except p.DecisionError as error:
            raise TrainingDatasetError(f"Invalid policy response {response['decision_id']}: {error}") from error
        chosen = response["actions"]
        selected_ids = [row["candidate_id"] for row in chosen if row["candidate_id"] is not None]
        execution_by_step = {
            record["receipt"]["step_id"]: record
            for record in by_decision.get(response["decision_id"], [])
        }
        # A rebound attempt has its own receipt step ID; the plan records its original step.
        for step_id, execution_id in plan_executions.get(response["decision_id"], {}).items():
            record = receipts.get(execution_id)
            _require(record is not None and record["receipt"]["decision_id"] == response["decision_id"],
                     "Plan report execution does not belong to its decision.")
            execution_by_step[step_id] = record
        execution_records = [execution_by_step.get(step["step_id"]) for step in chosen]
        offline_rl_eligible = response["status"] == "act" and bool(chosen) and len(selected_ids) == len(chosen) and all(
            record is not None
            and record["view"]["facts"]["dispatch"] == "dispatched"
            and record["view"]["facts"]["submission"] == "confirmed"
            for record in execution_records
        )
        next_request = pairs[index + 1][0] if index + 1 < len(pairs) else None
        next_snapshot = next_request["payload"]["snapshot"] if next_request else None
        rows.append({
            "schema_version": "hearthstone-training-decision-v1",
            "episode_id": episode_id,
            "decision_seq": request["decision_seq"],
            "request": {key: request[key] for key in (
                "request_id", "contract_id", "decision_budget_ms", "plan_budget_ms", "max_actions"
            )},
            "snapshot": snapshot,
            "policy_decision": {
                "decision_id": response["decision_id"],
                "status": response["status"],
                "reason": response["reason"],
                "wait_ms": response["wait_ms"],
                "actions": chosen,
            },
            "execution_records": execution_records,
            "labels": {
                "behavior_cloning_eligible": response["status"] == "act" and bool(chosen),
                "offline_rl_eligible": offline_rl_eligible,
                "selected_candidate_ids": selected_ids,
                "episode_outcome": outcome,
                "undiscounted_episode_return": episode_return,
            },
            "slot_encoding": _slot(snapshot, chosen),
            "next": {
                "decision_seq": next_request["decision_seq"] if next_request else None,
                "snapshot_id": next_snapshot["context"]["snapshot_id"] if next_snapshot else None,
                "terminal": next_request is None and outcome is not None,
            },
            "event_span": {
                "start_sequence": snapshot_sequences.get(snapshot["context"]["snapshot_id"]),
                "end_sequence_exclusive": (
                    snapshot_sequences.get(next_snapshot["context"]["snapshot_id"])
                    if next_snapshot else terminal_sequence
                ),
            },
        })
    return rows


def _transitions(decisions):
    rows = []
    for index, row in enumerate(decisions):
        nxt = decisions[index + 1] if index + 1 < len(decisions) else None
        terminal = nxt is None and row["labels"]["episode_outcome"] is not None
        rows.append({
            "schema_version": "hearthstone-training-transition-v1",
            "episode_id": row["episode_id"],
            "decision_seq": row["decision_seq"],
            "transition_type": "decision_to_next_decision_or_terminal",
            "state_snapshot_id": row["snapshot"]["context"]["snapshot_id"],
            "selected_candidate_ids": row["labels"]["selected_candidate_ids"],
            "execution_ids": [
                record["receipt"]["execution_id"] for record in row["execution_records"] if record is not None
            ],
            "next_state_snapshot_id": nxt["snapshot"]["context"]["snapshot_id"] if nxt else None,
            "terminal": terminal,
            "eligible": row["labels"]["offline_rl_eligible"],
            "reward": row["labels"]["undiscounted_episode_return"] if terminal else 0.0,
            "undiscounted_episode_return": row["labels"]["undiscounted_episode_return"],
            "event_span": row["event_span"],
        })
    return rows


def export_episode(
    controller_dir: Path,
    policy_records: Path,
    output_dir: Path,
    *,
    assistance: str = "unknown",
    source_commit: str | None = None,
) -> dict[str, Any]:
    controller_dir, policy_records, output_dir = map(
        lambda value: Path(value).absolute(), (controller_dir, policy_records, output_dir)
    )
    _require(assistance in ASSISTANCE_VALUES, f"assistance must be one of {ASSISTANCE_VALUES}.")
    for label, path in (("controller_dir", controller_dir), ("policy_records", policy_records), ("output_dir", output_dir)):
        _require(path.resolve().is_relative_to((ROOT / "local").resolve()), f"{label} must stay inside private local/.")

    controller_db, policy_db = controller_dir / "strategy.sqlite", policy_records / "strategy.sqlite"
    policy_path = policy_records / "v2-policy.json"
    policy = _json_file(policy_path)
    owner = _json_file(controller_dir / "owned-match.json")
    summary_path = controller_dir.parent / "slot-summary.json"
    summary = _json_file(summary_path) if summary_path.exists() else None
    summary_provenance = dict(summary) if summary is not None else None
    if summary_provenance is not None:
        summary_provenance.pop("training_dataset", None)
    events = _events(controller_db)
    match_id = _match_id(events)
    pairs, receipts, terminal = _service_rows(policy_db, match_id)
    _require(bool(pairs), f"Service journal contains no decisions for {match_id}.")
    source = {
        "controller_database_sha256": _sha(controller_db),
        "service_match_records_sha256": hashlib.sha256(p.canonical({
            "decisions": [{"request": request, "response": response} for request, response in pairs],
            "receipts": [receipts[key] for key in sorted(receipts)],
            "terminal": terminal,
        })).hexdigest(),
        "policy_marker_sha256": _sha(policy_path),
    }
    outcomes = {
        value for value in (
            terminal.get("outcome") if terminal else None,
            summary.get("outcome") if summary else None,
            *(event["payload"].get("outcome") for event in events if type(event.get("payload")) is dict),
        ) if value in OUTCOME_REWARD
    }
    _require(len(outcomes) <= 1, f"Terminal outcome records disagree: {sorted(outcomes)}")
    outcome = next(iter(outcomes)) if outcomes else None
    episode_id = "episode-" + hashlib.sha256(p.canonical({
        "schema_version": SCHEMA_VERSION,
        "match_id": match_id,
        "epoch": owner.get("epoch"),
        "policy": policy,
        "source": source,
    })).hexdigest()
    decisions = _decision_rows(episode_id, pairs, receipts, events, outcome)
    transitions = _transitions(decisions)
    fingerprints = {**source, "episode_id": episode_id}

    git = _git_identity()
    if source_commit is not None:
        _require(len(source_commit) == 40 and all(c in "0123456789abcdef" for c in source_commit.lower()),
                 "source_commit must be a full 40-character hexadecimal commit.")
        git = {"commit": source_commit.lower(), "dirty": None}
    if output_dir.exists():
        manifest = _json_file(output_dir / "manifest.json")
        _require(manifest.get("fingerprints") == fingerprints,
                 "Training output already exists for different source journals.")
        return manifest

    parent = private_store.private_directory(output_dir.parent)
    temp = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=parent))
    os.chmod(temp, 0o700)
    try:
        d_count, d_sha = _write_gzip(temp / "decisions.jsonl.gz", decisions)
        t_count, t_sha = _write_gzip(temp / "transitions.jsonl.gz", transitions)
        e_count, e_sha = _write_gzip(temp / "events.jsonl.gz", (
            {
                "schema_version": "hearthstone-training-event-v1",
                "episode_id": episode_id,
                "sequence": event["sequence"],
                "event": event,
            } for event in events
        ))
        offline_rl_count = sum(row["labels"]["offline_rl_eligible"] for row in decisions)
        offline_rl_complete = outcome is not None and offline_rl_count == len(decisions)
        first = decisions[0]["snapshot"]
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "episode_id": episode_id,
            "fingerprints": fingerprints,
            "match": {
                "match_id": match_id,
                "epoch": owner.get("epoch"),
                "mode": owner.get("mode") or first["context"].get("mode"),
                "queue": owner.get("queue"),
                "format": owner.get("format"),
                "deck_id": owner.get("deck_id"),
                "rank_before": owner.get("rank_before"),
                "mission_id": owner.get("mission_id"),
                "client_build": first["context"].get("client_build"),
                "outcome": outcome,
                "terminal_reward": OUTCOME_REWARD.get(outcome),
            },
            "policy": policy,
            "provenance": {
                "player_view_only": True,
                "assistance": assistance,
                "source_commit": git["commit"],
                "source_worktree_dirty": git["dirty"],
                "slot_summary": summary_provenance,
            },
            "model_views": {
                "semantic_candidate_ranking": {"status": "available", "record_file": "decisions.jsonl.gz"},
                "fixed_slot_policy": {
                    "status": "available" if all(row["slot_encoding"]["status"] == "available" for row in decisions) else "partial",
                    "encoder": random_policy.VERSION,
                    "action_space_size": random_policy.ACTION_SPACE_SIZE,
                    "global_feature_names": list(random_policy.GLOBAL_FEATURE_NAMES),
                    "entity_feature_names": list(random_policy.ENTITY_FEATURE_NAMES),
                    "record_file": "decisions.jsonl.gz",
                },
                "state_value": {
                    "status": "available" if outcome is not None else "incomplete",
                    "target": "undiscounted_episode_return",
                    "record_file": "decisions.jsonl.gz",
                },
                "offline_rl": {
                    "status": (
                        "available" if offline_rl_complete else
                        "partial" if outcome is not None and offline_rl_count else
                        "incomplete"
                    ),
                    "transition_type": "decision_to_next_decision_or_terminal",
                    "record_file": "transitions.jsonl.gz",
                    "intermediate_events": "events.jsonl.gz",
                },
            },
            "counts": {
                "decisions": d_count, "transitions": t_count, "events": e_count,
                "executions": len(receipts), "offline_rl_transitions": offline_rl_count,
            },
            "eligibility": {
                "behavior_cloning": all(row["labels"]["behavior_cloning_eligible"] for row in decisions),
                "value_training": outcome is not None,
                "offline_rl": offline_rl_complete,
            },
            "artifacts": {
                "decisions.jsonl.gz": {"sha256": d_sha, "records": d_count},
                "transitions.jsonl.gz": {"sha256": t_sha, "records": t_count},
                "events.jsonl.gz": {"sha256": e_sha, "records": e_count},
            },
        }
        private_store.write(temp / "manifest.json", manifest)
        os.replace(temp, output_dir)
        return manifest
    except BaseException:
        if temp.exists():
            shutil.rmtree(temp)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--service", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assistance", choices=ASSISTANCE_VALUES, default="unknown")
    parser.add_argument("--source-commit")
    args = parser.parse_args(argv)
    print(json.dumps(export_episode(
        args.controller, args.service, args.output,
        assistance=args.assistance, source_commit=args.source_commit,
    ), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
