"""Unified SQLite WAL action lease ledger, cross-channel admission matrix, and crash-safe op=4 resolution."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import secrets
import sqlite3
import time
from typing import Any, Iterator

from mono_probe.process import Identity, ProbeError
from mono_probe.target_lock import target_key as compute_target_key
from .runtime import BridgeRuntime, CommandSpec, OwnedHostProcess, op_quiescent


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTROL_DB = ROOT / "local/game-service/control-state.sqlite"
DEFAULT_LEASE_ARTIFACTS = ROOT / "local/game-service/action-leases"

TERMINAL_CLEAN_STATES = frozenset({"completed", "no_effect", "resolved", "superseded"})


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _write_immutable_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = _canonical_bytes(payload) + b"\n"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return hashlib.sha256(data).hexdigest()


class ActionLeaseStore:
    """Single-DB WAL action ledger replacing 12+ scattered per-actor `requests.sqlite` files.

    Never holds a SQLite write transaction open across a Frida/Mono seam wait.
    """

    def __init__(
        self,
        db_path: Path = DEFAULT_CONTROL_DB,
        *,
        artifacts_dir: Path = DEFAULT_LEASE_ARTIFACTS,
    ) -> None:
        self.db_path = db_path.absolute()
        self.artifacts_dir = artifacts_dir.absolute()
        self.db_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS reconciliation_events (
                    revision INTEGER PRIMARY KEY AUTOINCREMENT,
                    target_key TEXT NOT NULL,
                    event_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS control_projections (
                    target_key TEXT PRIMARY KEY,
                    revision INTEGER NOT NULL,
                    projection_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS action_scopes (
                    target_key TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    scope_hex TEXT NOT NULL,
                    last_sequence INTEGER NOT NULL,
                    PRIMARY KEY(target_key, channel)
                );
                CREATE TABLE IF NOT EXISTS action_leases (
                    request_id TEXT PRIMARY KEY,
                    target_key TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    execution_id TEXT,
                    match_epoch TEXT,
                    state TEXT NOT NULL,
                    subphase TEXT,
                    dispatch_attempts INTEGER NOT NULL DEFAULT 0,
                    result_relpath TEXT,
                    result_sha256 TEXT,
                    resolution_revision INTEGER,
                    resolution_reason TEXT,
                    claimed_at_ms INTEGER NOT NULL,
                    updated_at_ms INTEGER NOT NULL,
                    UNIQUE(target_key, channel, sequence)
                );
                CREATE INDEX IF NOT EXISTS idx_action_leases_target_state
                    ON action_leases(target_key, state);
            """)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self.db_path.is_symlink():
            raise ProbeError("action_lease_privacy", "Control SQLite database cannot be a symlink.")
        db = sqlite3.connect(self.db_path, timeout=5.0)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("PRAGMA busy_timeout=5000")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _check_cross_channel_admission(
        channel: str,
        unresolved_rows: list[sqlite3.Row],
        context: dict[str, Any],
    ) -> None:
        if not unresolved_rows:
            return

        # 1. Any in-flight ('claimed') request strictly blocks ALL new action claims across all channels.
        claimed = [r for r in unresolved_rows if r["state"] == "claimed"]
        if claimed:
            first = claimed[0]
            raise ProbeError(
                "action_in_flight",
                f"Cannot claim {channel!r}: request {first['request_id']} on {first['channel']!r} is still claimed.",
            )

        unknowns = [r for r in unresolved_rows if r["state"] == "unknown"]
        if not unknowns:
            return

        summary = ", ".join(f"{r['channel']}:{r['request_id']}" for r in unknowns[:4])
        raise ProbeError(
            "unresolved_action_barrier",
            f"Cannot claim {channel!r} while unknown outcomes remain unresolved: {summary}",
        )

    def claim(
        self,
        target: Identity | dict[str, Any],
        channel: str,
        *,
        execution_id: str | None = None,
        match_epoch: str | None = None,
        admission_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Claim a monotonic 32-hex request_id in a short autocommitted transaction before queueing."""
        if not channel or channel.startswith("read.") or channel == "gameplay.mouse":
            raise ProbeError(
                "invalid_lease_channel",
                f"Channel {channel!r} does not allocate top-level action leases (reads are stateless; mouse is a subphase).",
            )
        t_key = compute_target_key(target)
        now_ms = time.time_ns() // 1_000_000
        ctx = admission_context or {}

        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            unresolved = db.execute(
                "SELECT * FROM action_leases WHERE target_key=? AND state IN ('claimed','unknown') ORDER BY claimed_at_ms ASC",
                (t_key,),
            ).fetchall()
            self._check_cross_channel_admission(channel, unresolved, ctx)

            scope_row = db.execute(
                "SELECT scope_hex, last_sequence FROM action_scopes WHERE target_key=? AND channel=?",
                (t_key, channel),
            ).fetchone()
            if scope_row is None:
                scope_hex = secrets.token_hex(8)
                sequence = 1
                db.execute(
                    "INSERT INTO action_scopes(target_key, channel, scope_hex, last_sequence) VALUES(?,?,?,?)",
                    (t_key, channel, scope_hex, sequence),
                )
            else:
                scope_hex = str(scope_row["scope_hex"])
                sequence = int(scope_row["last_sequence"]) + 1
                if sequence > 2_147_483_647:
                    raise ProbeError("action_sequence_exhausted", f"Sequence exhausted for channel {channel!r}.")
                db.execute(
                    "UPDATE action_scopes SET last_sequence=? WHERE target_key=? AND channel=?",
                    (sequence, t_key, channel),
                )

            request_id = f"{scope_hex}{sequence:016x}"
            db.execute(
                """
                INSERT INTO action_leases(
                    request_id, target_key, channel, sequence, execution_id, match_epoch,
                    state, subphase, dispatch_attempts, claimed_at_ms, updated_at_ms
                ) VALUES(?,?,?,?,?,?,'claimed',NULL,0,?,?)
                """,
                (request_id, t_key, channel, sequence, execution_id, match_epoch, now_ms, now_ms),
            )

        return {
            "request_id": request_id,
            "target_key": t_key,
            "channel": channel,
            "sequence": sequence,
            "execution_id": execution_id,
            "match_epoch": match_epoch,
        }

    def allocate_subphase_request_id(
        self,
        target: Identity | dict[str, Any],
        channel: str = "gameplay.mouse",
    ) -> str:
        """Allocate a monotonic 32-hex request_id in action_scopes for a folded subphase channel without inserting into action_leases."""
        if channel != "gameplay.mouse":
            raise ProbeError(
                "invalid_subphase_channel",
                f"Channel {channel!r} is not a registered folded subphase channel.",
            )
        t_key = compute_target_key(target)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            scope_row = db.execute(
                "SELECT scope_hex, last_sequence FROM action_scopes WHERE target_key=? AND channel=?",
                (t_key, channel),
            ).fetchone()
            if scope_row is None:
                scope_hex = secrets.token_hex(8)
                sequence = 1
                db.execute(
                    "INSERT INTO action_scopes(target_key, channel, scope_hex, last_sequence) VALUES(?,?,?,?)",
                    (t_key, channel, scope_hex, sequence),
                )
            else:
                scope_hex = str(scope_row["scope_hex"])
                sequence = int(scope_row["last_sequence"]) + 1
                if sequence > 2_147_483_647:
                    raise ProbeError("action_sequence_exhausted", f"Sequence exhausted for subphase channel {channel!r}.")
                db.execute(
                    "UPDATE action_scopes SET last_sequence=? WHERE target_key=? AND channel=?",
                    (sequence, t_key, channel),
                )
        return f"{scope_hex}{sequence:016x}"

    def record_subphase(self, request_id: str, subphase: str | None) -> None:
        """Record subphase progress (such as `mouse_preview` -> `mouse_done`) on an active parent lease."""
        now_ms = time.time_ns() // 1_000_000
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state FROM action_leases WHERE request_id=?", (request_id,)).fetchone()
            if row is None or row["state"] != "claimed":
                raise ProbeError("action_lease_not_claimed", f"Cannot update subphase on non-claimed lease {request_id}.")
            db.execute(
                "UPDATE action_leases SET subphase=?, updated_at_ms=? WHERE request_id=?",
                (subphase, now_ms, request_id),
            )

    def finalize(
        self,
        request_id: str,
        *,
        outcome_state: str,
        dispatch_attempts: int,
        result_payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist immutable native result artifact and transition lease out of `claimed`."""
        if outcome_state not in ("completed", "no_effect", "unknown"):
            raise ProbeError("invalid_lease_outcome", f"Unsupported finalize outcome_state: {outcome_state!r}")
        artifact_path = self.artifacts_dir / f"{request_id}.result.json"
        sha256 = _write_immutable_json(artifact_path, result_payload)
        try:
            relpath = str(artifact_path.relative_to(ROOT))
        except ValueError:
            relpath = str(artifact_path)

        now_ms = time.time_ns() // 1_000_000
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state FROM action_leases WHERE request_id=?", (request_id,)).fetchone()
            if row is None or row["state"] != "claimed":
                raise ProbeError("action_lease_not_claimed", f"Lease {request_id} is not in 'claimed' state.")
            db.execute(
                """
                UPDATE action_leases
                   SET state=?, subphase=NULL, dispatch_attempts=?, result_relpath=?, result_sha256=?, updated_at_ms=?
                 WHERE request_id=?
                """,
                (outcome_state, int(dispatch_attempts), relpath, sha256, now_ms, request_id),
            )
        return {
            "request_id": request_id,
            "state": outcome_state,
            "dispatch_attempts": int(dispatch_attempts),
            "result_relpath": relpath,
            "result_sha256": sha256,
        }

    def get_lease(self, request_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM action_leases WHERE request_id=?", (request_id,)).fetchone()
            return dict(row) if row is not None else None

    def unresolved_leases(self, target: Identity | dict[str, Any]) -> list[dict[str, Any]]:
        t_key = compute_target_key(target)
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM action_leases WHERE target_key=? AND state IN ('claimed','unknown') ORDER BY sequence ASC",
                (t_key,),
            ).fetchall()
            return [dict(r) for r in rows]

    def execution_leases(self, target: Identity, execution_id: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT * FROM action_leases WHERE target_key=? AND execution_id=? AND state!='no_effect'",
                (compute_target_key(target), execution_id),
            )]


    def resolution_event(self, row: dict[str, Any]) -> dict[str, Any] | None:
        with self._connect() as db:
            event = db.execute(
                "SELECT event_json FROM reconciliation_events WHERE target_key=? AND revision=?",
                (row["target_key"], row["resolution_revision"]),
            ).fetchone()
        return json.loads(event["event_json"]) if event else None

    def recover_interrupted_claimed_lease(
        self,
        rt: BridgeRuntime,
        request_id: str,
        *,
        host: OwnedHostProcess | None = None,
    ) -> dict[str, Any]:
        """Recover a stale `claimed` lease after a Python caller crash by closing the C# channel slot (`op=3`)."""
        row = self.get_lease(request_id)
        if row is None:
            raise ProbeError("lease_not_found", f"Lease {request_id} does not exist.")
        if row["state"] != "claimed":
            return row
        live_key = compute_target_key(rt.target)
        if live_key != row["target_key"]:
            raise ProbeError("lease_target_mismatch", "Cannot recover claimed lease across different target processes.")
        mouse_req_id: str | None = None
        mouse_close_res: dict[str, Any] | None = None
        mouse_clean = True
        subphase = row.get("subphase")
        if isinstance(subphase, str) and subphase.startswith("mouse_preview:"):
            mouse_req_id = subphase.split(":", 1)[1].strip() or None
            if mouse_req_id:
                mouse_close_res = rt.execute_command(
                    CommandSpec(channel="gameplay.mouse", operation=3, request_id=mouse_req_id),
                    host=host,
                )
                mb = mouse_close_res.get("bridge") if isinstance(mouse_close_res, dict) else None
                mouse_clean = (
                    isinstance(mouse_close_res, dict)
                    and op_quiescent(mouse_close_res)
                    and isinstance(mb, dict)
                    and mb.get("closed") is True
                    and mb.get("queued_delegate") is False
                )
        close_res = rt.execute_command(
            CommandSpec(channel=row["channel"], operation=3, request_id=request_id),
            host=host,
        )
        attempts = 0
        outcome = "unknown"
        if op_quiescent(close_res) and close_res.get("bridge"):
            cb = close_res["bridge"]
            attempts = int(cb.get("dispatch_attempts") or 0)
            if cb.get("state") == "completed":
                outcome = "completed"
            elif mouse_clean and attempts == 0 and cb.get("state") in ("idle", "closed", "cancelled", "rejected", "expired"):
                outcome = "no_effect"
            else:
                outcome = "unknown"
        payload: dict[str, Any] = {
            "schema": "v3_recovered_claimed_lease",
            "request_id": request_id,
            "channel": row["channel"],
            "close": close_res,
        }
        if mouse_req_id is not None:
            payload["mouse_subphase_request_id"] = mouse_req_id
            payload["mouse_close"] = mouse_close_res
        return self.finalize(
            request_id,
            outcome_state=outcome,
            dispatch_attempts=attempts,
            result_payload=payload,
        )

    def resolve_unknown_via_bridge(
        self,
        rt: BridgeRuntime,
        request_id: str,
        *,
        new_state: str = "resolved",
        reason: str,
        evidence: dict[str, Any],
        host: OwnedHostProcess | None = None,
    ) -> dict[str, Any]:
        """Atomic 3-step crash-safe unknown resolution:
        1. Verify original immutable result artifact hash on disk (never rewritten);
        2. Execute zero-dispatch idempotent `op=4` on `LabBridge` for exact `request_id`;
        3. Append reconciliation event + transition SQLite lease in one WAL transaction.
        """
        if new_state not in ("resolved", "superseded"):
            raise ProbeError("invalid_resolution_state", f"Resolution state must be 'resolved' or 'superseded': {new_state!r}")

        row = self.get_lease(request_id)
        if row is None:
            raise ProbeError("lease_not_found", f"Unknown lease {request_id} does not exist.")
        if row["state"] in ("resolved", "superseded"):
            return row
        if row["state"] != "unknown":
            raise ProbeError("lease_not_unknown", f"Lease {request_id} has state {row['state']!r}, expected 'unknown'.")

        # Step 1: Verify preserved original unknown artifact bytes on disk
        rel = row["result_relpath"]
        art_path = Path(rel) if Path(rel).is_absolute() else (ROOT / rel)
        if not art_path.is_file() or art_path.is_symlink():
            raise ProbeError("lease_artifact_missing", f"Preserved unknown result artifact missing: {rel}")
        actual_sha = hashlib.sha256(art_path.read_bytes()).hexdigest()
        if actual_sha != row["result_sha256"]:
            raise ProbeError("lease_artifact_tampered", f"Preserved unknown result SHA-256 mismatch for {request_id}.")

        live_key = compute_target_key(rt.target)
        if live_key != row["target_key"]:
            raise ProbeError("lease_target_mismatch", "Same-process op=4 resolution requires matching target Identity.")

        # Step 2: Clear (or confirm already-cleared on crash-retry) C# channel latch via op=4
        cmd_res = rt.execute_command(
            CommandSpec(
                channel=row["channel"],
                operation=4,
                request_id=request_id,
            ),
            host=host,
        )
        if not op_quiescent(cmd_res):
            raise ProbeError("lease_resolve_not_quiescent", f"op=4 for {request_id} did not complete quiescently.")
        bridge = cmd_res["bridge"]
        if bridge.get("request_id") != request_id or bridge.get("channel") != row["channel"]:
            raise ProbeError("lease_resolve_ack_mismatch", f"op=4 receipt does not identify {request_id} on {row['channel']!r}.")
        if bridge.get("dispatch_attempts") != 0 or bridge.get("state") != "resolved":
            raise ProbeError(
                bridge.get("reason") or "lease_resolve_refused",
                f"LabBridge op=4 refused resolution for {request_id}: state={bridge.get('state')!r} reason={bridge.get('reason')!r}",
            )

        # Step 3: Commit reconciliation event + lease state transition atomically in SQLite
        now_ms = time.time_ns() // 1_000_000
        event_doc = {
            "kind": "v3_action_lease_resolution",
            "request_id": request_id,
            "channel": row["channel"],
            "new_state": new_state,
            "reason": reason,
            "original_result_sha256": actual_sha,
            "evidence": evidence,
            "resolved_at_ms": now_ms,
        }
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            cur = db.execute(
                "INSERT INTO reconciliation_events(target_key, event_json) VALUES(?,?)",
                (live_key, _canonical_bytes(event_doc).decode("utf-8")),
            )
            rev = int(cur.lastrowid)
            db.execute(
                """
                UPDATE action_leases
                   SET state=?, resolution_revision=?, resolution_reason=?, updated_at_ms=?
                 WHERE request_id=? AND state='unknown'
                """,
                (new_state, rev, reason, now_ms, request_id),
            )
        updated = self.get_lease(request_id)
        assert updated is not None
        return updated
