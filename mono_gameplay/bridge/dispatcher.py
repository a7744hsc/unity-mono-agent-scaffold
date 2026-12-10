"""High-level V3 leased action execution engine over BridgeRuntime + ActionLeaseStore."""

from __future__ import annotations

import time
from typing import Any

from .. import job_control
from .action_leases import ActionLeaseStore
from .runtime import BridgeRuntime, CommandSpec, OwnedHostProcess, op_quiescent


def execute_leased_action(
    rt: BridgeRuntime,
    lease_store: ActionLeaseStore,
    *,
    channel: str,
    args: dict[str, Any] | None = None,
    execution_id: str | None = None,
    match_epoch: str | None = None,
    admission_context: dict[str, Any] | None = None,
    ttl_ms: int = 1500,
    dispatch_deadline: float | None = None,
    poll_timeout_s: float = 4.0,
    required_roots: tuple[str, ...] = ("SceneMgr",),
    optional_roots: tuple[str, ...] = (),
    host: OwnedHostProcess | None = None,
) -> dict[str, Any]:
    """Execute one guarded mutating action end-to-end with WAL lease durability (op=0 -> op=1 -> op=2 -> op=3)."""
    job_control.check_stop()
    claim = lease_store.claim(
        rt.target,
        channel,
        execution_id=execution_id,
        match_epoch=match_epoch,
        admission_context=admission_context,
    )
    req_id = claim["request_id"]
    action_args = dict(args or {})
    if dispatch_deadline is not None:
        action_args["dispatch_deadline_unix_ms"] = (
            (time.time_ns() // 1_000_000) + int((dispatch_deadline - time.monotonic()) * 1000)
        )

    insp_res: dict[str, Any] | None = None
    queue_res: dict[str, Any] | None = None
    last_poll: dict[str, Any] | None = None
    close_res: dict[str, Any] | None = None
    dispatch_attempts = 0
    outcome_state = "no_effect"
    final_status = "aborted_before_queue"
    final_reason = "aborted_before_queue"

    try:
        insp_res = rt.execute_command(
            CommandSpec(
                channel=channel,
                operation=0,
                request_id=req_id,
                args=action_args,
                required_roots=required_roots,
                optional_roots=optional_roots,
            ),
            host=host,
        )
        if not op_quiescent(insp_res):
            outcome_state = "no_effect" if (insp_res.get("bridge") is None and insp_res.get("error_code") == 13) else "unknown"
            final_status = "inspect_unconfirmed"
            final_reason = f"native_error_{insp_res.get('error_code')}"
        elif insp_res["bridge"].get("state") != "ready":
            outcome_state = "no_effect"
            final_status = "rejected_at_inspect"
            final_reason = str(insp_res["bridge"].get("reason") or "inspect_rejected")
        else:
            snap_ver = int(insp_res["bridge"]["snapshot_version"])
            job_control.check_stop()
            if dispatch_deadline is not None:
                ttl_ms = min(ttl_ms, int((dispatch_deadline - time.monotonic()) * 1000))
            if ttl_ms <= 0:
                outcome_state = "no_effect"
                final_status = "expired_before_queue"
                final_reason = "dispatch_deadline_expired"
            else:
                outcome_state = final_status = final_reason = "unknown"
                queue_res = rt.execute_command(
                    CommandSpec(
                        channel=channel,
                        operation=1,
                        request_id=req_id,
                        ttl_ms=ttl_ms,
                        expected_version=snap_ver,
                        required_roots=required_roots,
                        optional_roots=optional_roots,
                    ),
                    host=host,
                )
                if not op_quiescent(queue_res):
                    outcome_state = "unknown"
                    final_status = "queue_unconfirmed"
                    final_reason = f"native_error_{queue_res.get('error_code')}"
                elif queue_res["bridge"].get("state") != "queued":
                    outcome_state = "no_effect"
                    final_status = "rejected_at_queue"
                    final_reason = str(queue_res["bridge"].get("reason") or "queue_rejected")
                else:
                    deadline = time.monotonic() + poll_timeout_s
                    while time.monotonic() < deadline:
                        last_poll = rt.execute_command(
                            CommandSpec(
                                channel=channel,
                                operation=2,
                                request_id=req_id,
                                required_roots=required_roots,
                                optional_roots=optional_roots,
                            ),
                            host=host,
                        )
                        if not op_quiescent(last_poll):
                            outcome_state = "unknown"
                            final_status = "poll_unconfirmed"
                            final_reason = f"native_error_{last_poll.get('error_code')}"
                            break
                        b = last_poll["bridge"]
                        dispatch_attempts = int(b.get("dispatch_attempts") or 0)
                        st = b.get("state")
                        if st == "completed":
                            outcome_state = "completed"
                            final_status = "completed"
                            final_reason = str(b.get("reason") or "none")
                            break
                        if st in ("rejected", "expired") and dispatch_attempts == 0:
                            outcome_state = "no_effect"
                            final_status = st
                            final_reason = str(b.get("reason") or st)
                            break
                        if st in ("failed", "unknown"):
                            outcome_state = "unknown" if dispatch_attempts > 0 else "no_effect"
                            final_status = st
                            final_reason = str(b.get("reason") or st)
                            break
                        time.sleep(0.005)
                    else:
                        outcome_state = "unknown" if dispatch_attempts > 0 else "no_effect"
                        final_status = "poll_timeout"
                        final_reason = "poll_deadline_expired"
    finally:
        try:
            close_res = rt.execute_command(
                CommandSpec(channel=channel, operation=3, request_id=req_id),
                host=host,
            )
            if close_res and close_res.get("bridge"):
                cb = close_res["bridge"]
                dispatch_attempts = max(dispatch_attempts, int(cb.get("dispatch_attempts") or 0))
                if outcome_state == "no_effect" and dispatch_attempts > 0 and cb.get("state") != "completed":
                    outcome_state = "unknown"
                if not op_quiescent(close_res) and dispatch_attempts > 0:
                    outcome_state = "unknown"
        except Exception:
            if dispatch_attempts > 0:
                outcome_state = "unknown"

        artifact_doc = {
            "schema": "v3_leased_action_result",
            "request_id": req_id,
            "channel": channel,
            "target": rt.target.export(),
            "status": final_status,
            "reason": final_reason,
            "lease_outcome": outcome_state,
            "dispatch_attempt_count": dispatch_attempts,
            "inspect": insp_res,
            "queue": queue_res,
            "last_poll": last_poll,
            "close": close_res,
        }
        finalized = lease_store.finalize(
            req_id,
            outcome_state=outcome_state,
            dispatch_attempts=dispatch_attempts,
            result_payload=artifact_doc,
        )

    return {
        **artifact_doc,
        "result_relpath": finalized["result_relpath"],
        "result_sha256": finalized["result_sha256"],
    }
