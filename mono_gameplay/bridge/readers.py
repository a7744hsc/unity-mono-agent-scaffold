"""Typed read-channel wrappers over BridgeRuntime."""

from __future__ import annotations

import hashlib
import secrets
from typing import Any

from mono_probe.process import ProbeError
from .runtime import BridgeRuntime, OwnedHostProcess, ReadSpec, op_quiescence_failure


def sanitize_match_uuid(value: Any) -> Any:
    if isinstance(value, list):
        return [sanitize_match_uuid(item) for item in value]
    if not isinstance(value, dict):
        return value
    out: dict[str, Any] = {}
    for k, v in value.items():
        if k == "match_uuid":
            out["match_epoch_sha256"] = hashlib.sha256(v.encode("utf-8")).hexdigest() if isinstance(v, str) else None
        else:
            out[k] = sanitize_match_uuid(v)
    return out


def _run_read(
    rt: BridgeRuntime,
    channel: str,
    *,
    host: OwnedHostProcess | None = None,
    optional_roots: tuple[str, ...] = (),
    timeout_s: float = 4.0,
    args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    res = rt.execute_read(
        ReadSpec(
            channel=channel,
            request_id=secrets.token_hex(16),
            args=args or {},
            required_roots=("SceneMgr",),
            optional_roots=optional_roots,
        ),
        host=host,
        timeout_s=timeout_s,
    )
    failure = op_quiescence_failure(res)
    if failure is not None:
        raise ProbeError("bridge_read_not_quiescent", f"Read {channel} did not complete quiescently: {failure}")
    bridge = res["bridge"]
    if bridge.get("status") != "captured" or bridge.get("snapshot") is None:
        raise ProbeError(
            bridge.get("reason") or "bridge_read_incomplete",
            f"Read {channel} returned status={bridge.get('status')!r} reason={bridge.get('reason')!r}",
        )
    return res


def capture_connection(rt: BridgeRuntime, *, host: OwnedHostProcess | None = None) -> dict[str, Any]:
    res = _run_read(rt, "read.connection", host=host, optional_roots=("GameState",))
    snap = sanitize_match_uuid(res["bridge"]["snapshot"])
    return {
        "status": "connection_fields_captured",
        "target": rt.target.export(),
        "snapshot": snap,
        "receipt": res,
    }


def capture_scaffold_state(rt: BridgeRuntime, *, host: OwnedHostProcess | None = None) -> dict[str, Any]:
    res = _run_read(rt, "read.scaffold_state", host=host, optional_roots=("GameState",))
    return sanitize_match_uuid(res["bridge"]["snapshot"])
