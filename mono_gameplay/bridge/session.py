"""Scoped BridgeRuntime + ActionLeaseStore session manager for OwnedHostProcess."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .action_leases import DEFAULT_CONTROL_DB, DEFAULT_LEASE_ARTIFACTS, ActionLeaseStore
from .builder import MANIFEST_PATH, build_all, verify_manifest
from .runtime import BridgeRuntime, OwnedHostProcess


def ensure_verified_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.is_file():
        return build_all()
    return verify_manifest()


@contextmanager
def bridge_scope(
    host: OwnedHostProcess,
    *,
    manifest: dict[str, Any] | None = None,
    control_db: Path = DEFAULT_CONTROL_DB,
    artifacts_dir: Path = DEFAULT_LEASE_ARTIFACTS,
) -> Iterator[tuple[BridgeRuntime, ActionLeaseStore]]:
    assert host.target is not None
    rt = BridgeRuntime(host.target, owner_nonce=host.nonce, manifest=manifest or ensure_verified_manifest())
    leases = ActionLeaseStore(control_db, artifacts_dir=artifacts_dir)
    try:
        yield rt, leases
    finally:
        rt.close()
