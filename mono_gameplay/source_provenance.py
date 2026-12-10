"""Capture the Git commit and runtime source identities for experiment provenance."""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
from typing import Any

from . import decision_protocol_v1 as p, decision_protocol_v2 as wire

ROOT = p.ROOT

TRACKED_MODULES = (
    "mono_gameplay/lab_logging.py",
    "mono_gameplay/policy_api.py",
    "mono_gameplay/policies/random.py",
    "mono_gameplay/policies/cannon_warrior/rules.py",
    "mono_gameplay/policies/cannon_warrior/beam.py",
    "mono_gameplay/policies/cannon_warrior/beam_llm.py",
    "mono_gameplay/decision_protocol_v2.py",
    "mono_gameplay/policy_service.py",
    "mono_gameplay/decision_store.py",
    "mono_gameplay/game_adapter.py",
    "mono_gameplay/policy_client.py",
    "mono_gameplay/decision_loop.py",
    "mono_gameplay/gameplay_driver.py",
    "mono_gameplay/execution_recovery.py",
    "mono_gameplay/match_reconciliation.py",
    "mono_gameplay/match_audit.py",
    "mono_gameplay/match_ownership.py",
    "mono_gameplay/match_lifecycle.py",
    "mono_gameplay/source_provenance.py",
    "mono_gameplay/game_service.py",
    "mono_gameplay/service_stack.py",
    "mono_gameplay/job_match_scheduler.py",
    "mono_gameplay/job_control.py",
    "mono_gameplay/loopback_http_client.py",
    "mono_gameplay/bridge/builder.py",
    "mono_gameplay/bridge/runtime.py",
    "mono_gameplay/bridge/readers.py",
    "mono_gameplay/bridge/action_leases.py",
    "mono_gameplay/bridge/dispatcher.py",
    "mono_gameplay/bridge/session.py",
    "mono_gameplay/bridge/probe.py",
)



def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(*, require_clean: bool = True) -> dict[str, Any]:
    head = subprocess.run(
        ["git", "--no-pager", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "--no-pager", "status", "--porcelain", "--untracked-files=no"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if require_clean:
        p.require(not dirty, "expert_decision_dirty_worktree", f"Tracked repository files have uncommitted edits:\n{dirty}")
    files = {rel: file_sha256(ROOT / rel) for rel in TRACKED_MODULES}
    bundle_sha256 = hashlib.sha256(p.canonical(files)).hexdigest()
    return {
        "git_commit": head,
        "tracked_worktree_clean": not bool(dirty),
        "module_sha256": files,
        "bundle_sha256": bundle_sha256,
        "v2_schema_sha256": wire.fingerprint(),
    }
