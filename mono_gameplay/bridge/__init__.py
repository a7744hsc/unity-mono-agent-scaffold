"""Generic JIT-safe Mono resident bridge over synthetic OwnedHostProcess."""

from .action_leases import ActionLeaseStore, TERMINAL_CLEAN_STATES
from .builder import MANIFEST_PATH, build_all, build_development_bridge, verify_manifest
from .dispatcher import execute_leased_action
from . import probe, readers, session
from .readers import capture_connection, capture_scaffold_state
from .runtime import BridgeRuntime, CommandSpec, OwnedHostProcess, ReadSpec, cleanup_confirmed, op_quiescent

__all__ = [
    "ActionLeaseStore",
    "BridgeRuntime",
    "CommandSpec",
    "MANIFEST_PATH",
    "OwnedHostProcess",
    "ReadSpec",
    "TERMINAL_CLEAN_STATES",
    "build_all",
    "build_development_bridge",
    "capture_connection",
    "capture_scaffold_state",
    "cleanup_confirmed",
    "execute_leased_action",
    "op_quiescent",
    "probe",
    "readers",
    "session",
    "verify_manifest",
]
