"""Read-only Game Truth double-read over BridgeRuntime (never blocked by unresolved action leases)."""

from __future__ import annotations

import time
from typing import Any

from .bridge import readers
from .bridge.runtime import BridgeRuntime, OwnedHostProcess


def capture(rt: BridgeRuntime, *, host: OwnedHostProcess | None = None) -> dict[str, Any]:
    """Perform a stability-checked double read of `read.connection` (+ `read.scaffold_state` if active)."""
    first = readers.capture_connection(rt, host=host)["snapshot"]
    second = readers.capture_connection(rt, host=host)["snapshot"]
    stable = (
        first["scene_raw"] == second["scene_raw"]
        and first["scene_loaded"] == second["scene_loaded"]
        and first["transitioning"] == second["transitioning"]
        and first["game_state_present"] == second["game_state_present"]
        and first["match_epoch_sha256"] == second["match_epoch_sha256"]
    )
    match_state = None
    classification = "transitioning"
    if stable and second["scene_loaded"] and not second["transitioning"]:
        if second["scene_raw"] == 3 and not second["game_state_present"]:
            classification = "idle_menu"
        elif second["scene_raw"] == 4 and second["game_state_present"]:
            match_state = readers.capture_scaffold_state(rt, host=host)
            classification = "terminal" if match_state.get("is_complete") else "active_match"
        else:
            classification = "other_scene"

    return {
        "schema_version": "game_truth_v1",
        "observed_at_ms": time.time_ns() // 1_000_000,
        "target": rt.target.export(),
        "stable": stable,
        "classification": classification,
        "connection": second,
        "match": match_state,
    }
