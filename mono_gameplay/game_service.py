"""Loopback Game Service (:8764 control + :18764 /v1/read) bridging OwnedHostProcess and Policy Service."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import secrets
import threading
import time
from typing import Any

from mono_probe.process import ProbeError
from . import (
    action_execution,
    decision_contract_v2 as parts,
    decision_loop as loop,
    decision_protocol_v1 as p,
    decision_protocol_v2 as wire,
    decision_store as stores,
    game_adapter as adapters,
    game_observation as observations,
    game_truth,
    lab_logging,
    policy_client as clients,
    private_store as store,
)
from .bridge.action_leases import ActionLeaseStore
from .bridge.dispatcher import execute_leased_action
from .bridge.readers import capture_scaffold_state
from .bridge.runtime import BridgeRuntime, OwnedHostProcess, ReadSpec, op_quiescent
from .bridge.session import bridge_scope, ensure_verified_manifest

ROOT = p.ROOT
LOCAL = ROOT / "local/game-service"
ACTIVE_FILE = LOCAL / "active.json"
MAX_BODY_BYTES = 256 * 1024


def _project_scaffold_frame(raw_state: dict[str, Any], *, match_id: str, seq: int) -> observations.Frame:
    """Project `read.scaffold_state` from OwnedHostProcess into a v2-compatible `Frame`."""
    is_complete = bool(raw_state.get("is_complete"))
    phase = "terminal" if is_complete else "main_action"
    outcome = raw_state.get("outcome") or None
    if is_complete and outcome not in ("win", "loss", "draw"):
        outcome = "win" if raw_state["opp_hero_hp"] <= 0 else "loss"

    entities: list[dict[str, Any]] = [
        {
            "entity_id": 1, "card_id": "DEMO_HERO_SELF", "card_type": "hero",
            "controller": "self", "visibility": "public", "zone": "hero", "position": None,
            "attributes": {
                "attack": 0, "health": raw_state["self_hero_hp"], "max_health": 30, "armor": 0,
                "cost": None, "cost_currency": None, "durability": None, "attacks_remaining": 0,
                "exhausted": False, "silenced": False, "dormant": False, "charges": None,
            },
            "keywords": [], "effects": [], "counters": {},
        },
        {
            "entity_id": 2, "card_id": "DEMO_HERO_OPP", "card_type": "hero",
            "controller": "opponent", "visibility": "public", "zone": "hero", "position": None,
            "attributes": {
                "attack": 0, "health": max(0, raw_state["opp_hero_hp"]), "max_health": 30, "armor": 0,
                "cost": None, "cost_currency": None, "durability": None, "attacks_remaining": 0,
                "exhausted": False, "silenced": False, "dormant": False, "charges": None,
            },
            "keywords": [], "effects": [], "counters": {},
        },
        {
            "entity_id": 11, "card_id": "DEMO_POWER_SELF", "card_type": "hero_power",
            "controller": "self", "visibility": "public", "zone": "hero_power", "position": None,
            "attributes": {
                "attack": None, "health": None, "max_health": None, "armor": None,
                "cost": 2, "cost_currency": "mana", "durability": None, "attacks_remaining": None,
                "exhausted": True, "silenced": None, "dormant": None, "charges": None,
            },
            "keywords": [], "effects": [], "counters": {"uses_this_turn": 0},
        },
        {
            "entity_id": 12, "card_id": "DEMO_POWER_OPP", "card_type": "hero_power",
            "controller": "opponent", "visibility": "public", "zone": "hero_power", "position": None,
            "attributes": {
                "attack": None, "health": None, "max_health": None, "armor": None,
                "cost": 2, "cost_currency": "mana", "durability": None, "attacks_remaining": None,
                "exhausted": True, "silenced": None, "dormant": None, "charges": None,
            },
            "keywords": [], "effects": [], "counters": {},
        },
    ]

    cards_by_id: dict[str, dict[str, Any]] = {
        "DEMO_HERO_SELF": {"card_id": "DEMO_HERO_SELF", "name": "Friendly Hero", "text": "", "card_type": "hero",
                           "classes": ["warrior"], "tribes": [], "base_cost": None, "base_attack": 0, "base_health": 30, "base_durability": None, "keywords": []},
        "DEMO_HERO_OPP": {"card_id": "DEMO_HERO_OPP", "name": "Opposing Hero", "text": "", "card_type": "hero",
                          "classes": ["mage"], "tribes": [], "base_cost": None, "base_attack": 0, "base_health": 30, "base_durability": None, "keywords": []},
        "DEMO_POWER_SELF": {"card_id": "DEMO_POWER_SELF", "name": "Armor Up", "text": "Gain 2 Armor.", "card_type": "hero_power",
                            "classes": ["warrior"], "tribes": [], "base_cost": 2, "base_attack": None, "base_health": None, "base_durability": None, "keywords": []},
        "DEMO_POWER_OPP": {"card_id": "DEMO_POWER_OPP", "name": "Fireblast", "text": "Deal 1 damage.", "card_type": "hero_power",
                           "classes": ["mage"], "tribes": [], "base_cost": 2, "base_attack": None, "base_health": None, "base_durability": None, "keywords": []},
    }

    hand_ids: list[int] = []
    board_ids: list[int] = []
    candidates: list[dict[str, Any]] = []
    mana = int(raw_state["mana_available"])

    for pos, row in enumerate(raw_state.get("hand") or []):
        eid = int(row["entity_id"])
        cid = str(row["card_id"])
        ctype = "minion" if row["kind"] == "minion" else "spell"
        hand_ids.append(eid)
        entities.append({
            "entity_id": eid, "card_id": cid, "card_type": ctype,
            "controller": "self", "visibility": "self", "zone": "hand", "position": pos,
            "attributes": {
                "attack": row["attack"] if ctype == "minion" else None,
                "health": row["health"] if ctype == "minion" else None,
                "max_health": row["health"] if ctype == "minion" else None,
                "armor": None, "cost": row["cost"], "cost_currency": "mana", "durability": None,
                "attacks_remaining": None, "exhausted": None, "silenced": False if ctype == "minion" else None,
                "dormant": False if ctype == "minion" else None, "charges": None,
            },
            "keywords": [], "effects": [], "counters": {},
        })
        cards_by_id[cid] = {
            "card_id": cid, "name": row["name"],
            "text": f"Deal {row['attack']} damage." if ctype == "spell" else "",
            "card_type": ctype, "classes": ["neutral"], "tribes": [],
            "base_cost": row["cost"],
            "base_attack": row["attack"] if ctype == "minion" else None,
            "base_health": row["health"] if ctype == "minion" else None,
            "base_durability": None, "keywords": [],
        }
        if not is_complete and row["cost"] <= mana:
            if ctype == "minion":
                candidates.append({"kind": "play_minion", "source_entity_id": eid, "placement": {"mode": "rightmost"}})
            else:
                candidates.append({"kind": "cast_spell", "source_entity_id": eid, "target_entity_id": 2})

    for pos, row in enumerate(raw_state.get("friendly_board") or []):
        eid = int(row["entity_id"])
        cid = str(row["card_id"])
        exh = bool(row["exhausted"])
        board_ids.append(eid)
        entities.append({
            "entity_id": eid, "card_id": cid, "card_type": "minion",
            "controller": "self", "visibility": "public", "zone": "play", "position": pos,
            "attributes": {
                "attack": row["attack"], "health": row["health"], "max_health": row["health"],
                "armor": None, "cost": None, "cost_currency": None, "durability": None,
                "attacks_remaining": 0 if exh else 1, "exhausted": exh,
                "silenced": False, "dormant": False, "charges": None,
            },
            "keywords": [], "effects": [], "counters": {},
        })
        cards_by_id.setdefault(cid, {
            "card_id": cid, "name": row["name"], "text": "", "card_type": "minion",
            "classes": ["neutral"], "tribes": [], "base_cost": row["cost"],
            "base_attack": row["attack"], "base_health": row["health"], "base_durability": None, "keywords": [],
        })
        if not is_complete and not exh and row["attack"] > 0:
            candidates.append({"kind": "attack", "source_entity_id": eid, "target_entity_id": 2})

    if not is_complete:
        candidates.append({"kind": "end_turn"})

    obs = p.new_observation({
        "observation_id": f"scaffold-obs-{seq}",
        "observed_at_ms": time.time_ns() // 1_000_000,
        "state_hash": "0" * 64,
        "turn": int(raw_state["turn"]),
        "phase": phase,
        "active_side": None if is_complete else "self",
        "remaining_time_ms": None,
        "self": {
            "hero_entity_id": 1,
            "hero_power_entity_ids": [11],
            "weapon_entity_id": None,
            "board_entity_ids": board_ids,
            "hand_entity_ids": hand_ids,
            "secret_entity_ids": [],
            "graveyard_entity_ids": [],
            "resources": {
                "mana_available": mana, "mana_max": int(raw_state["mana_max"]),
                "mana_used": max(0, int(raw_state["mana_max"]) - mana),
                "temporary_mana": 0, "overload_locked": 0, "overload_next_turn": 0, "counters": {},
            },
            "deck_count": 20,
            "initial_deck": None,
            "max_board_slots": 7,
            "max_hand_slots": 10,
            "fatigue": 0,
            "counters": {"cards_played_this_turn": 0},
        },
        "opponent": {
            "hero_entity_id": 2,
            "hero_power_entity_ids": [12],
            "weapon_entity_id": None,
            "board_entity_ids": [],
            "graveyard_entity_ids": [],
            "resources": {
                "mana_available": 0, "mana_max": int(raw_state["mana_max"]), "mana_used": 0,
                "temporary_mana": 0, "overload_locked": 0, "overload_next_turn": 0, "counters": {},
            },
            "hand_count": 3, "deck_count": 20, "secret_count": 0, "fatigue": 0, "counters": {},
        },
        "entities": entities,
        "choice": None,
    }, f"scaffold-obs-{seq}", time.time_ns() // 1_000_000)

    capabilities = {
        "action_kinds": ["mulligan", "play_minion", "attack", "cast_spell", "hero_power", "choose", "end_turn"],
        "placement_modes": ["rightmost"],
        "mulligan_modes": ["keep_all"],
        "choice_kinds": ["general_single"],
        "attack_sources": ["minion"],
        "sequence_supported": True,
        "targeted_minion_supported": False,
    }
    catalog = {"version": "scaffold-catalog-v1", "locale": "enUS", "cards": list(cards_by_id.values())}
    binding = {"client_build": "scaffold-owned-v3", "source": "owned_v3_host", "match": match_id}
    return observations.Frame(
        observation=obs,
        catalog=catalog,
        candidates=candidates,
        capabilities=capabilities,
        binding=binding,
        outcome=outcome,
    ).checked()


class ScaffoldBridgeDriver:
    """Adapter driver backed by real Frida BridgeRuntime + WAL ActionLeaseStore on OwnedHostProcess."""

    scope = "owned_v3_scaffold"

    def __init__(self, rt: BridgeRuntime, leases: ActionLeaseStore, host: OwnedHostProcess, *, match_id: str) -> None:
        self.rt = rt
        self.leases = leases
        self.host = host
        self.match_id = match_id
        self.seq = 0

    def capture(self) -> observations.Frame:
        self.seq += 1
        raw = capture_scaffold_state(self.rt, host=self.host)
        return _project_scaffold_frame(raw, match_id=self.match_id, seq=self.seq)

    def dispatch(self, action: dict[str, Any], frame: observations.Frame) -> action_execution.ActionResult:
        p.require(action in frame.candidates, "ACTION_NO_LONGER_LEGAL", "Action not in current candidates.")
        kind = action["kind"]
        turn = int(frame.observation["turn"])
        if kind in ("play_minion", "cast_spell"):
            channel = "scaffold.play_card"
            args = {"source_entity_id": action["source_entity_id"], "expected_turn": turn}
        elif kind == "attack":
            channel = "scaffold.attack"
            args = {"source_entity_id": action["source_entity_id"]}
        elif kind == "end_turn":
            channel = "scaffold.end_turn"
            args = {"expected_turn": turn}
        else:
            raise p.DecisionError("UNSUPPORTED_ACTION", f"Unsupported scaffold action kind: {kind}")

        res = execute_leased_action(
            self.rt,
            self.leases,
            channel=channel,
            args=args,
            optional_roots=("GameState",),
            host=self.host,
        )
        if res["lease_outcome"] == "completed":
            return action_execution.ActionResult("effect_confirmed", "OK", {"lease": res})
        if res["lease_outcome"] == "no_effect":
            return action_execution.ActionResult("not_dispatched", "STATE_STALE", {"lease": res})
        return action_execution.ActionResult("effect_unknown", "EFFECT_UNKNOWN", {"lease": res})


class GameServiceState:
    def __init__(self, rt: BridgeRuntime, leases: ActionLeaseStore, host: OwnedHostProcess) -> None:
        self.rt = rt
        self.leases = leases
        self.host = host
        self.started_at_ms = time.time_ns() // 1_000_000
        self._latest_lock = threading.Lock()
        self._latest_revision = 0
        self._latest_snapshot: dict[str, Any] | None = None

    def health(self) -> dict[str, Any]:
        st = self.rt.status()
        alive = not st["closed"] and not st["detached"] and bool(st["engine"])
        return {
            "status": "ok" if alive else "degraded",
            "target": self.rt.target.export(),
            "resident_session": st,
            "unresolved_leases": len(self.leases.unresolved_leases(self.rt.target)),
        }

    def truth(self) -> dict[str, Any]:
        t = game_truth.capture(self.rt, host=self.host)
        with self._latest_lock:
            self._latest_revision += 1
            self._latest_snapshot = {"revision": self._latest_revision, "truth": t}
        return t

    def latest_state(self) -> dict[str, Any]:
        with self._latest_lock:
            if self._latest_snapshot is None:
                return {"revision": 0, "truth": None}
            return dict(self._latest_snapshot)

    def execute_v3_read(self, body: dict[str, Any]) -> dict[str, Any]:
        channel = str(body.get("channel") or "")
        if not channel.startswith("read."):
            raise p.DecisionError("INVALID_REQUEST", "Read gateway only accepts read.* channels.")
        res = self.rt.execute_read(
            ReadSpec(
                channel=channel,
                request_id=secrets.token_hex(16),
                args=body.get("args") if isinstance(body.get("args"), dict) else {},
                optional_roots=tuple(body.get("optional_roots") or ("GameState",)),
            ),
            host=self.host,
        )
        if not op_quiescent(res) or res["bridge"].get("status") != "captured":
            raise ProbeError(res.get("bridge", {}).get("reason") or "read_failed", "V3 read channel failed.")
        return {"snapshot": res["bridge"]["snapshot"], "receipt": res}

    def run_demo_match(self, body: dict[str, Any]) -> dict[str, Any]:
        policy_url = str(body["policy_url"])
        slot_dir = Path(body.get("slot_dir") or (LOCAL / f"demo-match-{secrets.token_hex(4)}")).resolve()
        max_decisions = int(body.get("max_decisions", 32))
        max_seconds = float(body.get("max_seconds", 60.0))

        match_uuid = f"demo-match-{secrets.token_hex(8)}"
        start_res = execute_leased_action(
            self.rt, self.leases,
            channel="menu.start_demo_match",
            args={"match_uuid": match_uuid},
            optional_roots=("GameState",),
            host=self.host,
        )
        p.require(start_res["lease_outcome"] == "completed", "EFFECT_UNKNOWN", f"Demo start failed: {start_res['reason']}")

        journal = stores.DecisionStore(slot_dir / "controller")
        client = clients.PolicyClient(policy_url, journal)
        driver = ScaffoldBridgeDriver(self.rt, self.leases, self.host, match_id=match_uuid)
        binding = {
            "status": "confirmed",
            "observed_game_id": match_uuid,
            "match_id": match_uuid,
            "controller_session_id": wire.new_id("controller"),
            "connection_generation": 1,
            "start_execution_id": start_res["request_id"],
            "unresolved_execution_ids": [],
            "checks": dict.fromkeys(parts.BINDING_CHECKS, "verified"),
            "evidence_refs": [start_res["request_id"]],
        }
        adapter = adapters.GameAdapter(driver, journal, binding)
        session = loop.DecisionSession(client, adapter, sleep=lambda _: None)
        session.open()
        session_summary = session.run(max_decisions=max_decisions, max_seconds=max_seconds)

        settle_res = execute_leased_action(
            self.rt, self.leases,
            channel="menu.settle_demo_match",
            optional_roots=("GameState",),
            host=self.host,
        )
        p.require(settle_res["lease_outcome"] == "completed", "EFFECT_UNKNOWN", f"Demo settle failed: {settle_res['reason']}")
        final_truth = self.truth()
        return {
            "status": "completed",
            "match_id": match_uuid,
            "outcome": session_summary.get("outcome"),
            "decisions": session_summary.get("decisions"),
            "settled_classification": final_truth["classification"],
            "settled_scene": final_truth["connection"]["scene_raw"],
        }


class GameHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def __init__(self, address: tuple[str, int], state: GameServiceState):
        p.require(ipaddress.ip_address(address[0]).is_loopback, "policy_endpoint", "Game Service is loopback-only.")
        super().__init__(address, GameHTTPHandler)
        self.state = state


class GameHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _reply(self, code: int, payload: dict[str, Any]) -> None:
        body = (json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            self.close_connection = True

    def do_GET(self) -> None:
        if self.path == "/v1/health":
            self._reply(200, self.server.state.health())
        elif self.path == "/v1/truth":
            self._reply(200, self.server.state.truth())
        elif self.path == "/v1/latest-state":
            self._reply(200, self.server.state.latest_state())
        else:
            self._reply(404, {"error": "NOT_FOUND", "path": self.path})

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
            if self.path == "/v1/run_demo_match":
                self._reply(200, self.server.state.run_demo_match(body))
            elif self.path == "/v1/read":
                self._reply(200, self.server.state.execute_v3_read(body))
            else:
                self._reply(404, {"error": "NOT_FOUND", "path": self.path})
        except p.DecisionError as err:
            self._reply(400, {"error": err.code, "message": str(err)})
        except ProbeError as err:
            self._reply(409, {"error": err.code, "message": str(err)})


class LatestStateHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def __init__(self, address: tuple[str, int], state: GameServiceState):
        p.require(ipaddress.ip_address(address[0]).is_loopback, "policy_endpoint", "Read gateway is loopback-only.")
        super().__init__(address, GameHTTPHandler)
        self.state = state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8764)
    parser.add_argument("--latest-state-port", type=int, default=18764)
    lab_logging.add_log_level_arg(parser)
    args = parser.parse_args(argv)
    lab_logging.configure_runtime(level=args.log_level, skip_jsonschema=True)

    manifest = ensure_verified_manifest()
    store.private_directory(LOCAL)
    with OwnedHostProcess(manifest) as host, bridge_scope(
        host,
        manifest=manifest,
        control_db=LOCAL / "control-state.sqlite",
        artifacts_dir=LOCAL / "action-leases",
    ) as (rt, leases):
        state = GameServiceState(rt, leases, host)
        server = GameHTTPServer((args.host, args.port), state)
        read_server = LatestStateHTTPServer((args.host, args.latest_state_port), state)
        threading.Thread(target=read_server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()

        info = {
            "status": "listening",
            "url": f"http://{args.host}:{server.server_port}",
            "read_url": f"http://{args.host}:{read_server.server_port}/v1/read",
            "latest_state_url": f"http://{args.host}:{read_server.server_port}/v1/latest-state",
            "game_service_pid": os.getpid(),
            "owned_host_target": host.target.export(),
        }
        if ACTIVE_FILE.exists():
            ACTIVE_FILE.unlink()
        store.write(ACTIVE_FILE, info)
        print(json.dumps(info), flush=True)
        try:
            server.serve_forever(poll_interval=0.1)
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            read_server.shutdown()
            read_server.server_close()
            ACTIVE_FILE.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
