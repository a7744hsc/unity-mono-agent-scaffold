"""Cannon Warrior LLM policy with a full normalized player-view prompt."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any

from ... import decision_protocol_v1 as p, policy_api as sp, policy_deck_binding
from . import beam
from . import beam_llm as llm


VERSION = "cannon-warrior-pure-llm-v2"
INPUT_SCHEMA = "warrior_pure_llm_input_v2"
SYSTEM_PROMPT = (
    "You are the primary bounded Hearthstone decision policy. "
    "The user payload contains the complete normalized player-view state available to the policy. "
    "Entity IDs are opaque match-local handles; correlate them only with supplied entities and candidates. "
    "Choose exactly one supplied candidate. Never invent actions, targets, hidden cards, legality, or missing facts. "
    "Prefer immediate lethal, then avoid immediate loss, then tempo, resource value, and the deck's visible synergies."
)


def _normalized_state(state: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(state)
    observation = result.get("observation")
    if isinstance(observation, dict):
        for key in ("observation_id", "state_hash", "observed_at_ms"):
            observation.pop(key, None)
    return result


def _candidate_rows(
    policy_input: sp.PolicyInput,
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    state = policy_input.state
    observation = state["observation"]
    catalog = {row["card_id"]: row for row in state["card_catalog"].get("cards", [])}
    entities = {row["entity_id"]: row for row in observation.get("entities") or []}
    rows = []
    for candidate in candidates:
        action = candidate["action"]
        rows.append({
            "candidate_id": candidate["candidate_id"],
            "action": deepcopy(action),
            "source": llm._entity_summary(entities.get(action.get("source_entity_id")), catalog),
            "target": llm._entity_summary(entities.get(action.get("target_entity_id")), catalog),
            "selected_entities": [
                llm._entity_summary(entities.get(entity_id), catalog)
                for entity_id in action.get("entity_ids") or action.get("replace_entity_ids") or []
            ],
        })
    return rows


def _derived_public_facts(
    policy_input: sp.PolicyInput,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    observation = policy_input.state["observation"]
    turn = observation.get("turn")
    history_events = list((policy_input.history or {}).get("events") or [])
    entities = {row["entity_id"]: row for row in observation.get("entities") or []}
    current_turn_events = [event for event in history_events if event.get("turn") == turn]
    fire_spell_played = any(
        event.get("actor") == "self"
        and event.get("kind") == "action_effect"
        and (event.get("action") or {}).get("kind") == "cast_spell"
        and bool(set(event.get("card_ids") or ()) & beam.FIRE_SPELL_IDS)
        for event in current_turn_events
    )
    attack_pairs = [
        {
            "source_entity_id": row["action"].get("source_entity_id"),
            "target_entity_id": row["action"].get("target_entity_id"),
        }
        for row in candidates
        if row["action"].get("kind") == "attack"
    ]
    enemy_taunts = [
        entity_id
        for entity_id in observation.get("opponent", {}).get("board_entity_ids") or []
        if entity_id in entities
        and "taunt" in (entities[entity_id].get("keywords") or [])
        and (entities[entity_id].get("attributes") or {}).get("health", 0) > 0
    ]
    return {
        "fire_spell_played_this_turn": fire_spell_played,
        "current_turn_public_events": current_turn_events,
        "native_legal_attack_pairs": attack_pairs,
        "enemy_taunt_entity_ids": enemy_taunts,
        "available_action_kinds": sorted({row["action"]["kind"] for row in candidates}),
    }


def build_full_model_input(
    policy_input: sp.PolicyInput,
    candidates: list[dict[str, Any]],
    *,
    tag: str,
) -> dict[str, Any]:
    snapshot = policy_input.snapshot
    state = policy_input.state
    observation = state["observation"]
    result = {
        "schema_version": INPUT_SCHEMA,
        "task": "Select exactly one offered candidate for the current Hearthstone decision.",
        "decision": {
            "uncertainty_tag": tag,
            "decision_seq": policy_input.decision_seq,
            "phase": observation.get("phase"),
            "turn": observation.get("turn"),
            "active_side": observation.get("active_side"),
            "remaining_time_ms": observation.get("remaining_time_ms"),
            "decision_budget_ms": policy_input.decision_budget_ms,
        },
        "player_view_state": _normalized_state(state),
        "public_history": deepcopy(policy_input.history),
        "derived_public_facts": _derived_public_facts(policy_input, candidates),
        "candidates": _candidate_rows(policy_input, candidates),
        "observation_quality": deepcopy(snapshot.get("quality")),
        "snapshot_consistency": {
            key: deepcopy((snapshot.get("consistency") or {}).get(key))
            for key in ("method", "status", "checks")
        },
        "control_quality": {
            "status": (snapshot.get("control") or {}).get("status"),
            "checks": deepcopy((snapshot.get("control") or {}).get("checks")),
            "unresolved_execution_ids": deepcopy(
                (snapshot.get("control") or {}).get("unresolved_execution_ids") or []
            ),
            "quarantined_execution_ids": deepcopy(
                (snapshot.get("control") or {}).get("quarantined_execution_ids") or []
            ),
        },
        "constraints": [
            "Return one candidate_id exactly as offered.",
            "Entity IDs have no intrinsic card meaning; use the supplied state and candidate mappings.",
            "Native legal candidates are authoritative for action and target legality.",
            "Never invent hidden cards, unobserved identities, effects, or game facts.",
            "Treat missing and incomplete information as unknown.",
            "Prefer immediate lethal, then avoid immediate loss, then tempo and resource value.",
        ],
    }
    p.require(
        len(p.canonical(result)) <= p.REQUEST_BYTES,
        "PAYLOAD_TOO_LARGE",
        "Full normalized LLM input exceeds the bounded policy request size.",
    )
    return result


class FullStateResponsesClient(llm.ResponsesClient):
    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        transport: llm.Transport | None = None,
        diagnostics_dir: Path | None = None,
    ) -> None:
        self._delegate_transport = transport
        self._full_model_input: dict[str, Any] | None = None
        super().__init__(
            endpoint,
            model,
            transport=self._transport_with_full_input,
            diagnostics_dir=diagnostics_dir,
        )
        self.transport_kind = "custom" if transport is not None else "http"

    def _transport_with_full_input(
        self,
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> dict[str, Any]:
        p.require(self._full_model_input is not None, "MODEL_ERROR", "Full LLM input was not prepared.")
        payload["input"][1]["content"][0]["text"] = json.dumps(
            self._full_model_input,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        if self._delegate_transport is not None:
            return self._delegate_transport(payload, timeout_seconds)
        return super()._http_transport(payload, timeout_seconds)

    def select_full(
        self,
        policy_input: sp.PolicyInput,
        candidates: list[dict[str, Any]],
        *,
        tag: str,
        timeout_ms: int,
    ) -> tuple[str, str, float]:
        self._full_model_input = build_full_model_input(policy_input, candidates, tag=tag)
        try:
            return super().select(
                policy_input,
                candidates,
                tag=tag,
                timeout_ms=timeout_ms,
                system_prompt=SYSTEM_PROMPT,
                input_schema=INPUT_SCHEMA,
            )
        finally:
            self._full_model_input = None


class WarriorFullLLMPolicy(beam.WarriorBeamPolicy):
    """Use the LLM over complete normalized player-view state; Beam is fallback only."""

    def __init__(
        self,
        *,
        seed: int | None = None,
        endpoint: str = llm.DEFAULT_ENDPOINT,
        model: str = llm.DEFAULT_MODEL,
        timeout_ms: int = llm.DEFAULT_TIMEOUT_MS,
        transport: llm.Transport | None = None,
        diagnostics_dir: Path | None = None,
    ) -> None:
        super().__init__(seed=seed)
        p.require(
            type(timeout_ms) is int and 100 <= timeout_ms <= 10_000,
            "INVALID_REQUEST",
            "timeout_ms must be in 100..10000.",
        )
        self.endpoint = endpoint
        self.model = model
        self.timeout_ms = timeout_ms
        self.client = FullStateResponsesClient(
            endpoint,
            model,
            transport=transport,
            diagnostics_dir=diagnostics_dir,
        )

    def descriptor(self) -> sp.PolicyDescriptor:
        digest = hashlib.sha256()
        digest.update(Path(beam.__file__).read_bytes())
        digest.update(Path(llm.__file__).read_bytes())
        digest.update(Path(__file__).read_bytes())
        digest.update(Path(policy_deck_binding.__file__).read_bytes())
        config: dict[str, Any] = {
            "endpoint": self.endpoint,
            "model": self.model,
            "timeout_ms": self.timeout_ms,
            "selector": "llm_full_normalized_player_view",
            "input_schema": INPUT_SCHEMA,
            "fallback": beam.VERSION,
        }
        if self.configured_seed is not None:
            config["seed"] = self.configured_seed
        return sp.PolicyDescriptor(
            name="warrior_llm_v2",
            version=VERSION,
            backend_kind="llm",
            artifact_sha256=digest.hexdigest(),
            config=policy_deck_binding.cannon_warrior_config(config),
        )

    def _fallback(
        self,
        policy_input: sp.PolicyInput,
        *,
        tag: str,
        failure: str,
    ) -> sp.PolicyDecision:
        fallback = super().decide(policy_input)
        return replace(
            fallback,
            reason=f"{VERSION}: beam_fallback({tag},{failure}); {fallback.reason}",
            metadata={
                "generator_kind": "beam_fallback",
                "route": tag,
                "fallback_from": "pure_llm_v2",
                "failure": failure,
                "fallback": fallback.metadata,
            },
        )

    def decide(self, policy_input: sp.PolicyInput) -> sp.PolicyDecision:
        candidates = list(policy_input.legal_actions)
        if not candidates:
            return sp.PolicyDecision.stop(
                reason=f"{VERSION}: no legal candidates",
                metadata={"generator_kind": "deterministic_rule", "route": "no_candidates"},
            )
        state = policy_input.state
        phase = (
            state["observation"].get("phase")
            if state["kind"] == "traditional"
            else state.get("phase")
        )
        tag = f"pure_llm_v2:{phase or 'unknown'}"
        if len(candidates) == 1:
            row = candidates[0]
            return sp.PolicyDecision.act(
                row["candidate_id"],
                reason=f"{VERSION}: deterministic_single({tag}) -> {row['action']['kind']}",
                metadata={
                    "generator_kind": "deterministic_rule",
                    "route": "unique_candidate",
                    "selected_action_kind": row["action"]["kind"],
                },
            )
        if state["kind"] != "traditional":
            return self._fallback(policy_input, tag=tag, failure="non_traditional")
        call_budget_ms = min(self.timeout_ms, policy_input.decision_budget_ms - llm.DECISION_GUARD_MS)
        remaining = state["observation"].get("remaining_time_ms")
        if type(remaining) is int:
            call_budget_ms = min(call_budget_ms, remaining - llm.DECISION_GUARD_MS)
        if call_budget_ms < llm.MIN_CALL_BUDGET_MS:
            return self._fallback(
                policy_input,
                tag=tag,
                failure=f"budget_{max(0, call_budget_ms)}ms",
            )
        try:
            candidate_id, reason, latency_ms = self.client.select_full(
                policy_input,
                candidates,
                tag=tag,
                timeout_ms=call_budget_ms,
            )
        except llm.LLMSelectionError as error:
            return self._fallback(policy_input, tag=tag, failure=error.code)
        except p.DecisionError as error:
            return self._fallback(policy_input, tag=tag, failure=error.code)
        return sp.PolicyDecision.act(
            candidate_id,
            reason=f"{VERSION}: llm({tag}) {latency_ms:.0f}ms -> {candidate_id}: {reason}",
            metadata={
                "generator_kind": "llm",
                "route": "primary_full_state_selection",
                "model": self.model,
                "latency_ms": round(latency_ms, 1),
                "input_schema": INPUT_SCHEMA,
                "candidate_count": len(candidates),
                "input_bytes": len(p.canonical(build_full_model_input(policy_input, candidates, tag=tag))),
            },
        )
