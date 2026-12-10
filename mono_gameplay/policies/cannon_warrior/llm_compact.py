"""Compact player-view Cannon Warrior LLM policy (v3) built on compact_player_view_v1."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
from typing import Any

from ... import decision_protocol_v1 as p, policy_api as sp, policy_deck_binding
from .. import compact_player_view_v1 as llm
from . import beam


VERSION = "cannon-warrior-pure-llm-v3-compact"
INPUT_SCHEMA = llm.INPUT_SCHEMA
MAX_INPUT_BYTES = llm.MAX_INPUT_BYTES
MAX_OUTPUT_TOKENS = llm.MAX_OUTPUT_TOKENS
SYSTEM_PROMPT = llm.SYSTEM_PROMPT
EvidenceProvider = llm.EvidenceProvider
CompactRequest = llm.CompactRequest
compact_action = llm.compact_action
build_compact_request = llm.build_compact_request
CompactResponsesClient = llm.CompactResponsesClient


class WarriorCompactLLMPolicy(beam.WarriorBeamPolicy):
    """Use a compact evidence-closed LLM request; Beam v3 handles every unsafe case."""

    def __init__(
        self,
        *,
        seed: int | None = None,
        endpoint: str = llm.DEFAULT_ENDPOINT,
        model: str = llm.DEFAULT_MODEL,
        timeout_ms: int = llm.DEFAULT_TIMEOUT_MS,
        transport: llm.Transport | None = None,
        diagnostics_dir: Path | None = None,
        evidence_provider: EvidenceProvider | None = None,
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
        self.evidence_provider = evidence_provider
        self.client = CompactResponsesClient(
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
            "selector": "llm_compact_evidence_closed_player_view",
            "input_schema": INPUT_SCHEMA,
            "max_input_bytes": MAX_INPUT_BYTES,
            "evidence_source": (
                "injected" if self.evidence_provider is not None else "adapter_snapshot"
            ),
            "fallback": beam.VERSION,
        }
        if self.configured_seed is not None:
            config["seed"] = self.configured_seed
        return sp.PolicyDescriptor(
            name="warrior_llm_v3",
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
                "fallback_from": "pure_llm_v3_compact",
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
        tag = f"pure_llm_v3_compact:{phase or 'unknown'}"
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
        call_budget_ms = min(
            self.timeout_ms,
            policy_input.decision_budget_ms - llm.DECISION_GUARD_MS,
        )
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
            evidence = self.evidence_provider(policy_input) if self.evidence_provider else None
            request = build_compact_request(
                policy_input,
                candidates,
                adapter_evidence=evidence,
            )
            candidate_id, reason, latency_ms = self.client.select_compact(
                policy_input,
                request,
                tag=tag,
                timeout_ms=call_budget_ms,
            )
        except llm.LLMSelectionError as error:
            return self._fallback(policy_input, tag=tag, failure=error.code)
        except p.DecisionError as error:
            return self._fallback(policy_input, tag=tag, failure=error.code)
        return sp.PolicyDecision.act(
            candidate_id,
            reason=(
                f"{VERSION}: llm({tag}) {latency_ms:.0f}ms "
                f"-> {candidate_id}: {reason}"
            ),
            metadata={
                "generator_kind": "llm",
                "route": "primary_compact_selection",
                "model": self.model,
                "latency_ms": round(latency_ms, 1),
                "input_schema": INPUT_SCHEMA,
                "candidate_count": len(candidates),
                "input_bytes": request.input_bytes,
            },
        )
