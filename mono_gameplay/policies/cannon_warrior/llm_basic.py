"""Cannon Warrior policy that uses one bounded LLM call for every multi-candidate decision."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
from typing import Any

from ... import decision_protocol_v1 as p, policy_api as sp, policy_deck_binding
from . import beam
from . import beam_llm as llm


VERSION = "cannon-warrior-pure-llm-v1"
INPUT_SCHEMA = "warrior_pure_llm_input_v1"
SYSTEM_PROMPT = (
    "You are the primary bounded Hearthstone decision policy. "
    "Choose exactly one supplied candidate using only player-view facts. "
    "Do not invent actions, targets, hidden cards, or game facts. "
    "Prefer immediate lethal, then avoid immediate loss, then tempo and resource value."
)


class WarriorLLMPolicy(beam.WarriorBeamPolicy):
    """Use the LLM as the primary selector; Beam is never used to rank candidates."""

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
        super().__init__(seed=seed, beam_width=1, max_depth=1)
        p.require(
            type(timeout_ms) is int and 100 <= timeout_ms <= 10_000,
            "INVALID_REQUEST",
            "timeout_ms must be in 100..10000.",
        )
        self.endpoint = endpoint
        self.model = model
        self.timeout_ms = timeout_ms
        self.client = llm.ResponsesClient(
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
            "selector": "llm_for_every_multi_candidate_decision",
            "fallback": "seeded_random_single_shot",
        }
        if self.configured_seed is not None:
            config["seed"] = self.configured_seed
        return sp.PolicyDescriptor(
            name="warrior_llm",
            version=VERSION,
            backend_kind="llm",
            artifact_sha256=digest.hexdigest(),
            config=policy_deck_binding.cannon_warrior_config(config),
        )

    def _fallback(
        self,
        policy_input: sp.PolicyInput,
        candidates: list[dict[str, Any]],
        *,
        tag: str,
        failure: str,
    ) -> sp.PolicyDecision:
        non_pass = [row for row in candidates if row["action"]["kind"] != "end_turn"]
        pool = non_pass if non_pass else candidates
        fallback = super()._random_fallback(policy_input, pool, tag=tag)
        return replace(
            fallback,
            reason=f"{VERSION}: llm_fallback({tag},{failure}); {fallback.reason}",
            metadata={
                "generator_kind": "seeded_fallback",
                "route": tag,
                "fallback_from": "pure_llm",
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
        tag = f"pure_llm:{phase or 'unknown'}"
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
            return self._fallback(policy_input, candidates, tag=tag, failure="non_traditional")
        call_budget_ms = min(self.timeout_ms, policy_input.decision_budget_ms - llm.DECISION_GUARD_MS)
        remaining = state["observation"].get("remaining_time_ms")
        if type(remaining) is int:
            call_budget_ms = min(call_budget_ms, remaining - llm.DECISION_GUARD_MS)
        if call_budget_ms < llm.MIN_CALL_BUDGET_MS:
            return self._fallback(
                policy_input,
                candidates,
                tag=tag,
                failure=f"budget_{max(0, call_budget_ms)}ms",
            )
        try:
            candidate_id, reason, latency_ms = self.client.select(
                policy_input,
                candidates,
                tag=tag,
                timeout_ms=call_budget_ms,
                system_prompt=SYSTEM_PROMPT,
                input_schema=INPUT_SCHEMA,
            )
        except llm.LLMSelectionError as error:
            return self._fallback(policy_input, candidates, tag=tag, failure=error.code)
        return sp.PolicyDecision.act(
            candidate_id,
            reason=f"{VERSION}: llm({tag}) {latency_ms:.0f}ms -> {candidate_id}: {reason}",
            metadata={
                "generator_kind": "llm",
                "route": "primary_candidate_selection",
                "model": self.model,
                "latency_ms": round(latency_ms, 1),
                "input_schema": INPUT_SCHEMA,
                "candidate_count": len(candidates),
            },
        )
