"""Model-agnostic policy backend API for the loopback policy service.

Hides concrete backend details (fixed-slot neural tensors/masks, LLM prompts, or
hand-written heuristics) behind a single request-in / candidate-decision-out boundary.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Any, Callable, Sequence

from . import certain_loss, decision_protocol_v1 as p, decision_protocol_v2 as wire, lab_logging, policy_deck_binding
from .policies.cannon_warrior import rules as warrior_rules

BACKEND_KINDS = ("rules", "slot_model", "llm", "custom")
LLM_REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class PolicyDescriptor:
    """Deterministic identity and compatibility metadata for a PolicyBackend backend."""

    name: str
    version: str
    backend_kind: str
    artifact_sha256: str
    config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        p.require(bool(self.name and self.version), "INVALID_REQUEST", "Policy name and version must be non-empty.")
        p.require(self.backend_kind in BACKEND_KINDS, "INVALID_REQUEST", f"Unsupported policy backend_kind: {self.backend_kind}")
        p.require(
            type(self.artifact_sha256) is str and len(self.artifact_sha256) == 64,
            "INVALID_REQUEST",
            "Policy artifact_sha256 must be a 64-character hex SHA256 digest.",
        )
        p.canonical(self.config)

    def service_marker(self, schema_sha256: str) -> dict[str, Any]:
        return {
            "schema_sha256": schema_sha256,
            "policy_interface": "policy_api_v1",
            "name": self.name,
            "policy": self.version,
            "backend_kind": self.backend_kind,
            "policy_sha256": self.artifact_sha256,
            "config": deepcopy(self.config),
        }


@dataclass(frozen=True)
class PolicyInput:
    """Immutable domain view of a v2 decision_request passed to any PolicyBackend."""

    request_id: str
    contract_id: str
    decision_seq: int
    decision_budget_ms: int
    plan_budget_ms: int
    max_actions: int
    result: str
    snapshot: dict[str, Any]

    @classmethod
    def from_request(cls, request: dict[str, Any]) -> "PolicyInput":
        wire.validate(request, "decision_request")
        payload = request["payload"]
        p.require(
            payload["result"] == "decision" and payload["snapshot"]["context"]["decision_context_id"] is not None,
            "INVALID_REQUEST",
            "Only active decision observations with a non-null decision_context_id may request a policy decision.",
        )
        return cls(
            request_id=request["request_id"],
            contract_id=request["contract_id"],
            decision_seq=request["decision_seq"],
            decision_budget_ms=request["decision_budget_ms"],
            plan_budget_ms=request["plan_budget_ms"],
            max_actions=request["max_actions"],
            result=payload["result"],
            snapshot=deepcopy(payload["snapshot"]),
        )

    @property
    def context(self) -> dict[str, Any]:
        return self.snapshot["context"]

    @property
    def state(self) -> dict[str, Any]:
        return self.snapshot["state"]

    @property
    def legal_actions(self) -> list[dict[str, Any]]:
        return self.snapshot["legal_actions"]

    @property
    def history(self) -> dict[str, Any]:
        return self.snapshot["history"]


@dataclass(frozen=True)
class PolicyStep:
    """One selected action step. Step 0 binds an offered candidate_id; tail intents may omit candidate_id."""

    candidate_id: str | None
    action: dict[str, Any] | None = None


@dataclass(frozen=True)
class PolicyDecision:
    """Backend-neutral decision returned to policy_service."""

    status: str
    steps: tuple[PolicyStep, ...] = ()
    wait_ms: int = 0
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def act(cls, candidate_id: str, *, reason: str, metadata: dict[str, Any] | None = None) -> "PolicyDecision":
        p.require(type(candidate_id) is str and bool(candidate_id), "INVALID_RESPONSE", "candidate_id must be non-empty.")
        return cls(
            status="act",
            steps=(PolicyStep(candidate_id=candidate_id),),
            wait_ms=0,
            reason=reason,
            metadata=deepcopy(metadata or {}),
        )

    @classmethod
    def act_plan(
        cls,
        steps: Sequence[PolicyStep],
        *,
        reason: str,
        metadata: dict[str, Any] | None = None,
    ) -> "PolicyDecision":
        step_tuple = tuple(steps)
        p.require(len(step_tuple) >= 1, "INVALID_RESPONSE", "An 'act' plan requires at least one step.")
        return cls(status="act", steps=step_tuple, wait_ms=0, reason=reason, metadata=deepcopy(metadata or {}))

    @classmethod
    def wait(
        cls,
        wait_ms: int,
        *,
        reason: str,
        metadata: dict[str, Any] | None = None,
    ) -> "PolicyDecision":
        p.require(type(wait_ms) is int and 0 <= wait_ms <= 1000, "INVALID_RESPONSE", "wait_ms must be in 0..1000.")
        return cls(status="wait", steps=(), wait_ms=wait_ms, reason=reason, metadata=deepcopy(metadata or {}))

    @classmethod
    def stop(cls, *, reason: str, metadata: dict[str, Any] | None = None) -> "PolicyDecision":
        return cls(status="stop", steps=(), wait_ms=0, reason=reason, metadata=deepcopy(metadata or {}))


def _certain_loss_decision(policy_input: PolicyInput) -> PolicyDecision | None:
    if not certain_loss.ENABLED:
        return None
    state = policy_input.state
    if state.get("kind") != "traditional" or not isinstance(state.get("observation"), dict):
        return None
    actions = []
    concede_ids = []
    for row in policy_input.legal_actions:
        action = row.get("action")
        if not isinstance(action, dict):
            return None
        actions.append(action)
        if action.get("kind") == "concede" and type(row.get("candidate_id")) is str:
            concede_ids.append(row["candidate_id"])
    proof = certain_loss.proven_certain_loss(state["observation"], actions)
    if proof is None:
        return None
    if len(concede_ids) != 1:
        lab_logging.warning(
            "policy",
            "proven certain loss has no unique concede candidate",
            request_id=policy_input.request_id,
            concede_candidates=len(concede_ids),
            **proof,
        )
        return None
    return PolicyDecision.act(
        concede_ids[0],
        reason="proven certain loss",
        metadata={"generator_kind": "certain_loss", "certain_loss": proof},
    )


class PolicyBackend(ABC):
    """Fixed interface implemented by rules, slot/PyTorch wrappers, and future LLM policies."""

    @abstractmethod
    def descriptor(self) -> PolicyDescriptor:
        """Return deterministic identity metadata for service journal binding."""

    @abstractmethod
    def decide(self, policy_input: PolicyInput) -> PolicyDecision:
        """Select an action/plan, wait, or stop without knowing HTTP or v2 wire envelopes."""


def execute_policy_request(
    policy: PolicyBackend,
    request: dict[str, Any],
    *,
    trace_sink: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run a PolicyBackend on a validated v2 decision_request and build a validated decision_response."""
    inp = PolicyInput.from_request(request)
    decision = _certain_loss_decision(inp) or policy.decide(inp)
    p.require(isinstance(decision, PolicyDecision), "INVALID_RESPONSE", "Policy must return a PolicyDecision.")
    p.require(decision.status in ("act", "wait", "stop"), "INVALID_RESPONSE", f"Invalid decision status: {decision.status}")
    p.canonical(decision.metadata)
    if trace_sink is not None:
        trace_sink({
            "status": decision.status,
            "wait_ms": decision.wait_ms,
            "reason": decision.reason,
            "metadata": deepcopy(decision.metadata),
        })

    by_id = {row["candidate_id"]: row for row in inp.legal_actions}
    wire_steps: list[dict[str, Any]] = []

    if decision.status == "act":
        p.require(
            1 <= len(decision.steps) <= inp.max_actions,
            "INVALID_RESPONSE",
            "Selected plan length must be within 1..max_actions.",
        )
        p.require(decision.wait_ms == 0, "INVALID_RESPONSE", "An 'act' decision must keep wait_ms == 0.")
        for idx, step in enumerate(decision.steps):
            if idx == 0 or step.candidate_id is not None:
                p.require(
                    type(step.candidate_id) is str and step.candidate_id in by_id,
                    "ACTION_NOT_OFFERED",
                    f"Step {idx + 1} candidate_id is not in snapshot.legal_actions.",
                )
                matched = by_id[step.candidate_id]
                if step.action is not None:
                    p.require(
                        step.action == matched["action"],
                        "INVALID_RESPONSE",
                        f"Step {idx + 1} action disagrees with its candidate_id payload.",
                    )
                wire_steps.append({
                    "step_id": f"step-{idx + 1}",
                    "candidate_id": matched["candidate_id"],
                    "action": deepcopy(matched["action"]),
                })
            else:
                p.require(type(step.action) is dict, "INVALID_RESPONSE", "Future intent step requires an action object.")
                wire_steps.append({
                    "step_id": f"step-{idx + 1}",
                    "candidate_id": None,
                    "action": deepcopy(step.action),
                })
    else:
        p.require(len(decision.steps) == 0, "INVALID_RESPONSE", "Non-act decisions must not include action steps.")
        if decision.status == "stop":
            p.require(decision.wait_ms == 0, "INVALID_RESPONSE", "Stop decisions must keep wait_ms == 0.")

    response = {
        "schema_version": wire.VERSION,
        "message_type": "decision_response",
        "request_id": inp.request_id,
        "contract_id": inp.contract_id,
        "decision_context_id": inp.context["decision_context_id"],
        "decision_id": "decision-" + wire.digest(request)[:48],
        "status": decision.status,
        "actions": wire_steps,
        "wait_ms": decision.wait_ms,
        "reason": decision.reason,
    }
    return wire.validate_response(response, request)


class WarriorRulesPolicy(PolicyBackend):
    """Existing hand-written Cannon Warrior heuristic adapted to PolicyBackend."""

    def descriptor(self) -> PolicyDescriptor:
        digest = hashlib.sha256()
        digest.update(Path(warrior_rules.__file__).read_bytes())
        digest.update(Path(policy_deck_binding.__file__).read_bytes())
        return PolicyDescriptor(
            name="warrior_rules",
            version=warrior_rules.VERSION,
            backend_kind="rules",
            artifact_sha256=digest.hexdigest(),
            config=policy_deck_binding.cannon_warrior_config({}),
        )

    def decide(self, policy_input: PolicyInput) -> PolicyDecision:
        state = policy_input.state
        p.require(state["kind"] == "traditional", "UNSUPPORTED_ACTION", "warrior_rules requires traditional public state.")
        actions = [row["action"] for row in policy_input.legal_actions]
        picked, reason = warrior_rules.rank(
            state["observation"],
            state["card_catalog"],
            actions,
            state["interaction_rules"],
            policy_input.history,
        )
        candidate = next((row for row in policy_input.legal_actions if picked and row["action"] == picked.action), None)
        if candidate is None:
            return PolicyDecision.stop(
                reason=reason,
                metadata={"generator_kind": "deterministic_rule", "route": "warrior_rules_stop"},
            )
        return PolicyDecision.act(
            candidate["candidate_id"],
            reason=reason,
            metadata={"generator_kind": "deterministic_rule", "route": "warrior_rules_rank"},
        )


DUAL_LLM_POLICY = "general_llm_dual"
WARRIOR_V7_POLICY = "warrior_llm_v7"
WARRIOR_V8_POLICY = "warrior_llm_v8"
DUAL_LLM_POLICIES = (DUAL_LLM_POLICY,)
DUAL_CAPABLE_POLICIES = (
    DUAL_LLM_POLICY, WARRIOR_V7_POLICY, WARRIOR_V8_POLICY, "warrior_llm_v6", "general_llm", "arena_play",
)
ARENA_POLICY_NAMES = ("arena_play", DUAL_LLM_POLICY)
POLICY_NAMES = ("warrior", "warrior_beam", "warrior_beam_llm", "warrior_llm", "warrior_llm_v2",
                "warrior_llm_v3", "warrior_llm_v4", "warrior_llm_v5", "warrior_llm_v6", WARRIOR_V7_POLICY,
                WARRIOR_V8_POLICY, "general_llm", DUAL_LLM_POLICY, "arena_play", "random")
REASONING_EFFORT_POLICIES = (
    "warrior_llm_v4", "warrior_llm_v5", "warrior_llm_v6", WARRIOR_V7_POLICY, WARRIOR_V8_POLICY, "general_llm", "arena_play",
)
MAX_OUTPUT_TOKENS_POLICIES = (
    "warrior_llm_v5", "warrior_llm_v6", WARRIOR_V7_POLICY, WARRIOR_V8_POLICY, "general_llm", "arena_play", DUAL_LLM_POLICY,
)
DEFAULT_POLICY_ID = "default"
DEFAULT_POLICY_BACKEND = "random"


@dataclass(frozen=True)
class DualModelConfig:
    fast_model: str = "o4-mini"
    fast_reasoning_effort: str = "low"
    slow_model: str = "o4-mini"
    slow_reasoning_effort: str = "medium"
    slow_grace_ms: int | None = 3_000

    @classmethod
    def from_marker(cls, roles):
        p.require(isinstance(roles, dict) and all(
            isinstance(roles.get(role), dict) and
            all(isinstance(roles[role].get(key), str) for key in ("model", "reasoning_effort"))
            for role in ("fast", "slow")
        ), "VERSION_UNSUPPORTED", "Missing original dual LLM model settings.")
        kwargs: dict[str, Any] = {
            f"{role}_{key}": roles[role][key]
            for role in ("fast", "slow")
            for key in ("model", "reasoning_effort")
        }
        if "slow_grace_ms" in roles:
            grace = roles["slow_grace_ms"]
            p.require(
                grace is None or (type(grace) is int and 0 <= grace <= 25_000),
                "VERSION_UNSUPPORTED",
                "Invalid original dual LLM slow_grace_ms setting.",
            )
            kwargs["slow_grace_ms"] = grace
        return cls(**kwargs)


def add_dual_model_args(parser) -> None:
    for role in ("fast", "slow"):
        parser.add_argument(f"--llm-{role}-model", help=f"Model for the dual LLM {role} role.")
        parser.add_argument(f"--llm-{role}-reasoning-effort", choices=LLM_REASONING_EFFORTS,
                            help=f"Reasoning effort for the dual LLM {role} role.")
    parser.add_argument(
        "--llm-slow-grace-ms",
        type=int,
        default=None,
        help="Max extra ms to wait for slow model once fast succeeds (default 3000; 0 switches immediately).",
    )


def dual_model_overrides(args) -> dict[str, Any]:
    return {field_name: value for field_name in DualModelConfig.__dataclass_fields__
            if (value := getattr(args, f"llm_{field_name}", None)) is not None}


def resolve_policy(
    spec: PolicyBackend | Callable[[dict[str, Any]], dict[str, Any]] | str | None,
    *,
    seed: int | None = None,
    llm_endpoint: str | None = None,
    llm_model: str | None = None,
    llm_reasoning_effort: str | None = None,
    llm_max_output_tokens: int | None = None,
    llm_timeout_ms: int | None = None,
    llm_diagnostics_dir: Path | None = None,
    llm_dual: DualModelConfig | None = None,
) -> tuple[PolicyBackend | None, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Resolve a registered PolicyBackend instance or a legacy callable."""
    p.require(llm_dual is None or spec in DUAL_CAPABLE_POLICIES, "INVALID_REQUEST",
              f"Dual model options require --default-policy in {DUAL_CAPABLE_POLICIES}.")
    p.require(llm_dual is None or llm_model is None, "INVALID_REQUEST",
              "Use --llm-fast-model and --llm-slow-model for dual LLM instead of --llm-model.")
    p.require(
        llm_reasoning_effort is None or llm_reasoning_effort in LLM_REASONING_EFFORTS,
        "INVALID_REQUEST",
        f"llm_reasoning_effort must be one of {LLM_REASONING_EFFORTS}.",
    )
    p.require(
        llm_reasoning_effort in (None, "none") or spec in REASONING_EFFORT_POLICIES,
        "INVALID_REQUEST",
        f"Non-default reasoning effort is supported only by {REASONING_EFFORT_POLICIES}.",
    )
    p.require(
        llm_max_output_tokens is None
        or (type(llm_max_output_tokens) is int and 1 <= llm_max_output_tokens <= 32768),
        "INVALID_REQUEST",
        "llm_max_output_tokens must be an integer in 1..32768.",
    )
    p.require(
        llm_max_output_tokens is None or spec in MAX_OUTPUT_TOKENS_POLICIES,
        "INVALID_REQUEST",
        f"Custom max_output_tokens is supported only by {MAX_OUTPUT_TOKENS_POLICIES}.",
    )
    if isinstance(spec, PolicyBackend):
        return spec, lambda req: execute_policy_request(spec, req)
    if spec is None or spec == "warrior":
        pol = WarriorRulesPolicy()
        return pol, lambda req: execute_policy_request(pol, req)
    if spec == "warrior_beam":
        from .policies.cannon_warrior import beam
        pol = beam.WarriorBeamPolicy(seed=seed)
        return pol, lambda req: execute_policy_request(pol, req)
    if spec == "warrior_beam_llm":
        from .policies.cannon_warrior import beam_llm
        kwargs: dict[str, Any] = {"seed": seed}
        if llm_endpoint is not None:
            kwargs["endpoint"] = llm_endpoint
        if llm_model is not None:
            kwargs["model"] = llm_model
        if llm_timeout_ms is not None:
            kwargs["timeout_ms"] = llm_timeout_ms
        if llm_diagnostics_dir is not None:
            kwargs["diagnostics_dir"] = llm_diagnostics_dir
        pol = beam_llm.WarriorBeamLLMPolicy(**kwargs)
        return pol, lambda req: execute_policy_request(pol, req)
    if spec == "warrior_llm":
        from .policies.cannon_warrior import llm_basic
        kwargs = {"seed": seed}
        if llm_endpoint is not None:
            kwargs["endpoint"] = llm_endpoint
        if llm_model is not None:
            kwargs["model"] = llm_model
        if llm_timeout_ms is not None:
            kwargs["timeout_ms"] = llm_timeout_ms
        if llm_diagnostics_dir is not None:
            kwargs["diagnostics_dir"] = llm_diagnostics_dir
        pol = llm_basic.WarriorLLMPolicy(**kwargs)
        return pol, lambda req: execute_policy_request(pol, req)
    if spec == "warrior_llm_v2":
        from .policies.cannon_warrior import llm_full
        kwargs = {"seed": seed}
        if llm_endpoint is not None:
            kwargs["endpoint"] = llm_endpoint
        if llm_model is not None:
            kwargs["model"] = llm_model
        if llm_timeout_ms is not None:
            kwargs["timeout_ms"] = llm_timeout_ms
        if llm_diagnostics_dir is not None:
            kwargs["diagnostics_dir"] = llm_diagnostics_dir
        pol = llm_full.WarriorFullLLMPolicy(**kwargs)
        return pol, lambda req: execute_policy_request(pol, req)
    if spec == "warrior_llm_v3":
        from .policies.cannon_warrior import llm_compact
        kwargs = {"seed": seed}
        if llm_endpoint is not None:
            kwargs["endpoint"] = llm_endpoint
        if llm_model is not None:
            kwargs["model"] = llm_model
        if llm_timeout_ms is not None:
            kwargs["timeout_ms"] = llm_timeout_ms
        if llm_diagnostics_dir is not None:
            kwargs["diagnostics_dir"] = llm_diagnostics_dir
        pol = llm_compact.WarriorCompactLLMPolicy(**kwargs)
        return pol, lambda req: execute_policy_request(pol, req)
    if spec == "warrior_llm_v4":
        from .policies.cannon_warrior import llm_guided
        kwargs = {"seed": seed}
        if llm_endpoint is not None:
            kwargs["endpoint"] = llm_endpoint
        if llm_model is not None:
            kwargs["model"] = llm_model
        if llm_reasoning_effort is not None:
            kwargs["reasoning_effort"] = llm_reasoning_effort
        if llm_timeout_ms is not None:
            kwargs["timeout_ms"] = llm_timeout_ms
        if llm_diagnostics_dir is not None:
            kwargs["diagnostics_dir"] = llm_diagnostics_dir
        pol = llm_guided.WarriorGuidedLLMPolicy(**kwargs)
        return pol, lambda req: execute_policy_request(pol, req)
    if spec == "warrior_llm_v5":
        from .policies.cannon_warrior import llm_tactical
        kwargs = {"seed": seed}
        if llm_endpoint is not None:
            kwargs["endpoint"] = llm_endpoint
        if llm_model is not None:
            kwargs["model"] = llm_model
        if llm_reasoning_effort is not None:
            kwargs["reasoning_effort"] = llm_reasoning_effort
        if llm_max_output_tokens is not None:
            kwargs["max_output_tokens"] = llm_max_output_tokens
        if llm_timeout_ms is not None:
            kwargs["timeout_ms"] = llm_timeout_ms
        if llm_diagnostics_dir is not None:
            kwargs["diagnostics_dir"] = llm_diagnostics_dir
        pol = llm_tactical.WarriorTacticalLLMPolicy(**kwargs)
        return pol, lambda req: execute_policy_request(pol, req)
    if spec == "warrior_llm_v6":
        from .policies.cannon_warrior import llm_planner
        kwargs = {"seed": seed}
        if llm_endpoint is not None:
            kwargs["endpoint"] = llm_endpoint
        if llm_model is not None:
            kwargs["model"] = llm_model
        if llm_reasoning_effort is not None and llm_dual is None:
            kwargs["reasoning_effort"] = llm_reasoning_effort
        if llm_max_output_tokens is not None:
            kwargs["max_output_tokens"] = llm_max_output_tokens
        if llm_timeout_ms is not None:
            kwargs["timeout_ms"] = llm_timeout_ms
        if llm_diagnostics_dir is not None:
            kwargs["diagnostics_dir"] = llm_diagnostics_dir
        if llm_dual is not None:
            kwargs["llm_dual"] = llm_dual
        pol = llm_planner.WarriorPlannerLLMPolicy(**kwargs)
        return pol, lambda req: execute_policy_request(pol, req)
    if spec in (WARRIOR_V7_POLICY, WARRIOR_V8_POLICY):
        from .policies.cannon_warrior import llm_strategic

        policy_type: type[llm_strategic.WarriorStrategicLLMPolicy] = llm_strategic.WarriorStrategicLLMPolicy
        if spec == WARRIOR_V8_POLICY:
            from .policies.cannon_warrior import llm_few_shot

            policy_type = llm_few_shot.WarriorFewShotLLMPolicy

        kwargs = {"seed": seed}
        if llm_endpoint is not None:
            kwargs["endpoint"] = llm_endpoint
        if llm_model is not None:
            kwargs["model"] = llm_model
        if llm_reasoning_effort is not None and llm_dual is None:
            kwargs["reasoning_effort"] = llm_reasoning_effort
        if llm_max_output_tokens is not None:
            kwargs["max_output_tokens"] = llm_max_output_tokens
        if llm_timeout_ms is not None:
            kwargs["timeout_ms"] = llm_timeout_ms
        if llm_diagnostics_dir is not None:
            kwargs["diagnostics_dir"] = llm_diagnostics_dir
        if llm_dual is not None:
            kwargs["llm_dual"] = llm_dual
        pol = policy_type(**kwargs)
        return pol, lambda req: execute_policy_request(pol, req)
    if spec == DUAL_LLM_POLICY:
        from .policies import general_llm_dual, compact_player_view_v2 as v2

        p.require(llm_model is None, "INVALID_REQUEST", "Use --llm-fast-model and --llm-slow-model for dual LLM.")
        pol = general_llm_dual.GeneralDualLLMPolicy(
            models=llm_dual or DualModelConfig(), endpoint=llm_endpoint, seed=seed,
            timeout_ms=llm_timeout_ms if llm_timeout_ms is not None else v2.DEFAULT_TIMEOUT_MS,
            max_output_tokens=llm_max_output_tokens if llm_max_output_tokens is not None else v2.DEFAULT_MAX_OUTPUT_TOKENS,
            diagnostics_dir=llm_diagnostics_dir,
        )
        return pol, lambda req: execute_policy_request(pol, req)
    if spec in ("general_llm", "arena_play"):
        from .policies import arena_play, general_llm
        kwargs = {"seed": seed}
        if llm_endpoint is not None:
            kwargs["endpoint"] = llm_endpoint
        if llm_model is not None:
            kwargs["model"] = llm_model
        if llm_reasoning_effort is not None and llm_dual is None:
            kwargs["reasoning_effort"] = llm_reasoning_effort
        if llm_max_output_tokens is not None:
            kwargs["max_output_tokens"] = llm_max_output_tokens
        if llm_timeout_ms is not None:
            kwargs["timeout_ms"] = llm_timeout_ms
        if llm_diagnostics_dir is not None:
            kwargs["diagnostics_dir"] = llm_diagnostics_dir
        if llm_dual is not None:
            kwargs["llm_dual"] = llm_dual
        cls = arena_play.ArenaPlayPolicy if spec == "arena_play" else general_llm.GeneralLLMPolicy
        pol = cls(**kwargs)
        return pol, lambda req: execute_policy_request(pol, req)
    if spec == "random":
        from .policies import random
        pol = random.RandomPolicy(seed=seed)
        return pol, lambda req: execute_policy_request(pol, req)
    if callable(spec):
        return None, spec
    raise p.DecisionError("INVALID_REQUEST", f"Unsupported strategy policy specification: {spec!r}")
