"""Prefer a slow LLM plan, with a concurrent fast LLM as backup."""

from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
from threading import BoundedSemaphore
from time import monotonic

from .. import decision_protocol_v1 as p, lab_logging, policy_api as sp, private_store
from . import arena_play, compact_player_view_v2 as v2, general_llm


class _ModelOnly:
    def __init__(self, *, request, **kwargs):
        super().__init__(**kwargs)
        self._request = request

    def _build_request(self, policy_input, candidates):
        return self._request

    def _fallback(self, policy_input, *, tag, failure):
        raise v2.LLMSelectionError(failure, f"Model could not supply a valid decision ({tag}).")


class _GeneralModel(_ModelOnly, general_llm.GeneralLLMPolicy):
    pass


class _ArenaModel(_ModelOnly, arena_play.ArenaPlayPolicy):
    pass


@dataclass(frozen=True)
class _Attempt:
    status: str
    decision: sp.PolicyDecision | None = None
    next_turn_plan: str | None = None


class GeneralDualLLMPolicy(sp.PolicyBackend):
    def __init__(self, *, models: sp.DualModelConfig, endpoint=None, seed=None,
                 timeout_ms=v2.DEFAULT_TIMEOUT_MS, max_output_tokens=v2.DEFAULT_MAX_OUTPUT_TOKENS,
                 diagnostics_dir: Path | None = None,
                 fast_transport: v2.Transport | None = None, slow_transport: v2.Transport | None = None):
        self.models = {
            "fast": {"model": models.fast_model, "reasoning_effort": models.fast_reasoning_effort},
            "slow": {"model": models.slow_model, "reasoning_effort": models.slow_reasoning_effort},
        }
        self.options = dict(endpoint=endpoint, timeout_ms=timeout_ms, max_output_tokens=max_output_tokens)
        self.seed = seed
        self.diagnostics_dir = private_store.private_directory(diagnostics_dir) if diagnostics_dir is not None else None
        self._transports = {"fast": fast_transport, "slow": slow_transport}
        self._general = general_llm.GeneralLLMPolicy(seed=seed, **self.options, **self.models["slow"])
        self._arena = arena_play.ArenaPlayPolicy(seed=seed, **self.options, **self.models["slow"])
        fast = general_llm.GeneralLLMPolicy(**self.options, **self.models["fast"])
        self.models["slow"]["endpoint"] = self._general.endpoint
        self.models["fast"]["endpoint"] = fast.endpoint
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dual-llm")
        self._slots = {role: BoundedSemaphore(1) for role in self.models}

    def descriptor(self) -> sp.PolicyDescriptor:
        profiles = {"general": self._general.descriptor(), "arena": self._arena.descriptor()}
        digest = hashlib.sha256(Path(__file__).read_bytes())
        for profile in profiles.values():
            digest.update(bytes.fromhex(profile.artifact_sha256))
        return sp.PolicyDescriptor(sp.DUAL_LLM_POLICY, "general-hearthstone-dual-llm-v1", "llm", digest.hexdigest(), {
            **self.options,
            "models": self.models,
            "seed": self.seed,
            "input_schema": v2.INPUT_SCHEMA,
            "profiles": {mode: {"prompt_sha256": profile.config["system_prompt_sha256"],
                                "fallback": profile.config["fallback"]} for mode, profile in profiles.items()},
            "requires_expected_deck_id": False,
        })

    def _attempt(self, role, branch, request, inp, start, deadline, directory, identity) -> _Attempt:
        config = self.models[role]
        result = None
        next_plan = None
        remaining_ms = int((deadline - monotonic()) * 1_000)
        if remaining_ms < v2.MIN_CALL_BUDGET_MS:
            status = "budget_exhausted"
        else:
            model = branch(request=request, **{**self.options, **config},
                           diagnostics_dir=directory / role if directory is not None else None,
                           transport=self._transports[role])
            remaining_ms = int((deadline - monotonic()) * 1_000)
            if remaining_ms < v2.MIN_CALL_BUDGET_MS:
                status = "budget_exhausted"
            else:
                try:
                    result = model.decide(replace(inp, decision_budget_ms=remaining_ms + v2.DECISION_GUARD_MS))
                    next_plan = model._last_next_turn_plan
                except v2.LLMSelectionError as error:
                    status = error.code
                else:
                    status = "completed" if monotonic() <= deadline else "late"
        record = {
            **identity, "role": role, "model": config["model"], "reasoning_effort": config["reasoning_effort"],
            "status": status, "elapsed_ms": round((monotonic() - start) * 1_000, 1),
            "timeout_ms": max(0, remaining_ms),
            "plan": [{"candidate_id": step.candidate_id, "action": step.action} for step in result.steps] if result else None,
            "reason": result.reason if result else None,
            "trim_reasons": result.metadata.get("trim_reasons") if result else None,
        }
        lab_logging.info(sp.DUAL_LLM_POLICY, "model finished", **record)
        if directory is not None:
            self._write(directory / f"{role}.json", record)
        return _Attempt(status, result if status == "completed" else None, next_plan if status == "completed" else None)

    def observe_plan_report(self, contract_id: str, request_id: str, *, confirmed: bool) -> None:
        self._general.observe_plan_report(contract_id, request_id, confirmed=confirmed)
        self._arena.observe_plan_report(contract_id, request_id, confirmed=confirmed)

    @staticmethod
    def _write(path, record):
        try:
            private_store.write(path, record)
        except (OSError, p.DecisionError) as error:
            lab_logging.warning(sp.DUAL_LLM_POLICY, "failed to persist decision diagnostic",
                                path=str(path), error_type=type(error).__name__, detail=str(error))

    def _submit(self, role, branch, request, inp, start, deadline, directory, identity) -> Future[_Attempt] | None:
        slot = self._slots[role]
        if not slot.acquire(blocking=False):
            return None
        try:
            future = self._pool.submit(self._attempt, role, branch, request, inp, start, deadline, directory, identity)
        except RuntimeError:
            slot.release()
            raise
        def finish(done):
            slot.release()
            if not done.cancelled() and (error := done.exception()) is not None:
                lab_logging.warning(sp.DUAL_LLM_POLICY, "model worker failed", **identity, role=role,
                                    error_type=type(error).__name__, detail=str(error))

        future.add_done_callback(finish)
        return future

    @staticmethod
    def _await(future: Future[_Attempt] | None, deadline: float) -> _Attempt:
        if future is None:
            return _Attempt("previous_request_pending")
        try:
            return future.result(timeout=max(0.0, deadline - monotonic()))
        except FutureTimeout:
            if future.done():
                return future.result()
            return _Attempt("deadline_exceeded")

    def decide(self, inp: sp.PolicyInput) -> sp.PolicyDecision:
        start = monotonic()
        is_arena = inp.context["mode"] == "arena"
        profile = self._arena if is_arena else self._general
        if len(inp.legal_actions) <= 1 or inp.state["kind"] != "traditional":
            return profile.decide(inp)
        branch = _ArenaModel if is_arena else _GeneralModel
        identity = {"decision_context_id": inp.context["decision_context_id"],
                    "request_id": inp.request_id, "decision_seq": inp.decision_seq}
        tag = f"dual:{inp.state['observation']['phase']}"
        budget = min(self.options["timeout_ms"], inp.decision_budget_ms - v2.DECISION_GUARD_MS)
        remaining = inp.state["observation"].get("remaining_time_ms")
        if type(remaining) is int:
            budget = min(budget, remaining - v2.DECISION_GUARD_MS)
        deadline = start + budget / 1_000
        directory = None
        if self.diagnostics_dir is not None:
            # Hash request identity so caller-controlled IDs never become directory paths.
            request_key = hashlib.sha256(p.canonical(identity)).hexdigest()[:16]
            directory = private_store.private_directory(self.diagnostics_dir / f"dual-{request_key}")

        attempts = dict.fromkeys(self.models, "not_started")
        selected = "fallback"
        decision = None
        winning_plan: str | None = None
        if (deadline - monotonic()) * 1_000 < v2.MIN_CALL_BUDGET_MS:
            selection_reason = "budget_exhausted"
        else:
            try:
                request = profile._build_request(inp, list(inp.legal_actions))
            except p.DecisionError as error:
                selection_reason = error.code
            else:
                args = (branch, request, inp, start, deadline, directory, identity)
                futures = {role: self._submit(role, *args) for role in self.models}
                slow = self._await(futures["slow"], deadline)
                attempts["slow"] = slow.status
                if slow.decision is not None:
                    selected, selection_reason, decision, winning_plan = "slow", "preferred_valid", slow.decision, slow.next_turn_plan
                    fast_future = futures["fast"]
                    if fast_future is None:
                        attempts["fast"] = "previous_request_pending"
                    elif not fast_future.done():
                        attempts["fast"] = "pending_at_selection"
                    else:
                        attempts["fast"] = "worker_failed" if fast_future.exception() else fast_future.result().status
                else:
                    fast = self._await(futures["fast"], deadline)
                    attempts["fast"] = fast.status
                    selection_reason = f"slow={slow.status};fast={fast.status}"
                    if fast.decision is not None:
                        selected, decision, winning_plan = "fast", fast.decision, fast.next_turn_plan
        if decision is None:
            decision = profile._fallback(inp, tag=tag, failure=selection_reason)
            if profile._memory is not None:
                profile._memory.consume_if_advanced(inp)
        else:
            profile._remember_model_decision(inp, decision, decision.reason, winning_plan)
        arbitration = {"selected": selected, "selection_reason": selection_reason,
                       "effective_timeout_ms": max(0, budget), "branches": attempts}
        record = {**identity, **arbitration}
        lab_logging.info(sp.DUAL_LLM_POLICY, "decision selected", **record)
        if directory is not None:
            self._write(directory / "selection.json", record)
        return replace(decision, metadata={**decision.metadata, "dual_model": arbitration})
