"""Shared single-path and dual-racing LLM clients orthogonal to concrete game policies."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import socket
from threading import BoundedSemaphore, local
import time
from time import monotonic
from typing import Any, Callable, Generic, TypeVar

from .. import decision_protocol_v1 as p, lab_logging, policy_api as sp, private_store
from . import compact_player_view_v2 as v2, llm_contract


MAX_PLAN_ACTIONS = 8
PLAN_SCHEMA_TOOL_NAME = "hearthstone_compact_plan"
DEFAULT_SLOW_GRACE_MS = 3_000
SelectionValue = TypeVar("SelectionValue", str, list[int])
UserPromptRenderer = Callable[[dict[str, Any]], str]


@dataclass(frozen=True)
class Selection(Generic[SelectionValue]):
    value: SelectionValue
    reason: str
    latency_ms: float
    next_turn_plan: str | None = None

    def as_tuple(self) -> tuple[SelectionValue, str, float]:
        return self.value, self.reason, self.latency_ms


class PlanResponsesClient(v2.CompactResponsesClient):
    """Dual-protocol (Responses + Chat Completions) client supporting single pick and multi-step picks[]."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        single_system_prompt: str,
        plan_system_prompt: str,
        reasoning_effort: str = "none",
        max_output_tokens: int = v2.DEFAULT_MAX_OUTPUT_TOKENS,
        diagnostic_schema: str = "compact_plan_llm_diagnostic_v1",
        reason_max_length: int = 300,
        transport: v2.Transport | None = None,
        diagnostics_dir: Path | None = None,
        next_turn_plan_max_length: int | None = None,
    ) -> None:
        super().__init__(
            endpoint,
            model,
            system_prompt=single_system_prompt,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            diagnostic_schema=diagnostic_schema,
            reason_max_length=reason_max_length,
            transport=transport,
            diagnostics_dir=diagnostics_dir,
        )
        p.require(
            isinstance(plan_system_prompt, str) and bool(plan_system_prompt),
            "INVALID_REQUEST",
            "plan_system_prompt must be non-empty.",
        )
        self.plan_system_prompt = plan_system_prompt
        self.next_turn_plan_max_length = next_turn_plan_max_length
        self.render_user_prompt: UserPromptRenderer | None = None

    def select_compact(
        self,
        policy_input: sp.PolicyInput,
        request: v2.CompactRequest,
        *,
        tag: str,
        timeout_ms: int,
    ) -> tuple[str, str, float]:
        return self.select_compact_result(policy_input, request, tag=tag, timeout_ms=timeout_ms).as_tuple()

    def select_compact_result(
        self,
        policy_input: sp.PolicyInput,
        request: v2.CompactRequest,
        *,
        tag: str,
        timeout_ms: int,
    ) -> Selection[str]:
        if self.next_turn_plan_max_length is None and self.render_user_prompt is None:
            if not lab_logging.should_skip_jsonschema():
                llm_contract.validate_input(request.value)
            return Selection(*super().select_compact(policy_input, request, tag=tag, timeout_ms=timeout_ms))
        result = self._select_actions(policy_input, request, tag=tag, timeout_ms=timeout_ms, max_picks=None)
        return Selection(request.index_to_candidate_id[result.value[0]], result.reason, result.latency_ms,
                         result.next_turn_plan)

    def select_compact_plan(
        self,
        policy_input: sp.PolicyInput,
        request: v2.CompactRequest,
        *,
        tag: str,
        timeout_ms: int,
        max_picks: int,
        validator: Callable[[list[int]], None] | None = None,
    ) -> tuple[list[int], str, float]:
        return self.select_compact_plan_result(
            policy_input, request, tag=tag, timeout_ms=timeout_ms, max_picks=max_picks, validator=validator,
        ).as_tuple()

    def select_compact_plan_result(
        self,
        policy_input: sp.PolicyInput,
        request: v2.CompactRequest,
        *,
        tag: str,
        timeout_ms: int,
        max_picks: int,
        validator: Callable[[list[int]], None] | None = None,
    ) -> Selection[list[int]]:
        p.require(
            type(max_picks) is int and 1 <= max_picks <= MAX_PLAN_ACTIONS,
            "INVALID_REQUEST",
            f"max_picks must be in 1..{MAX_PLAN_ACTIONS}.",
        )
        return self._select_actions(
            policy_input, request, tag=tag, timeout_ms=timeout_ms, max_picks=max_picks, validator=validator,
        )

    def _select_actions(
        self,
        policy_input: sp.PolicyInput,
        request: v2.CompactRequest,
        *,
        tag: str,
        timeout_ms: int,
        max_picks: int | None,
        validator: Callable[[list[int]], None] | None = None,
    ) -> Selection[list[int]]:
        if not lab_logging.should_skip_jsonschema():
            llm_contract.validate_input(request.value)
        is_chat = self.endpoint.rstrip("/").endswith("/chat/completions")
        user_text = (
            self.render_user_prompt(request.value) if self.render_user_prompt is not None
            else json.dumps(request.value, ensure_ascii=False, separators=(",", ":"))
        )
        multi = max_picks is not None
        pick_key = "picks" if multi else "pick"
        tool_name = PLAN_SCHEMA_TOOL_NAME if multi else v2.SCHEMA_TOOL_NAME
        system_prompt = self.plan_system_prompt if multi else self.system_prompt
        plan_limit = self.next_turn_plan_max_length
        schema_obj = llm_contract.output_schema(
            len(request.index_to_candidate_id), max_picks=max_picks, reason_max_length=self.reason_max_length,
            next_turn_plan_max_length=plan_limit,
        )
        if is_chat:
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_text},
                ],
                "max_completion_tokens": self.max_output_tokens,
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "description": ("Select an ordered sequence of 1..N legal action indices from options."
                                        if multi else "Select one legal action index from options."),
                        "parameters": schema_obj,
                    },
                }],
                "tool_choice": {"type": "function", "function": {"name": tool_name}},
            }
            if self.reasoning_effort != "none":
                payload["reasoning_effort"] = self.reasoning_effort
        else:
            payload = {
                "model": self.model,
                "input": [
                    {"role": "system", "content": [{"type": "input_text", "text": system_prompt}]},
                    {"role": "user", "content": [{"type": "input_text", "text": user_text}]},
                ],
                "reasoning": {"effort": self.reasoning_effort},
                "max_output_tokens": self.max_output_tokens,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": tool_name,
                        "strict": True,
                        "schema": schema_obj,
                    },
                },
            }
        started = time.perf_counter()
        response: dict[str, Any] | None = None
        texts: list[Any] = []
        selection: Any = None
        failure: v2.LLMSelectionError | None = None
        self._transport_diagnostics = {"kind": self.transport_kind}
        used_strict_tool_call = False
        try:
            response = self.transport(payload, timeout_ms / 1000.0)
            if not isinstance(response, dict):
                raise v2.LLMSelectionError("invalid_envelope", "LLM response envelope must be an object.")
            if is_chat:
                choices = response.get("choices")
                if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                    raise v2.LLMSelectionError("missing_output", "Chat completion choices must contain one object.")
                choice = choices[0]
                if choice.get("finish_reason") == "length":
                    raise v2.LLMSelectionError(
                        "incomplete_max_output_tokens",
                        "Chat completion was truncated at max_completion_tokens.",
                    )
                msg = choice.get("message")
                if not isinstance(msg, dict):
                    raise v2.LLMSelectionError("missing_output", "Chat completion message must be an object.")
                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, list) and len(tool_calls) > 0:
                    if len(tool_calls) != 1 or not isinstance(tool_calls[0], dict):
                        raise v2.LLMSelectionError("invalid_output", "Chat completion must return exactly one tool_call.")
                    fn = tool_calls[0].get("function")
                    if not isinstance(fn, dict) or fn.get("name") != tool_name:
                        raise v2.LLMSelectionError("invalid_output", "Chat completion tool_call name mismatch.")
                    args_text = fn.get("arguments")
                    if not isinstance(args_text, str):
                        raise v2.LLMSelectionError("missing_output", "Chat completion tool_call arguments must be a JSON string.")
                    texts = [args_text]
                    used_strict_tool_call = True
                else:
                    content = msg.get("content")
                    if isinstance(content, str) and content.strip():
                        texts = [v2._strip_single_markdown_fence(content)]
                    else:
                        raise v2.LLMSelectionError("missing_output", "Chat completion returned neither tool_calls nor content.")
            else:
                if response.get("status") == "incomplete":
                    inc = response.get("incomplete_details")
                    reason = inc.get("reason") if isinstance(inc, dict) else None
                    code = (
                        "incomplete_max_output_tokens"
                        if reason == "max_output_tokens"
                        else "incomplete_response"
                    )
                    raise v2.LLMSelectionError(code, f"LLM response was incomplete ({reason or 'unknown'}).")
                raw_output = response.get("output")
                if not isinstance(raw_output, list):
                    raise v2.LLMSelectionError("missing_output", "LLM response output must be a list.")
                texts = [
                    content.get("text")
                    for item in raw_output
                    if isinstance(item, dict) and isinstance(item.get("content"), list)
                    for content in item["content"]
                    if isinstance(content, dict) and content.get("type") == "output_text"
                ]
                if len(texts) != 1 or not isinstance(texts[0], str):
                    raise v2.LLMSelectionError("missing_output", "LLM response did not contain exactly one output_text.")
            try:
                selection = p.loads(texts[0].encode("utf-8"), 8 * 1024)
            except p.DecisionError as error:
                raise v2.LLMSelectionError("invalid_output", "LLM output was not valid bounded JSON.") from error
            if not isinstance(selection, dict):
                raise v2.LLMSelectionError("invalid_output", "LLM output must be a JSON object.")
            keys = set(selection)
            if plan_limit is not None:
                # Strict generation requests null explicitly; older replies may omit the field.
                keys.discard("next_turn_plan")
            allow_no_reason = is_chat and not used_strict_tool_call
            if keys != {pick_key, "reason"} and not (allow_no_reason and keys == {pick_key}):
                raise v2.LLMSelectionError(
                    "invalid_output",
                    "LLM output fields did not match the fixed action selection schema.",
                )
            picks = selection[pick_key] if multi else [selection[pick_key]]
            reason = selection.get("reason", "")
            if (
                not isinstance(picks, list)
                or not picks
                or not all(type(idx) is int for idx in picks)
                or not isinstance(reason, str)
            ):
                raise v2.LLMSelectionError("invalid_output", "LLM plan output field types were invalid.")
            if not 0 <= picks[0] < len(request.index_to_candidate_id):
                raise v2.LLMSelectionError(
                    "candidate_not_offered",
                    "LLM selected a first step index outside the offered set.",
                )
            advice = selection.get("next_turn_plan")
            if advice is not None and (not isinstance(advice, str) or plan_limit is None or len(advice) > plan_limit):
                raise v2.LLMSelectionError("invalid_output", "next_turn_plan must be null or a bounded string.")
            picks_out = list(picks[:max_picks])
            if validator is not None:
                validator(picks_out)
            return Selection(
                picks_out,
                " ".join(reason.split())[: self.reason_max_length],
                (time.perf_counter() - started) * 1000.0,
                (" ".join(advice.split()) or None) if advice is not None and len(picks_out) == len(picks) else None,
            )
        except v2.LLMSelectionError as error:
            failure = error
            raise
        except (TimeoutError, socket.timeout) as error:
            failure = v2.LLMSelectionError("timeout", "LLM request timed out.")
            raise failure from error
        except OSError as error:
            failure = v2.LLMSelectionError("unavailable", "LLM endpoint is unavailable.")
            raise failure from error
        finally:
            self._write_diagnostic(
                policy_input=policy_input,
                tag=tag,
                timeout_ms=timeout_ms,
                payload=payload,
                response=response,
                output_texts=texts,
                selection=selection,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                error=failure,
            )


class DualCompactPlanClient:
    """Concurrent slow-preferred / fast-backup client with slow grace window.

    Drop-in replacement for PlanResponsesClient so any policy gains dual-LLM racing
    without duplicating concurrency or arbitration logic.
    """

    def __init__(
        self,
        models: sp.DualModelConfig,
        *,
        single_system_prompt: str,
        plan_system_prompt: str,
        endpoint: str | None = None,
        max_output_tokens: int = v2.DEFAULT_MAX_OUTPUT_TOKENS,
        diagnostic_schema: str = "compact_plan_llm_diagnostic_v1",
        reason_max_length: int = 300,
        diagnostics_dir: Path | None = None,
        fast_transport: v2.Transport | None = None,
        slow_transport: v2.Transport | None = None,
        log_component: str = "dual_llm_client",
    ) -> None:
        v2.validate_reasoning_effort_for_model(models.fast_model, models.fast_reasoning_effort)
        v2.validate_reasoning_effort_for_model(models.slow_model, models.slow_reasoning_effort)
        p.require(
            models.slow_grace_ms is None
            or (type(models.slow_grace_ms) is int and 0 <= models.slow_grace_ms <= v2.MAX_TIMEOUT_MS),
            "INVALID_REQUEST",
            f"slow_grace_ms must be None or an integer in 0..{v2.MAX_TIMEOUT_MS}.",
        )
        self.dual_config = models
        self.slow_grace_ms = models.slow_grace_ms
        self.single_system_prompt = single_system_prompt
        self.plan_system_prompt = plan_system_prompt
        self.max_output_tokens = max_output_tokens
        self.diagnostic_schema = diagnostic_schema
        self.reason_max_length = reason_max_length
        self.next_turn_plan_max_length: int | None = None
        self.render_user_prompt: UserPromptRenderer | None = None
        self.diagnostics_dir = (
            private_store.private_directory(diagnostics_dir) if diagnostics_dir is not None else None
        )
        self.log_component = log_component
        self.roles: dict[str, dict[str, str]] = {
            "fast": {
                "model": models.fast_model,
                "reasoning_effort": models.fast_reasoning_effort,
                "endpoint": endpoint if endpoint is not None else v2.default_endpoint_for_model(models.fast_model),
            },
            "slow": {
                "model": models.slow_model,
                "reasoning_effort": models.slow_reasoning_effort,
                "endpoint": endpoint if endpoint is not None else v2.default_endpoint_for_model(models.slow_model),
            },
        }
        self._transports = {"fast": fast_transport, "slow": slow_transport}
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="dual-llm-client")
        self._slots = {role: BoundedSemaphore(2) for role in self.roles}
        self._tls = local()

    @property
    def last_arbitration(self) -> dict[str, Any] | None:
        return getattr(self._tls, "last_arbitration", None)

    def marker_config(self) -> dict[str, Any]:
        return {
            "fast": {
                "model": self.roles["fast"]["model"],
                "reasoning_effort": self.roles["fast"]["reasoning_effort"],
                "endpoint": self.roles["fast"]["endpoint"],
            },
            "slow": {
                "model": self.roles["slow"]["model"],
                "reasoning_effort": self.roles["slow"]["reasoning_effort"],
                "endpoint": self.roles["slow"]["endpoint"],
            },
            "slow_grace_ms": self.slow_grace_ms,
        }

    def _run_role(
        self,
        role: str,
        method: str,
        policy_input: sp.PolicyInput,
        request: v2.CompactRequest,
        *,
        tag: str,
        deadline: float,
        start: float,
        directory: Path | None,
        max_picks: int | None,
        validator: Callable[[Any], None] | None,
    ) -> tuple[str, Any]:
        cfg = self.roles[role]
        remaining_ms = int((deadline - monotonic()) * 1_000)
        if remaining_ms < v2.MIN_CALL_BUDGET_MS:
            return "budget_exhausted", None
        client = PlanResponsesClient(
            cfg["endpoint"],
            cfg["model"],
            single_system_prompt=self.single_system_prompt,
            plan_system_prompt=self.plan_system_prompt,
            reasoning_effort=cfg["reasoning_effort"],
            max_output_tokens=self.max_output_tokens,
            diagnostic_schema=self.diagnostic_schema,
            reason_max_length=self.reason_max_length,
            transport=self._transports[role],
            diagnostics_dir=(directory / role) if directory is not None else None,
            next_turn_plan_max_length=self.next_turn_plan_max_length,
        )
        client.render_user_prompt = self.render_user_prompt
        remaining_ms = int((deadline - monotonic()) * 1_000)
        if remaining_ms < v2.MIN_CALL_BUDGET_MS:
            return "budget_exhausted", None
        try:
            if method == "plan":
                assert max_picks is not None
                out = client.select_compact_plan_result(
                    policy_input, request, tag=f"{tag}:{role}", timeout_ms=remaining_ms, max_picks=max_picks,
                )
            else:
                out = client.select_compact_result(
                    policy_input, request, tag=f"{tag}:{role}", timeout_ms=remaining_ms,
                )
            if validator is not None:
                validator(out.value)
        except v2.LLMSelectionError as error:
            status, payload = error.code, None
        else:
            status = "completed" if monotonic() <= deadline else "late"
            payload = out if status == "completed" else None

        elapsed_ms = round((monotonic() - start) * 1_000, 1)
        record = {
            "request_id": policy_input.request_id,
            "decision_seq": policy_input.decision_seq,
            "role": role,
            "model": cfg["model"],
            "reasoning_effort": cfg["reasoning_effort"],
            "status": status,
            "elapsed_ms": elapsed_ms,
            "timeout_ms": max(0, remaining_ms),
        }
        lab_logging.info(self.log_component, "branch finished", **record)
        if directory is not None:
            self._write_diag(directory / f"{role}.json", record)
        return status, payload

    @staticmethod
    def _write_diag(path: Path, record: dict[str, Any]) -> None:
        try:
            private_store.write(path, record)
        except (OSError, p.DecisionError) as error:
            lab_logging.warning(
                "dual_llm_client", "failed to persist dual diagnostic",
                path=str(path), error_type=type(error).__name__, detail=str(error),
            )

    def _submit(self, role: str, fn: Callable[[], tuple[str, Any]]) -> Future[tuple[str, Any]] | None:
        slot = self._slots[role]
        if not slot.acquire(blocking=False):
            return None
        try:
            future = self._pool.submit(fn)
        except RuntimeError:
            slot.release()
            raise

        def finish(done: Future[tuple[str, Any]]) -> None:
            slot.release()
            if not done.cancelled() and (err := done.exception()) is not None:
                lab_logging.warning(
                    self.log_component, "branch worker failed",
                    role=role, error_type=type(err).__name__, detail=str(err),
                )

        future.add_done_callback(finish)
        return future

    @staticmethod
    def _consume(future: Future[tuple[str, Any]] | None) -> tuple[str, Any]:
        if future is None:
            return "previous_request_pending", None
        if not future.done():
            return "pending_at_selection", None
        if future.exception() is not None:
            return "worker_failed", None
        return future.result()

    def _race(
        self,
        method: str,
        policy_input: sp.PolicyInput,
        request: v2.CompactRequest,
        *,
        tag: str,
        timeout_ms: int,
        max_picks: int | None = None,
        validator: Callable[[Any], None] | None = None,
    ) -> Any:
        start = monotonic()
        deadline = start + timeout_ms / 1_000.0
        directory = None
        if self.diagnostics_dir is not None:
            ident = {"request_id": policy_input.request_id, "decision_seq": policy_input.decision_seq}
            req_key = hashlib.sha256(p.canonical(ident)).hexdigest()[:16]
            directory = private_store.private_directory(self.diagnostics_dir / f"dual-{req_key}")

        futures: dict[str, Future[tuple[str, Any]] | None] = {
            role: self._submit(
                role,
                lambda r=role: self._run_role(
                    r, method, policy_input, request,
                    tag=tag, deadline=deadline, start=start, directory=directory,
                    max_picks=max_picks, validator=validator,
                ),
            )
            for role in ("slow", "fast")
        }
        slow_f, fast_f = futures["slow"], futures["fast"]
        results: dict[str, tuple[str, Any]] = {}
        if slow_f is None:
            results["slow"] = ("previous_request_pending", None)
        if fast_f is None:
            results["fast"] = ("previous_request_pending", None)

        selected_role: str | None = None
        selection_reason = "budget_exhausted"

        pending = {f for f in (slow_f, fast_f) if f is not None}
        while pending and selected_role is None:
            rem = max(0.0, deadline - monotonic())
            if rem <= 0.0:
                break
            done, pending = wait(pending, timeout=rem, return_when=FIRST_COMPLETED)
            if not done:
                break
            if slow_f in done and "slow" not in results:
                results["slow"] = self._consume(slow_f)
            if fast_f in done and "fast" not in results:
                results["fast"] = self._consume(fast_f)

            # 1. Slow succeeded -> prefer slow immediately.
            if "slow" in results and results["slow"][1] is not None:
                selected_role, selection_reason = "slow", "preferred_valid"
                break

            # 2. Fast succeeded while slow is still running -> wait at most slow_grace_ms for slow.
            if "fast" in results and results["fast"][1] is not None and "slow" not in results and slow_f is not None:
                if self.slow_grace_ms is None:
                    grace_rem = max(0.0, deadline - monotonic())
                else:
                    grace_rem = min(max(0.0, deadline - monotonic()), self.slow_grace_ms / 1_000.0)
                if grace_rem > 0.0:
                    grace_done, pending = wait({slow_f}, timeout=grace_rem)
                    if slow_f in grace_done:
                        results["slow"] = self._consume(slow_f)
                        if results["slow"][1] is not None:
                            selected_role, selection_reason = "slow", "preferred_valid_within_grace"
                            break
                if "slow" not in results:
                    results["slow"] = ("grace_exceeded" if self.slow_grace_ms is not None else "deadline_exceeded", None)
                selected_role = "fast"
                selection_reason = f"slow={results['slow'][0]};fast=completed"
                break

            # 3. Slow already failed and fast succeeded -> take fast immediately.
            if "slow" in results and results["slow"][1] is None and "fast" in results and results["fast"][1] is not None:
                selected_role = "fast"
                selection_reason = f"slow={results['slow'][0]};fast=completed"
                break

        if "slow" not in results:
            results["slow"] = ("deadline_exceeded", None) if (slow_f is not None and not slow_f.done()) else self._consume(slow_f)
        if "fast" not in results:
            if selected_role == "slow":
                results["fast"] = self._consume(fast_f)
            else:
                results["fast"] = ("deadline_exceeded", None) if (fast_f is not None and not fast_f.done()) else self._consume(fast_f)

        if selected_role is None:
            if results["slow"][1] is not None:
                selected_role, selection_reason = "slow", "preferred_valid"
            elif results["fast"][1] is not None:
                selected_role, selection_reason = "fast", f"slow={results['slow'][0]};fast=completed"
            else:
                selection_reason = f"slow={results['slow'][0]};fast={results['fast'][0]}"

        arbitration = {
            "selected": selected_role or "fallback",
            "selection_reason": selection_reason,
            "slow_grace_ms": self.slow_grace_ms,
            "effective_timeout_ms": timeout_ms,
            "elapsed_ms": round((monotonic() - start) * 1_000, 1),
            "branches": {role: results[role][0] for role in ("fast", "slow")},
            "selected_model": self.roles[selected_role]["model"] if selected_role else None,
            "selected_reasoning_effort": self.roles[selected_role]["reasoning_effort"] if selected_role else None,
        }
        self._tls.last_arbitration = arbitration
        lab_logging.info(
            self.log_component, "dual decision selected",
            request_id=policy_input.request_id, decision_seq=policy_input.decision_seq, **arbitration,
        )
        if directory is not None:
            self._write_diag(directory / "selection.json", {
                "request_id": policy_input.request_id,
                "decision_seq": policy_input.decision_seq,
                **arbitration,
            })

        if selected_role is None:
            raise v2.LLMSelectionError("dual_failed", selection_reason)
        chosen = results[selected_role][1]
        # Replace branch elapsed_ms with end-to-end wall latency seen by caller.
        return replace(chosen, latency_ms=(monotonic() - start) * 1_000.0)

    def select_compact(
        self,
        policy_input: sp.PolicyInput,
        request: v2.CompactRequest,
        *,
        tag: str,
        timeout_ms: int,
    ) -> tuple[str, str, float]:
        return self.select_compact_result(policy_input, request, tag=tag, timeout_ms=timeout_ms).as_tuple()

    def select_compact_result(
        self,
        policy_input: sp.PolicyInput,
        request: v2.CompactRequest,
        *,
        tag: str,
        timeout_ms: int,
    ) -> Selection[str]:
        return self._race("single", policy_input, request, tag=tag, timeout_ms=timeout_ms)

    def select_compact_plan(
        self,
        policy_input: sp.PolicyInput,
        request: v2.CompactRequest,
        *,
        tag: str,
        timeout_ms: int,
        max_picks: int,
        validator: Callable[[list[int]], None] | None = None,
    ) -> tuple[list[int], str, float]:
        return self.select_compact_plan_result(
            policy_input, request, tag=tag, timeout_ms=timeout_ms, max_picks=max_picks, validator=validator,
        ).as_tuple()

    def select_compact_plan_result(
        self,
        policy_input: sp.PolicyInput,
        request: v2.CompactRequest,
        *,
        tag: str,
        timeout_ms: int,
        max_picks: int,
        validator: Callable[[list[int]], None] | None = None,
    ) -> Selection[list[int]]:
        return self._race(
            "plan", policy_input, request,
            tag=tag, timeout_ms=timeout_ms, max_picks=max_picks, validator=validator,
        )


def build_plan_client(
    *,
    single_system_prompt: str,
    plan_system_prompt: str,
    model: str = v2.DEFAULT_MODEL,
    reasoning_effort: str = "none",
    endpoint: str | None = None,
    max_output_tokens: int = v2.DEFAULT_MAX_OUTPUT_TOKENS,
    diagnostic_schema: str = "compact_plan_llm_diagnostic_v1",
    reason_max_length: int = 300,
    transport: v2.Transport | None = None,
    diagnostics_dir: Path | None = None,
    llm_dual: sp.DualModelConfig | None = None,
    fast_transport: v2.Transport | None = None,
    slow_transport: v2.Transport | None = None,
    log_component: str = "dual_llm_client",
) -> PlanResponsesClient | DualCompactPlanClient:
    """Create either a single-path PlanResponsesClient or a drop-in DualCompactPlanClient."""
    if llm_dual is not None:
        return DualCompactPlanClient(
            llm_dual,
            single_system_prompt=single_system_prompt,
            plan_system_prompt=plan_system_prompt,
            endpoint=endpoint,
            max_output_tokens=max_output_tokens,
            diagnostic_schema=diagnostic_schema,
            reason_max_length=reason_max_length,
            diagnostics_dir=diagnostics_dir,
            fast_transport=fast_transport,
            slow_transport=slow_transport,
            log_component=log_component,
        )
    resolved_endpoint = endpoint if endpoint is not None else v2.default_endpoint_for_model(model)
    return PlanResponsesClient(
        resolved_endpoint,
        model,
        single_system_prompt=single_system_prompt,
        plan_system_prompt=plan_system_prompt,
        reasoning_effort=reasoning_effort,
        max_output_tokens=max_output_tokens,
        diagnostic_schema=diagnostic_schema,
        reason_max_length=reason_max_length,
        transport=transport,
        diagnostics_dir=diagnostics_dir,
    )
