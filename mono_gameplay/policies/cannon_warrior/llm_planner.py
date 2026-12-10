"""Cannon Warrior multi-action planner LLM policy (v6) built on compact_player_view_v2."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import socket
import time
from typing import Any

from ... import decision_protocol_v1 as p, policy_api as sp, policy_deck_binding
from .. import compact_player_view_v2 as v2, llm_client, llm_contract
from . import beam, llm_tactical


VERSION = "cannon-warrior-pure-llm-v6-planner"
POLICY_NAME = "warrior_llm_v6"
ROUTE = "pure_llm_v6_planner"
GUIDANCE_ID = llm_tactical.GUIDANCE_ID
INPUT_SCHEMA = v2.INPUT_SCHEMA
DEFAULT_TIMEOUT_MS = v2.DEFAULT_TIMEOUT_MS
MAX_PLAN_ACTIONS = 8
PLAN_SCHEMA_TOOL_NAME = "hearthstone_compact_plan"

_SINGLE_STEP_PHRASE = (
    "每次只返回单步动作，非end_turn动作执行后会重新观察当前回合，不会跳过回合末火炮手开火。"
)
_MULTI_STEP_PHRASE = (
    "在main_action阶段可返回有序多步确定性计划picks（1..max_actions步，均选自当前options）；"
    "若动作会抽牌、发现/触发choice、召唤需立即行动的新随从或产生改变后续目标的随机结果，请在该动作处停止计划以便重新观察；"
    "禁止在多步计划中打包end_turn（仅在确认本回合不再行动时单独返回[end_turn]）；"
    "非end_turn计划执行完或中断后都会重新观察当前回合，不会跳过回合末火炮手开火。"
)
_PLAN_BASE_SYSTEM = v2.SYSTEM_PROMPT.replace(
    "只返回pick=option.index。",
    "在main_action阶段返回有序picks=[option.index, ...]（1..max_actions步），不得把end_turn放进多步计划中。",
)
_PLAN_GUIDANCE = llm_tactical._GUIDANCE.replace(_SINGLE_STEP_PHRASE, _MULTI_STEP_PHRASE)

SINGLE_SYSTEM_PROMPT = llm_tactical.SYSTEM_PROMPT
PLAN_SYSTEM_PROMPT = f"{_PLAN_GUIDANCE}\n\n{_PLAN_BASE_SYSTEM}"
PLAN_SYSTEM_PROMPT_SHA256 = hashlib.sha256(PLAN_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
PLAN_SYSTEM_PROMPT_BYTES = len(PLAN_SYSTEM_PROMPT.encode("utf-8"))

_HAND_PLAY_KINDS = frozenset({
    "play_minion",
    "play_location",
    "play_weapon",
    "play_hero",
    "cast_spell",
    "trade",
    "forge",
})
_STOP_AFTER_KINDS = frozenset({"play_hero", "trade", "forge"})
_NON_MAIN_TAIL_KINDS = frozenset({
    "mulligan",
    "choose",
    "select_entities",
    "select_target",
    "select_option",
    "confirm",
    "cancel",
})


class CompactPlanResponsesClient(v2.CompactResponsesClient):
    """Dual-protocol (Responses + Chat Completions) client supporting single pick and multi-step picks[]."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        single_system_prompt: str = SINGLE_SYSTEM_PROMPT,
        plan_system_prompt: str = PLAN_SYSTEM_PROMPT,
        reasoning_effort: str = "none",
        max_output_tokens: int = v2.DEFAULT_MAX_OUTPUT_TOKENS,
        diagnostic_schema: str = "warrior_planner_llm_diagnostic_v1",
        transport: v2.Transport | None = None,
        diagnostics_dir: Path | None = None,
    ) -> None:
        super().__init__(
            endpoint,
            model,
            system_prompt=single_system_prompt,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            diagnostic_schema=diagnostic_schema,
            transport=transport,
            diagnostics_dir=diagnostics_dir,
        )
        p.require(
            isinstance(plan_system_prompt, str) and bool(plan_system_prompt),
            "INVALID_REQUEST",
            "plan_system_prompt must be non-empty.",
        )
        self.plan_system_prompt = plan_system_prompt

    def select_compact_plan(
        self,
        policy_input: sp.PolicyInput,
        request: v2.CompactRequest,
        *,
        tag: str,
        timeout_ms: int,
        max_picks: int,
    ) -> tuple[list[int], str, float]:
        p.require(
            type(max_picks) is int and 1 <= max_picks <= MAX_PLAN_ACTIONS,
            "INVALID_REQUEST",
            f"max_picks must be in 1..{MAX_PLAN_ACTIONS}.",
        )
        is_chat = self.endpoint.rstrip("/").endswith("/chat/completions")
        user_json = json.dumps(
            request.value,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        schema_obj = llm_contract.output_schema(
            len(request.index_to_candidate_id), max_picks=max_picks, reason_max_length=300,
        )
        if is_chat:
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": self.plan_system_prompt},
                    {"role": "user", "content": user_json},
                ],
                "max_completion_tokens": self.max_output_tokens,
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": PLAN_SCHEMA_TOOL_NAME,
                        "description": "Select an ordered sequence of 1..N legal action indices from options.",
                        "parameters": schema_obj,
                    },
                }],
                "tool_choice": {"type": "function", "function": {"name": PLAN_SCHEMA_TOOL_NAME}},
            }
            if self.reasoning_effort != "none":
                payload["reasoning_effort"] = self.reasoning_effort
        else:
            payload = {
                "model": self.model,
                "input": [
                    {
                        "role": "system",
                        "content": [{"type": "input_text", "text": self.plan_system_prompt}],
                    },
                    {
                        "role": "user",
                        "content": [{"type": "input_text", "text": user_json}],
                    },
                ],
                "reasoning": {"effort": self.reasoning_effort},
                "max_output_tokens": self.max_output_tokens,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": PLAN_SCHEMA_TOOL_NAME,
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
                    if not isinstance(fn, dict) or fn.get("name") != PLAN_SCHEMA_TOOL_NAME:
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
                    raise v2.LLMSelectionError(
                        "missing_output",
                        "LLM response did not contain exactly one output_text.",
                    )
            try:
                selection = p.loads(texts[0].encode("utf-8"), 8 * 1024)
            except p.DecisionError as error:
                raise v2.LLMSelectionError(
                    "invalid_output",
                    "LLM output was not valid bounded JSON.",
                ) from error
            if not isinstance(selection, dict):
                raise v2.LLMSelectionError("invalid_output", "LLM output must be a JSON object.")
            allowed_keys_ok = (
                set(selection) in ({"picks"}, {"picks", "reason"})
                if (is_chat and not used_strict_tool_call)
                else set(selection) == {"picks", "reason"}
            )
            if not allowed_keys_ok:
                raise v2.LLMSelectionError(
                    "invalid_output",
                    "LLM output fields did not match the fixed multi-action plan schema.",
                )
            picks = selection["picks"]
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
            return (
                list(picks[:max_picks]),
                " ".join(reason.split())[:300],
                (time.perf_counter() - started) * 1000.0,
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


def _validate_and_trim_plan(
    raw_picks: list[int],
    candidates: list[dict[str, Any]],
    observation: dict[str, Any],
    *,
    max_steps: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Deterministically gate & trim a multi-step plan to its longest valid prefix.

    Hard safety gates:
    - Never bundle end_turn into a multi-step plan (len(raw_picks) >= 2): strip/truncate
      before end_turn; a multi-step plan starting with end_turn is rejected.
    - Truncate before any invalid tail index, duplicate hand card, mana overshoot,
      attacks_remaining overshoot, duplicate hero_power/location activation, or board overflow.
    """
    trim_reasons: list[str] = []
    if not raw_picks:
        raise v2.LLMSelectionError("invalid_output", "Empty picks list.")

    is_multi = len(raw_picks) >= 2
    entities = {row["entity_id"]: row for row in observation["entities"]}
    self_player = observation["self"]
    mana_left = (self_player.get("resources") or {}).get("mana_available")
    board_slots_left = self_player["max_board_slots"] - len(self_player["board_entity_ids"])
    used_hand_ids: set[int] = set()
    used_hero_power_ids: set[int] = set()
    used_location_ids: set[int] = set()
    attacks_left: dict[int, int] = {}
    for eid, ent in entities.items():
        ar = (ent.get("attributes") or {}).get("attacks_remaining")
        if type(ar) is int:
            attacks_left[eid] = ar

    accepted: list[dict[str, Any]] = []
    for step_idx, option_idx in enumerate(raw_picks):
        if len(accepted) >= max_steps:
            trim_reasons.append("max_actions_cap")
            break
        if not 0 <= option_idx < len(candidates):
            if step_idx == 0:
                raise v2.LLMSelectionError("candidate_not_offered", "First step index out of range.")
            trim_reasons.append("invalid_tail_index")
            break
        cand = candidates[option_idx]
        action = cand["action"]
        kind = action["kind"]

        if kind == "end_turn":
            if is_multi:
                trim_reasons.append("stripped_end_turn")
                if step_idx == 0:
                    raise v2.LLMSelectionError(
                        "invalid_plan_end_turn_prefix",
                        "Multi-step plan cannot start with end_turn.",
                    )
                break
            accepted.append(cand)
            break

        if step_idx > 0 and kind in _NON_MAIN_TAIL_KINDS:
            trim_reasons.append("invalid_tail_kind")
            break

        src_id = action.get("source_entity_id")
        ent = entities.get(src_id) if type(src_id) is int else None

        if kind in _HAND_PLAY_KINDS:
            if type(src_id) is int and src_id in used_hand_ids:
                trim_reasons.append("duplicate_hand_card")
                break
            if action.get("payment") is None and ent is not None:
                attrs = ent.get("attributes") or {}
                cost = attrs.get("cost")
                currency = attrs.get("cost_currency")
                if currency == "mana" and type(cost) is int and type(mana_left) is int:
                    if step_idx > 0 and cost > mana_left:
                        trim_reasons.append("exceeded_mana")
                        break
                    mana_left -= cost
            if kind in ("play_minion", "play_location"):
                is_magnetic = ent is not None and "magnetic" in (ent.get("keywords") or ())
                if step_idx > 0 and board_slots_left <= 0 and not is_magnetic:
                    trim_reasons.append("board_full")
                    break
                if board_slots_left > 0:
                    board_slots_left -= 1
            if type(src_id) is int:
                used_hand_ids.add(src_id)
            accepted.append(cand)
            if kind in _STOP_AFTER_KINDS and step_idx < len(raw_picks) - 1:
                trim_reasons.append("stop_after_non_continuable_kind")
                break
            continue

        if kind == "hero_power":
            if type(src_id) is int and src_id in used_hero_power_ids:
                trim_reasons.append("duplicate_hero_power")
                break
            if action.get("payment") is None and ent is not None:
                attrs = ent.get("attributes") or {}
                cost = attrs.get("cost")
                currency = attrs.get("cost_currency")
                if currency == "mana" and type(cost) is int and type(mana_left) is int:
                    if step_idx > 0 and cost > mana_left:
                        trim_reasons.append("exceeded_mana")
                        break
                    mana_left -= cost
            if type(src_id) is int:
                used_hero_power_ids.add(src_id)
            accepted.append(cand)
            continue

        if kind == "activate_location":
            if type(src_id) is int and src_id in used_location_ids:
                trim_reasons.append("duplicate_location_activation")
                break
            if type(src_id) is int:
                used_location_ids.add(src_id)
            accepted.append(cand)
            continue

        if kind == "attack":
            if type(src_id) is int:
                rem = attacks_left.get(src_id)
                if type(rem) is int:
                    if step_idx > 0 and rem <= 0:
                        trim_reasons.append("exceeded_attacks_remaining")
                        break
                    attacks_left[src_id] = max(0, rem - 1)
                else:
                    attacks_left[src_id] = 0
            accepted.append(cand)
            continue

        accepted.append(cand)

    if not accepted:
        raise v2.LLMSelectionError("empty_plan_after_validation", "Plan had no valid steps after prevalidation.")
    return accepted, trim_reasons


class WarriorPlannerLLMPolicy(beam.WarriorBeamPolicy):
    """Cannon Warrior multi-action LLM policy (v6) on compact_player_view_v2 + static_v5."""

    def __init__(
        self,
        *,
        seed: int | None = None,
        endpoint: str | None = None,
        model: str = v2.DEFAULT_MODEL,
        reasoning_effort: str | None = None,
        max_output_tokens: int = v2.DEFAULT_MAX_OUTPUT_TOKENS,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        transport: v2.Transport | None = None,
        diagnostics_dir: Path | None = None,
        evidence_provider: v2.EvidenceProvider | None = None,
        llm_dual: sp.DualModelConfig | None = None,
        fast_transport: v2.Transport | None = None,
        slow_transport: v2.Transport | None = None,
    ) -> None:
        super().__init__(seed=seed)
        p.require(
            type(timeout_ms) is int and 100 <= timeout_ms <= v2.MAX_TIMEOUT_MS,
            "INVALID_REQUEST",
            f"timeout_ms must be in 100..{v2.MAX_TIMEOUT_MS}.",
        )
        p.require(
            type(max_output_tokens) is int and 1 <= max_output_tokens <= v2.MAX_OUTPUT_TOKENS_LIMIT,
            "INVALID_REQUEST",
            f"max_output_tokens must be in 1..{v2.MAX_OUTPUT_TOKENS_LIMIT}.",
        )
        if llm_dual is None:
            resolved_effort = (
                reasoning_effort
                if reasoning_effort is not None
                else v2.default_reasoning_effort_for_model(model)
            )
            v2.validate_reasoning_effort_for_model(model, resolved_effort)
            resolved_endpoint = endpoint if endpoint is not None else v2.default_endpoint_for_model(model)
        else:
            resolved_effort = llm_dual.slow_reasoning_effort
            model = llm_dual.slow_model
            resolved_endpoint = endpoint
        self.endpoint = resolved_endpoint
        self.model = model
        self.reasoning_effort = resolved_effort
        self.max_output_tokens = max_output_tokens
        self.timeout_ms = timeout_ms
        self.evidence_provider = evidence_provider
        self.llm_dual = llm_dual
        if llm_dual is not None:
            self.client = llm_client.build_plan_client(
                single_system_prompt=SINGLE_SYSTEM_PROMPT,
                plan_system_prompt=PLAN_SYSTEM_PROMPT,
                endpoint=endpoint,
                max_output_tokens=max_output_tokens,
                diagnostic_schema="warrior_planner_llm_diagnostic_v1",
                diagnostics_dir=diagnostics_dir,
                llm_dual=llm_dual,
                fast_transport=fast_transport,
                slow_transport=slow_transport,
                log_component=POLICY_NAME,
            )
        else:
            self.client = CompactPlanResponsesClient(
                resolved_endpoint,
                model,
                single_system_prompt=SINGLE_SYSTEM_PROMPT,
                plan_system_prompt=PLAN_SYSTEM_PROMPT,
                reasoning_effort=resolved_effort,
                max_output_tokens=max_output_tokens,
                diagnostic_schema="warrior_planner_llm_diagnostic_v1",
                transport=transport,
                diagnostics_dir=diagnostics_dir,
            )

    def descriptor(self) -> sp.PolicyDescriptor:
        digest = hashlib.sha256()
        digest.update(Path(beam.__file__).read_bytes())
        digest.update(Path(v2.v1.__file__).read_bytes())
        digest.update(Path(v2.__file__).read_bytes())
        digest.update(Path(llm_client.__file__).read_bytes())
        digest.update(Path(llm_tactical.__file__).read_bytes())
        digest.update(Path(__file__).read_bytes())
        digest.update(Path(policy_deck_binding.__file__).read_bytes())
        digest.update(Path(llm_contract.__file__).read_bytes())
        digest.update(bytes.fromhex(llm_contract.fingerprint()))
        config: dict[str, Any] = {
            "endpoint": self.endpoint,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "max_output_tokens": self.max_output_tokens,
            "timeout_ms": self.timeout_ms,
            "selector": "llm_compact_player_view_v2_multi_action_planner",
            "input_schema": INPUT_SCHEMA,
            "max_input_bytes": v2.MAX_INPUT_BYTES,
            "max_plan_actions": MAX_PLAN_ACTIONS,
            "system_prompt_sha256": PLAN_SYSTEM_PROMPT_SHA256,
            "system_prompt_bytes": PLAN_SYSTEM_PROMPT_BYTES,
            "guidance": GUIDANCE_ID,
            "evidence_source": (
                "injected" if self.evidence_provider is not None else "adapter_snapshot"
            ),
            "fallback": beam.VERSION,
        }
        if isinstance(self.client, llm_client.DualCompactPlanClient):
            config["dual_models"] = self.client.marker_config()
        if self.configured_seed is not None:
            config["seed"] = self.configured_seed
        return sp.PolicyDescriptor(
            name=POLICY_NAME,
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
                "fallback_from": ROUTE,
                "failure": failure,
                "model": self.model,
                "reasoning_effort": self.reasoning_effort,
                "max_output_tokens": self.max_output_tokens,
                "fallback": fallback.metadata,
            },
        )

    def decide(self, policy_input: sp.PolicyInput) -> sp.PolicyDecision:
        candidates = list(policy_input.legal_actions)
        if not candidates:
            return sp.PolicyDecision.stop(
                reason=f"{VERSION}: no legal candidates",
                metadata={
                    "generator_kind": "deterministic_rule",
                    "route": "no_candidates",
                    "model": self.model,
                    "reasoning_effort": self.reasoning_effort,
                    "max_output_tokens": self.max_output_tokens,
                },
            )
        state = policy_input.state
        phase = (
            state["observation"].get("phase")
            if state["kind"] == "traditional"
            else state.get("phase")
        )
        tag = f"{ROUTE}:{phase or 'unknown'}"
        if len(candidates) == 1:
            row = candidates[0]
            return sp.PolicyDecision.act(
                row["candidate_id"],
                reason=f"{VERSION}: deterministic_single({tag}) -> {row['action']['kind']}",
                metadata={
                    "generator_kind": "deterministic_rule",
                    "route": "unique_candidate",
                    "selected_action_kind": row["action"]["kind"],
                    "model": self.model,
                    "reasoning_effort": self.reasoning_effort,
                    "max_output_tokens": self.max_output_tokens,
                },
            )
        if state["kind"] != "traditional":
            return self._fallback(policy_input, tag=tag, failure="non_traditional")
        call_budget_ms = min(
            self.timeout_ms,
            policy_input.decision_budget_ms - v2.DECISION_GUARD_MS,
        )
        remaining = state["observation"].get("remaining_time_ms")
        if type(remaining) is int:
            call_budget_ms = min(call_budget_ms, remaining - v2.DECISION_GUARD_MS)
        if call_budget_ms < v2.MIN_CALL_BUDGET_MS:
            return self._fallback(
                policy_input,
                tag=tag,
                failure=f"budget_{max(0, call_budget_ms)}ms",
            )
        use_multi = phase == "main_action" and policy_input.max_actions >= 2
        dual_meta: dict[str, Any] | None = None
        try:
            evidence = self.evidence_provider(policy_input) if self.evidence_provider else None
            request = v2.build_compact_request(
                policy_input,
                candidates,
                adapter_evidence=evidence,
            )
            if use_multi:
                max_steps = min(policy_input.max_actions, MAX_PLAN_ACTIONS)
                if isinstance(self.client, llm_client.DualCompactPlanClient):
                    raw_picks, reason, latency_ms = self.client.select_compact_plan(
                        policy_input,
                        request,
                        tag=tag,
                        timeout_ms=call_budget_ms,
                        max_picks=max_steps,
                        validator=lambda picks: _validate_and_trim_plan(
                            picks, candidates, state["observation"], max_steps=max_steps,
                        ),
                    )
                else:
                    raw_picks, reason, latency_ms = self.client.select_compact_plan(
                        policy_input,
                        request,
                        tag=tag,
                        timeout_ms=call_budget_ms,
                        max_picks=max_steps,
                    )
                validated, trim_reasons = _validate_and_trim_plan(
                    raw_picks,
                    candidates,
                    state["observation"],
                    max_steps=max_steps,
                )
            else:
                candidate_id, reason, latency_ms = self.client.select_compact(
                    policy_input,
                    request,
                    tag=tag,
                    timeout_ms=call_budget_ms,
                )
                if isinstance(self.client, llm_client.DualCompactPlanClient):
                    dual_meta = self.client.last_arbitration
                meta = {
                    "generator_kind": "llm",
                    "route": "primary_compact_selection",
                    "plan_mode": "single_action",
                    "model": (dual_meta or {}).get("selected_model") or self.model,
                    "reasoning_effort": (dual_meta or {}).get("selected_reasoning_effort") or self.reasoning_effort,
                    "max_output_tokens": self.max_output_tokens,
                    "latency_ms": round(latency_ms, 1),
                    "input_schema": INPUT_SCHEMA,
                    "candidate_count": len(candidates),
                    "input_bytes": request.input_bytes,
                    "raw_pick_count": 1,
                    "planned_step_count": 1,
                    "trim_reasons": [],
                }
                if dual_meta is not None:
                    meta["dual_model"] = dual_meta
                return sp.PolicyDecision.act(
                    candidate_id,
                    reason=(
                        f"{VERSION}: llm({tag}) {latency_ms:.0f}ms "
                        f"-> {candidate_id}: {reason}"
                    ),
                    metadata=meta,
                )
        except v2.LLMSelectionError as error:
            decision = self._fallback(policy_input, tag=tag, failure=error.code)
            if isinstance(self.client, llm_client.DualCompactPlanClient) and self.client.last_arbitration is not None:
                return replace(decision, metadata={**decision.metadata, "dual_model": self.client.last_arbitration})
            return decision
        except p.DecisionError as error:
            return self._fallback(policy_input, tag=tag, failure=error.code)

        if isinstance(self.client, llm_client.DualCompactPlanClient):
            dual_meta = self.client.last_arbitration
        steps = tuple(
            sp.PolicyStep(
                candidate_id=row["candidate_id"] if idx == 0 else None,
                action=deepcopy(row["action"]),
            )
            for idx, row in enumerate(validated)
        )
        kinds_summary = "->".join(row["action"]["kind"] for row in validated)
        meta = {
            "generator_kind": "llm",
            "route": "primary_compact_plan",
            "plan_mode": "multi_action",
            "model": (dual_meta or {}).get("selected_model") or self.model,
            "reasoning_effort": (dual_meta or {}).get("selected_reasoning_effort") or self.reasoning_effort,
            "max_output_tokens": self.max_output_tokens,
            "latency_ms": round(latency_ms, 1),
            "input_schema": INPUT_SCHEMA,
            "candidate_count": len(candidates),
            "input_bytes": request.input_bytes,
            "raw_pick_count": len(raw_picks),
            "planned_step_count": len(steps),
            "trim_reasons": trim_reasons,
        }
        if dual_meta is not None:
            meta["dual_model"] = dual_meta
        return sp.PolicyDecision.act_plan(
            steps,
            reason=(
                f"{VERSION}: llm_plan({tag},{len(steps)}steps) {latency_ms:.0f}ms "
                f"-> {kinds_summary}: {reason}"
            ),
            metadata=meta,
        )
