"""Deck-agnostic compact player-view LLM input contract (v2) and orthogonal client.

Evolves compact_player_view_v1 with two pure protocol/client hard fixes:
1. Complete public history event/field closure (overload, fatigue, card_id transforms,
   silenced, controller, charges, nullable health, choice_opened, controller_resumed).
2. Orthogonal reasoning_effort and max_output_tokens configuration, explicit
   incomplete-response detection, and a 1600ms end-to-end dispatch/fallback budget guard.
"""

from __future__ import annotations

import json
from pathlib import Path
import socket
import time
from typing import Any

from .. import decision_protocol_v1 as p, lab_logging, policy_api as sp, private_store
from . import compact_player_view_v1 as v1
from . import llm_contract


INPUT_SCHEMA = "compact_player_view_v2"
DEFAULT_ENDPOINT = v1.DEFAULT_ENDPOINT
DEFAULT_CHAT_ENDPOINT = "http://127.0.0.1:5001/v1/chat/completions"
DEFAULT_MODEL = v1.DEFAULT_MODEL
DEFAULT_TIMEOUT_MS = 15_000
MAX_TIMEOUT_MS = 25_000
MIN_CALL_BUDGET_MS = v1.MIN_CALL_BUDGET_MS
DECISION_GUARD_MS = 1600
MAX_INPUT_BYTES = v1.MAX_INPUT_BYTES
DEFAULT_MAX_OUTPUT_TOKENS = 1024
MAX_OUTPUT_TOKENS_LIMIT = 32768
SYSTEM_PROMPT = v1.SYSTEM_PROMPT


SCHEMA_TOOL_NAME = "hearthstone_compact_pick"

_CHAT_ONLY_MODEL_PREFIXES = (
    "gemini-",
    "claude-",
    "gpt-4o",
    "gpt-4.1",
    "gpt-4-",
    "gpt-3.5",
)
_NO_NONE_EFFORT_MODEL_PREFIXES = (
    "gemini-",
    "o1",
    "o3",
    "o4-",
    "grok-",
)
_HIGH_CAPPED_EFFORT_MODEL_PREFIXES = (
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "o3-mini",
    "o4-mini",
)


def default_endpoint_for_model(model: str) -> str:
    if isinstance(model, str) and model.lower().startswith(_CHAT_ONLY_MODEL_PREFIXES):
        return DEFAULT_CHAT_ENDPOINT
    return DEFAULT_ENDPOINT


def default_reasoning_effort_for_model(model: str | None) -> str:
    if isinstance(model, str) and model.lower().startswith(_NO_NONE_EFFORT_MODEL_PREFIXES):
        return "low"
    return "none"


def validate_reasoning_effort_for_model(model: str, effort: str) -> None:
    p.require(
        effort in sp.LLM_REASONING_EFFORTS,
        "INVALID_REQUEST",
        f"reasoning_effort must be one of {sp.LLM_REASONING_EFFORTS}.",
    )
    lower = model.lower() if isinstance(model, str) else ""
    if lower.startswith(_NO_NONE_EFFORT_MODEL_PREFIXES) and effort == "none":
        raise p.DecisionError(
            "INVALID_REQUEST",
            f"Model {model!r} does not support reasoning_effort='none'; use 'low' or higher.",
        )
    if lower.startswith(_HIGH_CAPPED_EFFORT_MODEL_PREFIXES) and effort in ("xhigh", "max"):
        raise p.DecisionError(
            "INVALID_REQUEST",
            f"Model {model!r} supports reasoning_effort in ('low', 'medium', 'high'), got {effort!r}.",
        )


def _strip_single_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped

Transport = v1.Transport
EvidenceProvider = v1.EvidenceProvider
LLMSelectionError = v1.LLMSelectionError
CompactRequest = v1.CompactRequest
compact_action = v1.compact_action


def _semantic_change_v2(
    event: dict[str, Any],
    change: dict[str, Any],
    entities: dict[int, dict[str, Any]],
    cards: v1._CardRegistry,
) -> dict[str, Any] | None:
    field = change["field"]
    if field in ("position", "cost", "cost_currency", "exhausted", "attacks_remaining", "turn"):
        return None
    entity_id = change.get("entity_id")
    before, after = change.get("before"), change.get("after")
    base: dict[str, Any] = {"side": event.get("actor")}
    if type(entity_id) is int and entity_id in entities:
        base["entity"] = entity_id
        base["card"] = cards.entity(entities[entity_id])
    if field == "health":
        if type(before) is int and type(after) is int:
            return {**base, "event": "damage" if after < before else "heal", "amount": abs(after - before)}
        return {**base, "event": "health_change", "before": before, "after": after}
    if field in ("armor", "attack", "durability", "max_health", "charges", "silenced", "dormant", "controller"):
        return {**base, "event": f"{field}_change", "before": before, "after": after}
    if field == "zone":
        return {**base, "event": "zone_change", "from": before, "to": after}
    if field == "card_id":
        row: dict[str, Any] = {**base, "event": "card_change"}
        if isinstance(before, str) and before in cards.catalog:
            row["from_card"] = cards.static(before)
        elif before is not None:
            row["from_card_unknown"] = True
        if isinstance(after, str) and after in cards.catalog:
            row["to_card"] = cards.static(after)
        elif after is not None:
            row["to_card_unknown"] = True
        return row
    for side in ("self", "opponent"):
        prefix = side + "_"
        if field.startswith(prefix):
            metric = field[len(prefix):]
            if metric in (
                "deck_count",
                "hand_count",
                "secret_count",
                "fatigue",
                "mana_available",
                "mana_max",
                "mana_used",
                "temporary_mana",
                "overload_locked",
                "overload_next_turn",
            ):
                return {
                    "side": side,
                    "event": "resource_change",
                    "resource": metric,
                    "before": before,
                    "after": after,
                }
    raise p.DecisionError(
        "strategy_state_incomplete",
        f"Compact LLM v2 cannot safely compress public history field {field!r}.",
    )


def _history_event_rows_v2(
    event: dict[str, Any],
    entities: dict[int, dict[str, Any]],
    cards: v1._CardRegistry,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    card_ids = list(event.get("card_ids") or [])
    current_entity_ids = [
        entity_id for entity_id in event.get("entity_ids") or [] if entity_id in entities
    ]

    def attach_cards(row: dict[str, Any]) -> dict[str, Any]:
        if any(row.get(key) is not None for key in ("card", "cards", "from_card", "to_card")):
            return row
        card_refs = [cards.static(card_id) for card_id in card_ids]
        if len(card_refs) == 1:
            row["card"] = card_refs[0]
        elif card_refs:
            row["cards"] = card_refs
        return row

    if event.get("action") is not None:
        action = v1.compact_action(event["action"])
        row: dict[str, Any] = {
            "side": event.get("actor"),
            "event": "action",
            "action": action,
        }
        if len(current_entity_ids) == 1:
            row["entity"] = current_entity_ids[0]
        rows.append(v1._without_none(attach_cards(row)))
    kind = event.get("kind")
    if kind == "turn_started":
        rows.append(v1._without_none({"side": event.get("actor"), "event": "turn_start"}))
    elif kind == "entity_revealed":
        row = {"side": event.get("actor"), "event": "reveal"}
        if len(current_entity_ids) == 1:
            row["entity"] = current_entity_ids[0]
        zone_change = next(
            (change for change in event.get("changes") or [] if change.get("field") == "zone"),
            None,
        )
        if zone_change is not None:
            row["zone"] = zone_change.get("after")
        rows.append(v1._without_none(attach_cards(row)))
    elif kind == "public_change":
        for change in event.get("changes") or []:
            row = _semantic_change_v2(event, change, entities, cards)
            if row is not None:
                rows.append(v1._without_none(attach_cards(row)))
    elif kind == "choice_opened":
        rows.append(v1._without_none(attach_cards({"side": event.get("actor"), "event": "choice_opened"})))
    elif kind == "controller_resumed":
        rows.append(v1._without_none({"side": event.get("actor"), "event": "controller_resumed"}))
    else:
        p.require(
            event.get("action") is not None,
            "strategy_state_incomplete",
            f"Compact LLM v2 cannot safely compress history event {kind!r}.",
        )
    return rows


def _collect_card_refs_v2(value: Any) -> set[str]:
    refs: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("card", "from_card", "to_card") and isinstance(item, str):
                refs.add(item)
            elif key == "cards" and isinstance(item, list):
                refs.update(card for card in item if isinstance(card, str))
            else:
                refs.update(_collect_card_refs_v2(item))
    elif isinstance(value, list):
        for item in value:
            refs.update(_collect_card_refs_v2(item))
    return refs


_REWIND_CHOICE_CARD_IDS = frozenset({"TIME_000ta", "TIME_000tb"})


def _annotate_rewind_choice(policy_input: sp.PolicyInput, value: dict[str, Any]) -> None:
    """Attach zero-cost Rewind metadata, source card ref, and current roll result on Rewind choices."""
    choice = value.get("choice")
    if not isinstance(choice, dict):
        return
    obs = policy_input.state.get("observation") or {}
    obs_choice = obs.get("choice") or {}
    cand_ids = obs_choice.get("candidate_entity_ids") or []
    ent_by_id = {row["entity_id"]: row for row in obs.get("entities") or []}
    cand_card_ids = {ent_by_id.get(eid, {}).get("card_id") for eid in cand_ids}
    if not (cand_card_ids & _REWIND_CHOICE_CARD_IDS):
        return

    choice["rewind_cost"] = 0
    cards = value.get("cards") or {}
    current_turn = (value.get("history") or {}).get("current_turn") or []

    source_ref: str | None = None
    source_idx: int = -1
    for idx in range(len(current_turn) - 1, -1, -1):
        ev = current_turn[idx]
        if not isinstance(ev, dict) or ev.get("side") != "self":
            continue
        cref = ev.get("card")
        if not isinstance(cref, str) or cref not in cards:
            continue
        cdef = cards[cref]
        cname = str(cdef.get("name") or "")
        ctext = str(cdef.get("text") or "")
        if cname in ("维持时间线", "回溯时间线", "Keep Timeline", "Rewind Timeline"):
            continue
        if "回溯" in ctext or "Rewind" in ctext:
            source_ref = cref
            source_idx = idx
            break
    if source_ref is not None:
        choice["rewind_source_card"] = source_ref

    self_hand = set(((value.get("state") or {}).get("me") or {}).get("hand") or [])
    rolled_eids: list[int] = []
    start_idx = source_idx + 1 if source_idx >= 0 else 0
    for ev in current_turn[start_idx:]:
        if (
            isinstance(ev, dict)
            and ev.get("side") == "self"
            and ev.get("event") == "zone_change"
            and ev.get("from") == "choice"
            and ev.get("to") == "hand"
            and isinstance(ev.get("entity"), int)
            and ev["entity"] in self_hand
            and ev["entity"] not in rolled_eids
        ):
            rolled_eids.append(ev["entity"])
    if rolled_eids:
        choice["rewind_current_result"] = rolled_eids


def build_compact_request(
    policy_input: sp.PolicyInput,
    candidates: list[dict[str, Any]],
    *,
    adapter_evidence: dict[str, Any] | None = None,
) -> CompactRequest:
    req = v1.build_compact_request(
        policy_input,
        candidates,
        adapter_evidence=adapter_evidence,
        event_rows_fn=_history_event_rows_v2,
        card_refs_fn=_collect_card_refs_v2,
        filter_missing_history_refs=True,
    )
    _annotate_rewind_choice(policy_input, req.value)
    if not lab_logging.should_skip_jsonschema():
        llm_contract.validate_input(req.value)
    input_bytes = len(p.canonical(req.value))
    p.require(input_bytes <= MAX_INPUT_BYTES, "PAYLOAD_TOO_LARGE", "Compact LLM v2 request exceeds input limit.")
    return CompactRequest(req.value, req.index_to_candidate_id, input_bytes)


class CompactResponsesClient(v1.CompactResponsesClient):
    """Orthogonal Responses API client supporting independent effort and token caps."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        system_prompt: str = SYSTEM_PROMPT,
        reasoning_effort: str = "none",
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        diagnostic_schema: str = "compact_player_view_v2_diagnostic",
        reason_max_length: int = 300,
        transport: Transport | None = None,
        diagnostics_dir: Path | None = None,
    ) -> None:
        super().__init__(
            endpoint,
            model,
            transport=transport,
            diagnostics_dir=diagnostics_dir,
        )
        p.require(
            isinstance(system_prompt, str) and bool(system_prompt),
            "INVALID_REQUEST",
            "system_prompt must be non-empty.",
        )
        p.require(
            reasoning_effort in sp.LLM_REASONING_EFFORTS,
            "INVALID_REQUEST",
            f"reasoning_effort must be one of {sp.LLM_REASONING_EFFORTS}.",
        )
        p.require(
            type(max_output_tokens) is int and 1 <= max_output_tokens <= MAX_OUTPUT_TOKENS_LIMIT,
            "INVALID_REQUEST",
            f"max_output_tokens must be in 1..{MAX_OUTPUT_TOKENS_LIMIT}.",
        )
        p.require(
            type(reason_max_length) is int and 1 <= reason_max_length <= 2000,
            "INVALID_REQUEST",
            "reason_max_length must be in 1..2000.",
        )
        self.system_prompt = system_prompt
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.diagnostic_schema = diagnostic_schema
        self.reason_max_length = reason_max_length

    def _write_diagnostic(
        self,
        *,
        policy_input: sp.PolicyInput,
        tag: str,
        timeout_ms: int,
        payload: dict[str, Any],
        response: dict[str, Any] | None,
        output_texts: list[Any],
        selection: Any,
        elapsed_ms: float,
        error: LLMSelectionError | None,
    ) -> None:
        if self.diagnostics_dir is None:
            return
        path = self.diagnostics_dir / (
            f"llm-call-{policy_input.decision_seq:06d}-{time.time_ns()}.json"
        )
        record = {
            "schema_version": self.diagnostic_schema,
            "status": "failed" if error is not None else "completed",
            "decision_seq": policy_input.decision_seq,
            "phase": policy_input.state["observation"].get("phase"),
            "uncertainty_tag": tag,
            "endpoint": self.endpoint,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "max_output_tokens": self.max_output_tokens,
            "timeout_ms": timeout_ms,
            "elapsed_ms": round(elapsed_ms, 1),
            "error": (
                {"code": error.code, "message": str(error)}
                if error is not None
                else None
            ),
            "transport": self._transport_diagnostics,
            "payload": payload,
            "response": response,
            "output_texts": output_texts,
            "parsed_selection": selection,
        }
        try:
            private_store.write(path, record)
        except Exception as diagnostic_error:
            lab_logging.warning(
                "compact_player_view_v2",
                "failed to persist LLM diagnostic",
                error_type=type(diagnostic_error).__name__,
                error_message=str(diagnostic_error),
                decision_seq=policy_input.decision_seq,
            )

    def select_compact(
        self,
        policy_input: sp.PolicyInput,
        request: CompactRequest,
        *,
        tag: str,
        timeout_ms: int,
    ) -> tuple[str, str, float]:
        is_chat = self.endpoint.rstrip("/").endswith("/chat/completions")
        user_json = json.dumps(
            request.value,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        schema_obj = llm_contract.output_schema(
            len(request.index_to_candidate_id), reason_max_length=self.reason_max_length,
        )
        if is_chat:
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_json},
                ],
                "max_completion_tokens": self.max_output_tokens,
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": SCHEMA_TOOL_NAME,
                        "description": "Select one legal action index from options.",
                        "parameters": schema_obj,
                    },
                }],
                "tool_choice": {"type": "function", "function": {"name": SCHEMA_TOOL_NAME}},
            }
            if self.reasoning_effort != "none":
                payload["reasoning_effort"] = self.reasoning_effort
        else:
            payload = {
                "model": self.model,
                "input": [
                    {
                        "role": "system",
                        "content": [{"type": "input_text", "text": self.system_prompt}],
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
                        "name": SCHEMA_TOOL_NAME,
                        "strict": True,
                        "schema": schema_obj,
                    },
                },
            }
        started = time.perf_counter()
        response: dict[str, Any] | None = None
        texts: list[Any] = []
        selection: Any = None
        failure: LLMSelectionError | None = None
        self._transport_diagnostics = {"kind": self.transport_kind}
        used_strict_tool_call = False
        try:
            response = self.transport(payload, timeout_ms / 1000.0)
            if not isinstance(response, dict):
                raise LLMSelectionError("invalid_envelope", "LLM response envelope must be an object.")
            if is_chat:
                choices = response.get("choices")
                if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                    raise LLMSelectionError("missing_output", "Chat completion choices must contain one object.")
                choice = choices[0]
                finish_reason = choice.get("finish_reason")
                if finish_reason == "length":
                    raise LLMSelectionError(
                        "incomplete_max_output_tokens",
                        "Chat completion was truncated at max_completion_tokens.",
                    )
                msg = choice.get("message")
                if not isinstance(msg, dict):
                    raise LLMSelectionError("missing_output", "Chat completion message must be an object.")
                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, list) and len(tool_calls) > 0:
                    if len(tool_calls) != 1 or not isinstance(tool_calls[0], dict):
                        raise LLMSelectionError("invalid_output", "Chat completion must return exactly one tool_call.")
                    fn = tool_calls[0].get("function")
                    if not isinstance(fn, dict) or fn.get("name") != SCHEMA_TOOL_NAME:
                        raise LLMSelectionError("invalid_output", "Chat completion tool_call name mismatch.")
                    args_text = fn.get("arguments")
                    if not isinstance(args_text, str):
                        raise LLMSelectionError("missing_output", "Chat completion tool_call arguments must be a JSON string.")
                    texts = [args_text]
                    used_strict_tool_call = True
                else:
                    content = msg.get("content")
                    if isinstance(content, str) and content.strip():
                        texts = [_strip_single_markdown_fence(content)]
                    else:
                        raise LLMSelectionError("missing_output", "Chat completion returned neither tool_calls nor content.")
            else:
                if response.get("status") == "incomplete":
                    inc = response.get("incomplete_details")
                    reason = inc.get("reason") if isinstance(inc, dict) else None
                    code = (
                        "incomplete_max_output_tokens"
                        if reason == "max_output_tokens"
                        else "incomplete_response"
                    )
                    raise LLMSelectionError(code, f"LLM response was incomplete ({reason or 'unknown'}).")
                raw_output = response.get("output")
                if not isinstance(raw_output, list):
                    raise LLMSelectionError("missing_output", "LLM response output must be a list.")
                texts = [
                    content.get("text")
                    for item in raw_output
                    if isinstance(item, dict) and isinstance(item.get("content"), list)
                    for content in item["content"]
                    if isinstance(content, dict) and content.get("type") == "output_text"
                ]
                if len(texts) != 1 or not isinstance(texts[0], str):
                    raise LLMSelectionError(
                        "missing_output",
                        "LLM response did not contain exactly one output_text.",
                    )
            try:
                selection = p.loads(texts[0].encode("utf-8"), 8 * 1024)
            except p.DecisionError as error:
                raise LLMSelectionError(
                    "invalid_output",
                    "LLM output was not valid bounded JSON.",
                ) from error
            if not isinstance(selection, dict):
                raise LLMSelectionError("invalid_output", "LLM output must be a JSON object.")
            allowed_keys_ok = (
                set(selection) in ({"pick"}, {"pick", "reason"})
                if (is_chat and not used_strict_tool_call)
                else set(selection) == {"pick", "reason"}
            )
            if not allowed_keys_ok:
                raise LLMSelectionError(
                    "invalid_output",
                    "LLM output fields did not match the fixed compact schema.",
                )
            pick = selection["pick"]
            reason = selection.get("reason", "")
            if type(pick) is not int or not isinstance(reason, str):
                raise LLMSelectionError("invalid_output", "LLM output field types were invalid.")
            if not 0 <= pick < len(request.index_to_candidate_id):
                raise LLMSelectionError(
                    "candidate_not_offered",
                    "LLM selected an index outside the offered set.",
                )
            return (
                request.index_to_candidate_id[pick],
                " ".join(reason.split())[:300],
                (time.perf_counter() - started) * 1000.0,
            )
        except LLMSelectionError as error:
            failure = error
            raise
        except (TimeoutError, socket.timeout) as error:
            failure = LLMSelectionError("timeout", "LLM request timed out.")
            raise failure from error
        except OSError as error:
            failure = LLMSelectionError("unavailable", "LLM endpoint is unavailable.")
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
