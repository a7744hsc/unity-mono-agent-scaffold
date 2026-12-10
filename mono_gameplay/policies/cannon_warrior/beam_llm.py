"""Cannon Warrior Beam Search with bounded LLM selection for uncertain branches."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import socket
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

from ... import lab_logging, policy_api as sp, decision_protocol_v1 as p, private_store, policy_deck_binding
from . import beam

VERSION = "cannon-warrior-beam-llm-v4"
DEFAULT_ENDPOINT = "http://127.0.0.1:5001/v1/responses"
DEFAULT_MODEL = "gpt-5-mini"
DEFAULT_TIMEOUT_MS = 6000
MAX_OUTPUT_TOKENS = 350
MIN_CALL_BUDGET_MS = 250
DECISION_GUARD_MS = 500
MAX_RESPONSE_BYTES = 64 * 1024

Transport = Callable[[dict[str, Any], float], dict[str, Any]]


class LLMSelectionError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _trimmed_text(value: Any, limit: int = 480) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return value if len(value) <= limit else value[: limit - 1] + "…"


def _entity_summary(entity: dict[str, Any] | None, catalog: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if entity is None:
        return None
    attrs = entity.get("attributes") or {}
    card = catalog.get(entity.get("card_id", "")) or {}
    result = {
        "entity_id": entity.get("entity_id"),
        "card_id": entity.get("card_id"),
        "name": card.get("name"),
        "card_type": entity.get("card_type"),
        "controller": entity.get("controller"),
        "zone": entity.get("zone"),
        "position": entity.get("position"),
        "cost": attrs.get("cost"),
        "attack": attrs.get("attack"),
        "health": attrs.get("health"),
        "max_health": attrs.get("max_health"),
        "armor": attrs.get("armor"),
        "durability": attrs.get("durability"),
        "charges": attrs.get("charges"),
        "attacks_remaining": attrs.get("attacks_remaining"),
        "keywords": entity.get("keywords") or [],
        "tribes": entity.get("effective_tribes") or card.get("tribes") or [],
        "text": _trimmed_text(entity.get("effective_text") or card.get("text")),
    }
    return {key: value for key, value in result.items() if value is not None}


def _side_summary(
    observation: dict[str, Any],
    side: str,
    entities: dict[int, dict[str, Any]],
    catalog: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    player = observation[side]
    hero = _entity_summary(entities.get(player.get("hero_entity_id")), catalog)
    result: dict[str, Any] = {
        "hero": hero,
        "weapon": _entity_summary(entities.get(player.get("weapon_entity_id")), catalog),
        "board": [_entity_summary(entities.get(entity_id), catalog) for entity_id in player.get("board_entity_ids") or []],
        "secret_count": player.get("secret_count", len(player.get("secret_entity_ids") or [])),
        "deck_count": player.get("deck_count"),
    }
    if side == "self":
        result["resources"] = player.get("resources")
        result["hand"] = [
            _entity_summary(entities.get(entity_id), catalog)
            for entity_id in player.get("hand_entity_ids") or []
        ]
    else:
        result["hand_count"] = player.get("hand_count")
    return result


def build_model_input(
    policy_input: sp.PolicyInput,
    candidates: list[dict[str, Any]],
    *,
    tag: str,
    schema_version: str = "warrior_beam_llm_input_v1",
) -> dict[str, Any]:
    """Build a bounded player-view prompt; candidate IDs remain the only valid output domain."""
    state = policy_input.state
    observation = state["observation"]
    catalog = {row["card_id"]: row for row in state["card_catalog"].get("cards", [])}
    entities = {row["entity_id"]: row for row in observation.get("entities") or []}
    candidate_rows = []
    for row in candidates:
        action = row["action"]
        candidate_rows.append({
            "candidate_id": row["candidate_id"],
            "action": action,
            "source": _entity_summary(entities.get(action.get("source_entity_id")), catalog),
            "target": _entity_summary(entities.get(action.get("target_entity_id")), catalog),
            "selected_entities": [
                _entity_summary(entities.get(entity_id), catalog)
                for entity_id in action.get("entity_ids") or action.get("replace_entity_ids") or []
            ],
        })
    recent_events = list((policy_input.history or {}).get("events") or [])[-8:]
    return {
        "schema_version": schema_version,
        "task": "Select exactly one offered candidate for the current Hearthstone decision.",
        "decision": {
            "uncertainty_tag": tag,
            "decision_seq": policy_input.decision_seq,
            "phase": observation.get("phase"),
            "turn": observation.get("turn"),
            "remaining_time_ms": observation.get("remaining_time_ms"),
        },
        "self": _side_summary(observation, "self", entities, catalog),
        "opponent": _side_summary(observation, "opponent", entities, catalog),
        "choice": observation.get("choice"),
        "recent_public_events": recent_events,
        "candidates": candidate_rows,
        "constraints": [
            "Return one candidate_id exactly as offered.",
            "Never invent an action, target, card, hidden identity, or game fact.",
            "Prefer immediate lethal, then avoid immediate loss, then tempo and resource value.",
            "Treat missing information as unknown.",
        ],
    }


class ResponsesClient:
    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        transport: Transport | None = None,
        diagnostics_dir: Path | None = None,
    ) -> None:
        parsed = urllib.parse.urlsplit(endpoint)
        p.require(
            parsed.scheme == "http"
            and parsed.hostname in ("127.0.0.1", "localhost")
            and parsed.username is None
            and parsed.password is None
            and parsed.port is not None,
            "INVALID_REQUEST",
            "Warrior Beam LLM endpoint must be loopback HTTP.",
        )
        p.require(bool(model), "INVALID_REQUEST", "LLM model must be non-empty.")
        self.endpoint = endpoint
        self.model = model
        self.transport = transport or self._http_transport
        self.transport_kind = "custom" if transport is not None else "http"
        self.diagnostics_dir = (
            private_store.private_directory(diagnostics_dir)
            if diagnostics_dir is not None
            else None
        )
        self._transport_diagnostics: dict[str, Any] = {}

    def _http_transport(self, payload: dict[str, Any], timeout_seconds: float) -> dict[str, Any]:
        request = urllib.request.Request(
            self.endpoint,
            data=p.canonical(payload),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                body = response.read(MAX_RESPONSE_BYTES + 1)
                self._transport_diagnostics = {
                    "kind": "http",
                    "status": response.status,
                    "reason": response.reason,
                    "response_bytes": len(body),
                    "response_body": body.decode("utf-8", "replace"),
                }
        except (TimeoutError, socket.timeout) as error:
            self._transport_diagnostics = {"kind": "http", "error": "timeout"}
            raise LLMSelectionError("timeout", "LLM request timed out.") from error
        except urllib.error.HTTPError as error:
            error_body = error.read(4096)
            self._transport_diagnostics = {
                "kind": "http",
                "status": error.code,
                "reason": error.reason,
                "error_body": error_body.decode("utf-8", "replace"),
            }
            raise LLMSelectionError(f"http_{error.code}", "LLM endpoint rejected the request.") from error
        except urllib.error.URLError as error:
            if isinstance(error.reason, (TimeoutError, socket.timeout)):
                self._transport_diagnostics = {"kind": "http", "error": "timeout"}
                raise LLMSelectionError("timeout", "LLM request timed out.") from error
            self._transport_diagnostics = {
                "kind": "http",
                "error": "unavailable",
                "reason": str(error.reason),
            }
            raise LLMSelectionError("unavailable", "LLM endpoint is unavailable.") from error
        if len(body) > MAX_RESPONSE_BYTES:
            raise LLMSelectionError("response_too_large", "LLM response exceeded its byte limit.")
        try:
            value = json.loads(body.decode("utf-8"))
        except (UnicodeError, ValueError) as error:
            raise LLMSelectionError("invalid_json", "LLM response was not UTF-8 JSON.") from error
        if not isinstance(value, dict):
            raise LLMSelectionError("invalid_envelope", "LLM response envelope must be an object.")
        return value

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
            "schema_version": "warrior_beam_llm_diagnostic_v1",
            "status": "failed" if error is not None else "completed",
            "decision_seq": policy_input.decision_seq,
            "phase": policy_input.state["observation"].get("phase"),
            "uncertainty_tag": tag,
            "endpoint": self.endpoint,
            "model": self.model,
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
                "warrior_beam_llm",
                "failed to persist LLM diagnostic",
                error_type=type(diagnostic_error).__name__,
                error_message=str(diagnostic_error),
                decision_seq=policy_input.decision_seq,
            )

    def select(
        self,
        policy_input: sp.PolicyInput,
        candidates: list[dict[str, Any]],
        *,
        tag: str,
        timeout_ms: int,
        system_prompt: str | None = None,
        input_schema: str = "warrior_beam_llm_input_v1",
    ) -> tuple[str, str, float]:
        model_input = build_model_input(
            policy_input,
            candidates,
            tag=tag,
            schema_version=input_schema,
        )
        payload = {
            "model": self.model,
            "input": [
                {
                    "role": "system",
                    "content": [{
                        "type": "input_text",
                        "text": system_prompt or (
                            "You are the bounded uncertainty selector inside a Hearthstone policy. "
                            "The deterministic Beam Search already handled modeled actions. Choose only "
                            "among the supplied candidates using player-view facts. Do not infer hidden cards."
                        ),
                    }],
                },
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": json.dumps(model_input, ensure_ascii=False, separators=(",", ":"))}],
                },
            ],
            "reasoning": {"effort": "none"},
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "hearthstone_candidate",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "candidate_id": {"type": "string"},
                            "reason": {"type": "string", "maxLength": 300},
                        },
                        "required": ["candidate_id", "reason"],
                    },
                },
            },
        }
        started = time.perf_counter()
        response: dict[str, Any] | None = None
        texts: list[Any] = []
        selection: Any = None
        failure: LLMSelectionError | None = None
        self._transport_diagnostics = {"kind": self.transport_kind}
        try:
            response = self.transport(payload, timeout_ms / 1000.0)
            if not isinstance(response, dict):
                raise LLMSelectionError("invalid_envelope", "LLM response envelope must be an object.")
            texts = [
                content.get("text")
                for item in response.get("output") or []
                if isinstance(item, dict)
                for content in item.get("content") or []
                if isinstance(content, dict) and content.get("type") == "output_text"
            ]
            if len(texts) != 1 or not isinstance(texts[0], str):
                raise LLMSelectionError("missing_output", "LLM response did not contain exactly one output_text.")
            try:
                selection = p.loads(texts[0].encode("utf-8"), 8 * 1024)
            except p.DecisionError as error:
                raise LLMSelectionError("invalid_output", "LLM output was not valid bounded JSON.") from error
            if set(selection) != {"candidate_id", "reason"}:
                raise LLMSelectionError("invalid_output", "LLM output fields did not match the fixed schema.")
            candidate_id = selection["candidate_id"]
            reason = selection["reason"]
            if not isinstance(candidate_id, str) or not isinstance(reason, str):
                raise LLMSelectionError("invalid_output", "LLM output field types were invalid.")
            offered = {row["candidate_id"] for row in candidates}
            if candidate_id not in offered:
                raise LLMSelectionError("candidate_not_offered", "LLM selected a candidate outside the offered set.")
            return candidate_id, " ".join(reason.split())[:300], (time.perf_counter() - started) * 1000.0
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


class WarriorBeamLLMPolicy(beam.WarriorBeamPolicy):
    """Use Beam Search for modeled decisions and one bounded LLM call for uncertainty."""

    def __init__(
        self,
        *,
        seed: int | None = None,
        beam_width: int = 16,
        max_depth: int = 10,
        endpoint: str = DEFAULT_ENDPOINT,
        model: str = DEFAULT_MODEL,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        transport: Transport | None = None,
        diagnostics_dir: Path | None = None,
    ) -> None:
        super().__init__(seed=seed, beam_width=beam_width, max_depth=max_depth)
        p.require(type(timeout_ms) is int and 100 <= timeout_ms <= 10_000, "INVALID_REQUEST", "timeout_ms must be in 100..10000.")
        self.endpoint = endpoint
        self.model = model
        self.timeout_ms = timeout_ms
        self.client = ResponsesClient(
            endpoint,
            model,
            transport=transport,
            diagnostics_dir=diagnostics_dir,
        )

    def descriptor(self) -> sp.PolicyDescriptor:
        digest = hashlib.sha256()
        digest.update(Path(beam.__file__).read_bytes())
        digest.update(Path(__file__).read_bytes())
        digest.update(Path(policy_deck_binding.__file__).read_bytes())
        config: dict[str, Any] = {
            "beam_width": self.beam_width,
            "max_depth": self.max_depth,
            "endpoint": self.endpoint,
            "model": self.model,
            "timeout_ms": self.timeout_ms,
            "fallback": "seeded_random_single_shot",
        }
        if self.configured_seed is not None:
            config["seed"] = self.configured_seed
        return sp.PolicyDescriptor(
            name="warrior_beam_llm",
            version=VERSION,
            backend_kind="llm",
            artifact_sha256=digest.hexdigest(),
            config=policy_deck_binding.cannon_warrior_config(config),
        )

    def _seeded_fallback(
        self,
        policy_input: sp.PolicyInput,
        candidates: list[dict[str, Any]],
        *,
        tag: str,
        failure: str,
    ) -> sp.PolicyDecision:
        fallback = super()._random_fallback(policy_input, candidates, tag=tag)
        return replace(
            fallback,
            reason=f"{VERSION}: llm_fallback({tag},{failure}); {fallback.reason}",
            metadata={
                "generator_kind": "seeded_fallback",
                "route": tag,
                "fallback_from": "llm",
                "failure": failure,
                "fallback": fallback.metadata,
            },
        )

    def _random_fallback(
        self,
        policy_input: sp.PolicyInput,
        candidates: list[dict[str, Any]],
        *,
        tag: str,
    ) -> sp.PolicyDecision:
        non_pass = [row for row in candidates if row["action"]["kind"] != "end_turn"]
        pool = non_pass if non_pass else candidates
        if len(pool) == 1:
            return sp.PolicyDecision.act(
                pool[0]["candidate_id"],
                reason=f"{VERSION}: deterministic_single({tag}) -> {pool[0]['action']['kind']}",
                metadata={
                    "generator_kind": "deterministic_rule",
                    "route": "unique_candidate",
                    "uncertainty_tag": tag,
                    "selected_action_kind": pool[0]["action"]["kind"],
                },
            )
        if policy_input.state["kind"] != "traditional":
            return self._seeded_fallback(policy_input, pool, tag=tag, failure="non_traditional")
        call_budget_ms = min(self.timeout_ms, policy_input.decision_budget_ms - DECISION_GUARD_MS)
        if call_budget_ms < MIN_CALL_BUDGET_MS:
            return self._seeded_fallback(
                policy_input,
                pool,
                tag=tag,
                failure=f"budget_{max(0, call_budget_ms)}ms",
            )
        try:
            candidate_id, reason, latency_ms = self.client.select(
                policy_input,
                pool,
                tag=tag,
                timeout_ms=call_budget_ms,
            )
        except LLMSelectionError as error:
            return self._seeded_fallback(policy_input, pool, tag=tag, failure=error.code)
        return sp.PolicyDecision.act(
            candidate_id,
            reason=f"{VERSION}: llm({tag}) {latency_ms:.0f}ms -> {candidate_id}: {reason}",
            metadata={
                "generator_kind": "llm",
                "route": "uncertain_candidate_selection",
                "uncertainty_tag": tag,
                "model": self.model,
                "latency_ms": round(latency_ms, 1),
                "input_schema": "warrior_beam_llm_input_v1",
                "candidate_count": len(pool),
            },
        )

    def decide(self, policy_input: sp.PolicyInput) -> sp.PolicyDecision:
        decision = super().decide(policy_input)
        if decision.reason.startswith(beam.VERSION + ":"):
            return replace(decision, reason=VERSION + decision.reason[len(beam.VERSION):])
        return decision
