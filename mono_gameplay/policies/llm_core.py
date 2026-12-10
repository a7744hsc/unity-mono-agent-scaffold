"""Unified pluggable LLM gameplay policy core, universal board tactics, and confirmed next-turn plan memory."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
from threading import Lock
from typing import Any

from .. import decision_protocol_v1 as p, lab_logging, policy_api as sp
from . import compact_player_view_v2 as v2, llm_client, llm_contract, random as random_policy
from .cannon_warrior import llm_planner


INPUT_SCHEMA = v2.INPUT_SCHEMA
DEFAULT_TIMEOUT_MS = v2.DEFAULT_TIMEOUT_MS
MAX_PLAN_ACTIONS = llm_planner.MAX_PLAN_ACTIONS


def _decision_scope(policy_input: sp.PolicyInput) -> tuple[str, str | None, str, int]:
    context = policy_input.context
    return (
        policy_input.contract_id,
        context["match_id"],
        context["controller_session_id"],
        context["connection_generation"],
    )


def _own_play_turn(policy_input: sp.PolicyInput) -> int | None:
    observation = policy_input.state.get("observation")
    if observation is None or policy_input.snapshot["consistency"]["status"] != "coherent":
        return None
    turn = observation["turn"]
    if (
        observation["active_side"] == "self"
        and observation["phase"] != "mulligan"
        and type(turn) is int
        and turn > 0
    ):
        return turn
    return None


def build_board_tactics(
    observation: dict[str, Any],
    legal_actions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deck-agnostic deterministic board, lethal, taunt-focus, and board-slot projection."""
    entities = {row["entity_id"]: row for row in observation.get("entities") or ()}
    self_side = observation.get("self") or {}
    opp_side = observation.get("opponent") or {}

    friendly_board = [entities[i] for i in self_side.get("board_entity_ids") or () if i in entities]
    enemy_board = [entities[i] for i in opp_side.get("board_entity_ids") or () if i in entities]
    max_board_slots = self_side.get("max_board_slots") if type(self_side.get("max_board_slots")) is int else 7
    board_occupied_slots = len(self_side.get("board_entity_ids") or ())
    locations_on_board = sum(1 for e in friendly_board if e.get("card_type") == "location")
    free_board_slots = max(0, max_board_slots - board_occupied_slots)

    self_hero = entities.get(self_side.get("hero_entity_id"))
    opp_hero = entities.get(opp_side.get("hero_entity_id"))
    self_hp = (
        ((self_hero.get("attributes") or {}).get("health") or 0)
        + ((self_hero.get("attributes") or {}).get("armor") or 0)
        if self_hero
        else None
    )
    opp_hp = (
        ((opp_hero.get("attributes") or {}).get("health") or 0)
        + ((opp_hero.get("attributes") or {}).get("armor") or 0)
        if opp_hero
        else None
    )
    opp_hero_id = opp_side.get("hero_entity_id")

    face_attackers: set[int] = set()
    attackers_by_target: dict[int, set[int]] = {}
    hero_can_attack = False
    face_spells: set[int] = set()
    for row in legal_actions:
        act = row.get("action") or {}
        kind = act.get("kind")
        src = act.get("source_entity_id")
        tgt = act.get("target_entity_id")
        if kind == "attack" and type(src) is int and type(tgt) is int:
            if src == self_side.get("hero_entity_id"):
                hero_can_attack = True
            attackers_by_target.setdefault(tgt, set()).add(src)
            if tgt == opp_hero_id:
                face_attackers.add(src)
        elif kind == "cast_spell" and type(src) is int and type(tgt) is int and tgt == opp_hero_id:
            face_spells.add(src)

    if face_spells:
        lab_logging.warning(
            "board_tactics",
            "Face spell damage is unverified and excluded from confirmed lethal",
            code="face_spell_damage_unknown",
            turn=observation.get("turn"),
            observation_id=observation.get("observation_id"),
            source_entity_ids=sorted(face_spells),
            target_entity_id=opp_hero_id,
        )

    self_hero_id = self_side.get("hero_entity_id")
    self_weapon_id = self_side.get("weapon_entity_id")
    self_weapon = entities.get(self_weapon_id) if type(self_weapon_id) is int else None

    def _effective_attack(eid: int) -> int:
        ent = entities.get(eid)
        if ent is None:
            return 0
        attrs = ent.get("attributes") or {}
        atk = attrs.get("attack") or 0
        if atk <= 0:
            return 0
        ar = attrs.get("attacks_remaining")
        hits = ar if (type(ar) is int and ar > 0) else 1
        if eid == self_hero_id and hits > 1 and self_weapon is not None:
            w_attrs = self_weapon.get("attributes") or {}
            w_atk = max(0, w_attrs.get("attack") or 0)
            w_dur = w_attrs.get("durability")
            weapon_hits = min(hits, max(0, w_dur)) if type(w_dur) is int else 1
            non_weapon_atk = max(0, atk - w_atk)
            return non_weapon_atk * hits + w_atk * weapon_hits
        return atk * hits

    confirmed_face_attack = sum(_effective_attack(eid) for eid in face_attackers)

    def _enemy_minion_threat(ent: dict[str, Any]) -> int:
        if ent.get("card_type") != "minion":
            return 0
        attrs = ent.get("attributes") or {}
        if attrs.get("dormant") is True:
            return 0
        kws = set(ent.get("keywords") or ())
        if "frozen" in kws:
            return 0
        counters = ent.get("counters") or {}
        if counters.get("cant_attack_raw"):
            return 0
        atk = attrs.get("attack") or 0
        if atk <= 0:
            return 0
        wf_raw = counters.get("windfury_raw") or 0
        mega_raw = counters.get("mega_windfury_raw") or 0
        if "mega_windfury" in kws or mega_raw > 0 or wf_raw >= 3:
            mult = 4
        elif "windfury" in kws or wf_raw == 1:
            mult = 2
        else:
            mult = 1
        return atk * mult

    enemy_board_attack = sum(_enemy_minion_threat(e) for e in enemy_board)

    taunt_targets: list[dict[str, Any]] = []
    for enemy in enemy_board:
        kws = set(enemy.get("keywords") or ())
        attrs = enemy.get("attributes") or {}
        if "taunt" not in kws or attrs.get("dormant") is True or "stealth" in kws or "immune" in kws:
            continue
        eid = enemy["entity_id"]
        attackers = attackers_by_target.get(eid, set())
        combined_atk = sum(_effective_attack(aid) for aid in attackers)
        taunt_targets.append({
            "entity": eid,
            "hp": attrs.get("health"),
            "divine_shield": "divine_shield" in kws,
            "ready_attackers": len(attackers),
            "combined_attack": combined_atk,
        })

    tactics: dict[str, Any] = {
        "board_occupied_slots": board_occupied_slots,
        "locations_on_board": locations_on_board,
        "free_board_slots": free_board_slots,
        "hero_can_attack_now": hero_can_attack,
        "confirmed_face_attack_damage": confirmed_face_attack,
        "confirmed_direct_spell_face_damage": None if face_spells else 0,
        "enemy_hero_effective_hp": opp_hp,
        "confirmed_lethal_visible": bool(opp_hp is not None and confirmed_face_attack >= opp_hp),
        "self_effective_hp": self_hp,
        "enemy_board_attack": enemy_board_attack,
        "enemy_lethal_visible": bool(self_hp is not None and enemy_board_attack >= self_hp),
    }
    if taunt_targets:
        tactics["combined_attack_on_enemy_taunts"] = taunt_targets
    return tactics


@dataclass(frozen=True)
class _NextTurnAdvice:
    scope: tuple[str, str | None, str, int]
    request_id: str
    source_turn: int
    text: str
    confirmed: bool = False


class ConfirmedNextTurnPlanMemory:
    """Thread-safe v8 single-use confirmed next-turn advice scoped to one match/session."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._advice: _NextTurnAdvice | None = None

    def snapshot_for(self, policy_input: sp.PolicyInput) -> dict[str, Any] | None:
        with self._lock:
            note = self._advice
        turn = _own_play_turn(policy_input)
        if (
            note is not None
            and note.confirmed
            and note.scope == _decision_scope(policy_input)
            and turn is not None
            and 0 < turn - note.source_turn <= 2
        ):
            return {"next_turn_plan": note.text, "source_turn": note.source_turn}
        return None

    def record(
        self,
        policy_input: sp.PolicyInput,
        decision: sp.PolicyDecision,
        next_turn_plan: str | None,
    ) -> None:
        turn = _own_play_turn(policy_input)
        if turn is None:
            return
        scope = _decision_scope(policy_input)
        with self._lock:
            self._advice = (
                _NextTurnAdvice(scope, policy_input.request_id, turn, next_turn_plan)
                if next_turn_plan is not None and scope[1] is not None and not decision.metadata.get("trim_reasons")
                else None
            )

    def observe_plan_report(self, contract_id: str, request_id: str, *, confirmed: bool) -> None:
        with self._lock:
            note = self._advice
            if note is not None and (note.scope[0], note.request_id) == (contract_id, request_id):
                self._advice = replace(note, confirmed=True) if confirmed else None

    def consume_if_advanced(self, policy_input: sp.PolicyInput) -> None:
        """Consume advice on the first next-turn decision, even if no LLM call was made."""
        with self._lock:
            note = self._advice
            if note is None:
                return
            turn = (policy_input.state.get("observation") or {}).get("turn")
            own_turn = _own_play_turn(policy_input)
            if (
                note.scope != _decision_scope(policy_input)
                or (type(turn) is int and turn > note.source_turn + 2)
                or (own_turn is not None and own_turn != note.source_turn)
            ):
                self._advice = None


class PolicyExtension:
    """Pluggable optional extension protocol for UnifiedLLMPolicy.

    New game modes or deck archetypes customize only the slots they need (all optional)
    instead of duplicating request building, client orchestration, or plan memory.
    """

    policy_name: str = "general_llm"
    version: str = "general-hearthstone-pure-llm-v1"
    route: str = "general_llm_v1"
    guidance_id: str = "hearthstone_general_static_v8"
    diagnostic_schema: str = "general_llm_diagnostic_v1"
    fallback_version: str = random_policy.VERSION
    selector: str = "general_llm_compact_player_view_v2_multi_action_planner"
    default_model: str = v2.DEFAULT_MODEL
    default_reasoning_effort: str | None = None
    reason_max_length: int = 300
    deck_family: str | None = None
    requires_expected_deck_id: bool = False
    enable_board_tactics: bool = True
    enable_next_turn_plan: bool = True

    def source_files(self) -> tuple[Path, ...]:
        """Source or template files whose bytes contribute to PolicyDescriptor.artifact_sha256."""
        return ()

    def validate_input(self, policy_input: sp.PolicyInput) -> sp.PolicyDecision | None:
        """Optional mode/state pre-guard. Return PolicyDecision.stop(...) to reject, or None to proceed."""
        return None

    def system_prompts(self) -> tuple[str, str, llm_client.UserPromptRenderer | None]:
        """Return (single_system_prompt, plan_system_prompt, optional_user_prompt_renderer)."""
        raise NotImplementedError

    def build_deck_context(
        self,
        policy_input: sp.PolicyInput,
        candidates: list[dict[str, Any]],
        base_value: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, list[str]]:
        """Optional deck_context injection (e.g. own_starting_deck, deck_gameplan) + optional quality gap codes."""
        return None, []

    def build_deck_tactics(
        self,
        policy_input: sp.PolicyInput,
        candidates: list[dict[str, Any]],
        board_tactics: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Optional deck-specific deterministic metrics injected under extra_info.deck_tactics."""
        return None

    def build_fallback(self, seed: int | None) -> sp.PolicyBackend:
        """Fallback PolicyBackend when LLM fails, times out, or hits budget guard."""
        return random_policy.RandomPolicy(seed=seed)

    def fallback_decision(
        self,
        fallback_policy: sp.PolicyBackend,
        policy_input: sp.PolicyInput,
        *,
        tag: str,
        failure: str,
        model: str,
        reasoning_effort: str,
        max_output_tokens: int,
    ) -> sp.PolicyDecision:
        fallback = fallback_policy.decide(policy_input)
        return replace(
            fallback,
            reason=f"{self.version}: random_fallback({tag},{failure}); {fallback.reason}",
            metadata={
                "generator_kind": "random_fallback",
                "route": tag,
                "fallback_from": self.route,
                "failure": failure,
                "model": model,
                "reasoning_effort": reasoning_effort,
                "max_output_tokens": max_output_tokens,
                "fallback": fallback.metadata,
            },
        )

    def extra_features(self) -> tuple[str, ...]:
        """Extension-specific feature names appended to PolicyDescriptor.config['features']."""
        return ()

    def descriptor_config(self, base_config: dict[str, Any]) -> dict[str, Any]:
        """Optional descriptor config customization (e.g. mode='arena', deck binding, template hash)."""
        return base_config


class UnifiedLLMPolicy(sp.PolicyBackend):
    """Unified single/dual multi-action LLM policy driven by a pluggable PolicyExtension."""

    def __init__(
        self,
        extension: PolicyExtension,
        *,
        seed: int | None = None,
        endpoint: str | None = None,
        model: str | None = None,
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
        self.extension = extension
        self._fallback_policy = extension.build_fallback(seed=seed)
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
        chosen_model = model if model is not None else extension.default_model
        if llm_dual is None:
            if reasoning_effort is not None:
                resolved_effort = reasoning_effort
            elif extension.default_reasoning_effort is not None and chosen_model == extension.default_model:
                resolved_effort = extension.default_reasoning_effort
            else:
                resolved_effort = v2.default_reasoning_effort_for_model(chosen_model)
            v2.validate_reasoning_effort_for_model(chosen_model, resolved_effort)
            resolved_endpoint = endpoint if endpoint is not None else v2.default_endpoint_for_model(chosen_model)
        else:
            resolved_effort = llm_dual.slow_reasoning_effort
            chosen_model = llm_dual.slow_model
            resolved_endpoint = endpoint

        self.configured_seed = seed
        self.endpoint = resolved_endpoint
        self.model = chosen_model
        self.reasoning_effort = resolved_effort
        self.max_output_tokens = max_output_tokens
        self.timeout_ms = timeout_ms
        self.evidence_provider = evidence_provider
        self.llm_dual = llm_dual

        single_prompt, plan_prompt, render_user = extension.system_prompts()
        self.single_prompt = single_prompt
        self.plan_prompt = plan_prompt
        self._memory = ConfirmedNextTurnPlanMemory() if extension.enable_next_turn_plan else None
        self._last_next_turn_plan: str | None = None
        plan_limit = llm_contract.next_turn_plan_limit() if extension.enable_next_turn_plan else None

        self.client = llm_client.build_plan_client(
            single_system_prompt=single_prompt,
            plan_system_prompt=plan_prompt,
            model=chosen_model,
            reasoning_effort=resolved_effort,
            endpoint=endpoint,
            max_output_tokens=max_output_tokens,
            diagnostic_schema=extension.diagnostic_schema,
            reason_max_length=extension.reason_max_length,
            transport=transport,
            diagnostics_dir=diagnostics_dir,
            llm_dual=llm_dual,
            fast_transport=fast_transport,
            slow_transport=slow_transport,
            log_component=extension.policy_name,
        )
        if plan_limit is not None:
            self.client.next_turn_plan_max_length = plan_limit
        if render_user is not None:
            self.client.render_user_prompt = render_user

    def descriptor(self) -> sp.PolicyDescriptor:
        ext = self.extension
        digest = hashlib.sha256()
        for module in (random_policy, v2.v1, v2, llm_client, llm_contract, llm_planner):
            digest.update(Path(module.__file__).read_bytes())
        digest.update(Path(__file__).read_bytes())
        digest.update(bytes.fromhex(llm_contract.fingerprint()))
        for path in ext.source_files():
            digest.update(Path(path).read_bytes())
        digest.update(self.single_prompt.encode("utf-8"))
        digest.update(self.plan_prompt.encode("utf-8"))

        features: list[str] = []
        if ext.enable_board_tactics:
            features.append("board_tactics_projection")
        if ext.enable_next_turn_plan:
            features.append("confirmed_next_turn_plan")
        for feat in ext.extra_features():
            if feat not in features:
                features.append(feat)

        config: dict[str, Any] = {
            "endpoint": self.endpoint,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "max_output_tokens": self.max_output_tokens,
            "timeout_ms": self.timeout_ms,
            "selector": ext.selector,
            "input_schema": INPUT_SCHEMA,
            "model_contract_sha256": llm_contract.fingerprint(),
            "max_input_bytes": v2.MAX_INPUT_BYTES,
            "max_plan_actions": MAX_PLAN_ACTIONS,
            "system_prompt_sha256": hashlib.sha256(self.plan_prompt.encode("utf-8")).hexdigest(),
            "system_prompt_bytes": len(self.plan_prompt.encode("utf-8")),
            "guidance": ext.guidance_id,
            "evidence_source": "injected" if self.evidence_provider is not None else "adapter_snapshot",
            "fallback": ext.fallback_version,
            "deck_family": ext.deck_family,
            "requires_expected_deck_id": ext.requires_expected_deck_id,
            "features": features,
        }
        if isinstance(self.client, llm_client.DualCompactPlanClient):
            config["dual_models"] = self.client.marker_config()
        if self.configured_seed is not None:
            config["seed"] = self.configured_seed
        config = ext.descriptor_config(config)
        return sp.PolicyDescriptor(
            name=ext.policy_name,
            version=ext.version,
            backend_kind="llm",
            artifact_sha256=digest.hexdigest(),
            config=config,
        )

    def observe_plan_report(self, contract_id: str, request_id: str, *, confirmed: bool) -> None:
        if self._memory is not None:
            self._memory.observe_plan_report(contract_id, request_id, confirmed=confirmed)

    def _plan_context_for(self, policy_input: sp.PolicyInput) -> dict[str, Any] | None:
        return None if self._memory is None else self._memory.snapshot_for(policy_input)

    def _remember_model_decision(
        self,
        policy_input: sp.PolicyInput,
        decision: sp.PolicyDecision,
        raw_reason: str,
        next_turn_plan: str | None,
    ) -> None:
        if self._memory is not None:
            self._memory.record(policy_input, decision, next_turn_plan)

    def _fallback(
        self,
        policy_input: sp.PolicyInput,
        *,
        tag: str,
        failure: str,
    ) -> sp.PolicyDecision:
        return self.extension.fallback_decision(
            self._fallback_policy,
            policy_input,
            tag=tag,
            failure=failure,
            model=self.model,
            reasoning_effort=self.reasoning_effort,
            max_output_tokens=self.max_output_tokens,
        )

    def _build_request(
        self,
        policy_input: sp.PolicyInput,
        candidates: list[dict[str, Any]],
    ) -> v2.CompactRequest:
        evidence = self.evidence_provider(policy_input) if self.evidence_provider else None
        base = v2.build_compact_request(policy_input, candidates, adapter_evidence=evidence)
        obs = policy_input.state["observation"]

        enriched = dict(base.value)
        if policy_input.context.get("mode") == "arena":
            enriched["context"] = {**enriched["context"], "mode": "arena"}

        extra: dict[str, Any] = {}
        board_tactics = build_board_tactics(obs, candidates) if self.extension.enable_board_tactics else None
        if board_tactics is not None:
            extra["board_tactics"] = board_tactics

        deck_tactics = self.extension.build_deck_tactics(policy_input, candidates, board_tactics or {})
        if deck_tactics is not None:
            extra["deck_tactics"] = deck_tactics

        deck_context, extra_gaps = self.extension.build_deck_context(policy_input, candidates, enriched)
        if deck_context:
            extra["deck_context"] = dict(deck_context)

        plan_ctx = self._plan_context_for(policy_input)
        if plan_ctx is not None:
            extra["match_plan_context"] = plan_ctx

        gaps = list(enriched["quality"]["gaps"])
        for g in extra_gaps:
            if g not in gaps:
                gaps.append(g)

        def _assemble() -> tuple[dict[str, Any], int]:
            payload = dict(enriched)
            if extra:
                payload["extra_info"] = dict(extra)
            else:
                payload.pop("extra_info", None)
            if gaps:
                payload["quality"] = {"status": "partial", "gaps": sorted(set(gaps))}
            return payload, len(p.canonical(payload))

        payload, encoded_size = _assemble()
        # Deterministic byte-budget shedding order: least critical optional context first.
        if encoded_size > v2.MAX_INPUT_BYTES and "match_plan_context" in extra:
            extra.pop("match_plan_context", None)
            payload, encoded_size = _assemble()
        if encoded_size > v2.MAX_INPUT_BYTES and isinstance(extra.get("deck_context"), dict):
            dc = dict(extra["deck_context"])
            if "deck_gameplan" in dc:
                dc.pop("deck_gameplan", None)
                gaps.append("deck_gameplan.input_limit")
                if dc:
                    extra["deck_context"] = dc
                else:
                    extra.pop("deck_context", None)
                payload, encoded_size = _assemble()
        if encoded_size > v2.MAX_INPUT_BYTES and isinstance(extra.get("deck_context"), dict):
            dc = dict(extra["deck_context"])
            if "own_starting_deck" in dc:
                dc.pop("own_starting_deck", None)
                gaps.append("own_starting_deck.input_limit")
                if dc:
                    extra["deck_context"] = dc
                else:
                    extra.pop("deck_context", None)
                payload, encoded_size = _assemble()
        if encoded_size > v2.MAX_INPUT_BYTES and "deck_tactics" in extra:
            extra.pop("deck_tactics", None)
            payload, encoded_size = _assemble()
        if encoded_size > v2.MAX_INPUT_BYTES and "board_tactics" in extra:
            extra.pop("board_tactics", None)
            payload, encoded_size = _assemble()

        p.require(
            encoded_size <= v2.MAX_INPUT_BYTES,
            "PAYLOAD_TOO_LARGE",
            "Compact gameplay request exceeds input limit.",
        )
        return v2.CompactRequest(
            value=payload,
            index_to_candidate_id=base.index_to_candidate_id,
            input_bytes=encoded_size,
        )

    def _decide_inner(self, policy_input: sp.PolicyInput) -> sp.PolicyDecision:
        ext = self.extension
        guarded = ext.validate_input(policy_input)
        if guarded is not None:
            return guarded
        candidates = list(policy_input.legal_actions)
        if not candidates:
            return sp.PolicyDecision.stop(
                reason=f"{ext.version}: no legal candidates",
                metadata={
                    "generator_kind": "deterministic_rule",
                    "route": "no_candidates",
                    "model": self.model,
                    "reasoning_effort": self.reasoning_effort,
                    "max_output_tokens": self.max_output_tokens,
                },
            )
        state = policy_input.state
        phase = state["observation"].get("phase") if state["kind"] == "traditional" else state.get("phase")
        tag = f"{ext.route}:{phase or 'unknown'}"
        if len(candidates) == 1:
            row = candidates[0]
            return sp.PolicyDecision.act(
                row["candidate_id"],
                reason=f"{ext.version}: deterministic_single({tag}) -> {row['action']['kind']}",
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
            request = self._build_request(policy_input, candidates)
            if use_multi:
                max_steps = min(policy_input.max_actions, MAX_PLAN_ACTIONS)
                model_output = self.client.select_compact_plan_result(
                    policy_input,
                    request,
                    tag=tag,
                    timeout_ms=call_budget_ms,
                    max_picks=max_steps,
                    validator=lambda picks: llm_planner._validate_and_trim_plan(
                        picks, candidates, state["observation"], max_steps=max_steps,
                    ),
                )
                raw_picks, raw_reason, latency_ms = model_output.as_tuple()
                validated, trim_reasons = llm_planner._validate_and_trim_plan(
                    raw_picks,
                    candidates,
                    state["observation"],
                    max_steps=max_steps,
                )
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
                meta: dict[str, Any] = {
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
                decision = sp.PolicyDecision.act_plan(
                    steps,
                    reason=(
                        f"{ext.version}: llm_plan({tag},{len(steps)}steps) {latency_ms:.0f}ms "
                        f"-> {kinds_summary}: {raw_reason}"
                    ),
                    metadata=meta,
                )
            else:
                model_output = self.client.select_compact_result(
                    policy_input,
                    request,
                    tag=tag,
                    timeout_ms=call_budget_ms,
                )
                candidate_id, raw_reason, latency_ms = model_output.as_tuple()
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
                decision = sp.PolicyDecision.act(
                    candidate_id,
                    reason=(
                        f"{ext.version}: llm({tag}) {latency_ms:.0f}ms "
                        f"-> {candidate_id}: {raw_reason}"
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

        self._last_next_turn_plan = model_output.next_turn_plan
        self._remember_model_decision(policy_input, decision, raw_reason, model_output.next_turn_plan)
        return decision

    def decide(self, policy_input: sp.PolicyInput) -> sp.PolicyDecision:
        self._last_next_turn_plan = None
        if self._memory is not None:
            decision = self._decide_inner(policy_input)
            if decision.metadata.get("generator_kind") != "llm":
                self._memory.consume_if_advanced(policy_input)
            return decision
        return self._decide_inner(policy_input)
