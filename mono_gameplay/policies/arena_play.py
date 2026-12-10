"""Arena gameplay extension on UnifiedLLMPolicy; draft choices are out of scope."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .. import decision_protocol_v1 as p, policy_api as sp
from . import compact_player_view_v2 as v2, deck_gameplan, general_llm, llm_client, llm_core


ARENA_GUIDANCE = """竞技场补充（节奏与牌组上下文）：
- 用 extra_info.deck_context.own_starting_deck（若存在）与 extra_info.deck_context.deck_gameplan（若存在）规划前几回合与整局节奏，优先保留能按费主动站场的低费牌，不把条件解牌当站场。
- own_starting_deck 只是本局起始主牌，不是剩余牌库或抽牌顺序；deck_gameplan 是基于起始 30 张生成的打法参考，实际场面与牌面优先；缺少套牌时只用当前局面，不猜牌表。
- 竞技场场面节奏优先于远期疲劳：除非己方已临近疲劳（剩余牌库很少且靠拖后期赢），否则不要因“摧毁牌库底/烧牌”等远期代价而放弃大幅超模的当回合站场或返场节奏点。
- 条件战吼/连击/快枪/派系等触发直接核对实体的原生黄框读数 powered_up（true 表示条件已满足，false 表示未满足，缺省则保持未知不猜）。
- 按双方血量、场面、手牌与 extra_info.board_tactics 判断交换还是施压，不假设对方使用固定构筑；落后时优先找能返场或保命的动作。"""


def _deck_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    curve: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    for row in rows:
        cost = row["cost"]
        curve["unknown" if cost is None else "7+" if cost >= 7 else str(cost)] += row["count"]
        kinds[row["kind"]] += row["count"]
    return {
        "mana_curve": dict(curve),
        "card_types": dict(kinds),
        "main_deck": sorted(rows, key=lambda row: row["card_id"]),
    }


class _ArenaDeterministicFallback(sp.PolicyBackend):
    """Conservative deterministic fallback when LLM is unavailable in Arena."""

    version = "arena_play_deterministic_v1"

    def descriptor(self) -> sp.PolicyDescriptor:
        return sp.PolicyDescriptor("arena_play_fallback", self.version, "deterministic", "0" * 64, {})

    def decide(self, policy_input: sp.PolicyInput) -> sp.PolicyDecision:
        return self.decide_with_context(policy_input, version="hearthstone-arena-play-v1", tag="arena", failure="fallback")

    def decide_with_context(
        self, policy_input: sp.PolicyInput, *, version: str, tag: str, failure: str,
    ) -> sp.PolicyDecision:
        obs = policy_input.state["observation"]
        entities = {row["entity_id"]: row for row in obs["entities"]}
        candidates = policy_input.legal_actions
        phase = obs["phase"]
        ranked = []
        for row in candidates:
            action = row["action"]
            kind = action["kind"]
            source = entities.get(action.get("source_entity_id"), {})
            target_id = action.get("target_entity_id")
            if phase == "mulligan" and kind == "mulligan":
                replace_ids = set(action["replace_entity_ids"])
                score = 0
                for entity_id in obs["choice"]["candidate_entity_ids"]:
                    entity = entities[entity_id]
                    cost = entity["attributes"]["cost"]
                    if type(cost) is int:
                        want_to_keep = cost <= 3 and entity["card_type"] in ("minion", "weapon")
                        score += int(want_to_keep == (entity_id not in replace_ids))
                priority = (score, -len(replace_ids))
            elif phase == "main_action":
                if kind == "play_minion" and target_id is None:
                    cost = (source.get("attributes") or {}).get("cost")
                    priority = (3, cost if type(cost) is int else -1)
                elif kind == "attack" and target_id == obs["opponent"]["hero_entity_id"] and obs["opponent"]["secret_count"] == 0:
                    priority = (2, 0)
                elif kind == "end_turn":
                    priority = (1, 0)
                else:
                    continue
            else:
                if kind == "cancel":
                    continue
                priority = (0, 0)
            ranked.append((priority, row))
        meta = {"generator_kind": "deterministic_fallback", "route": tag, "failure": failure}
        if not ranked:
            return sp.PolicyDecision.stop(reason=f"{version}: {failure}; no conservative legal fallback", metadata=meta)
        _, chosen = min(ranked, key=lambda item: (-item[0][0], -item[0][1], p.canonical(item[1]["action"])))
        return sp.PolicyDecision.act(
            chosen["candidate_id"],
            reason=f"{version}: {failure}; {chosen['action']['kind']}",
            metadata=meta,
        )


class ArenaExtension(general_llm.GeneralExtension):
    """Arena gameplay plugin: mode guard, starting deck + cached deck_gameplan injection, and Arena fallback."""

    policy_name = "arena_play"
    version = "hearthstone-arena-play-v1"
    route = "arena_play_v1"
    guidance_id = "hearthstone_arena_tempo_v2"
    diagnostic_schema = "arena_play_diagnostic_v1"
    fallback_version = _ArenaDeterministicFallback.version
    selector = "arena_play_compact_player_view_v2_multi_action_planner"

    def __init__(
        self,
        *,
        gameplan_cache_dir: Path = deck_gameplan.DEFAULT_GAMEPLAN_CACHE_DIR,
        auto_generate_gameplan: bool = False,
        gameplan_model: str = "o4-mini",
        gameplan_effort: str = "low",
        gameplan_transport: v2.Transport | None = None,
    ) -> None:
        self.gameplan_cache_dir = Path(gameplan_cache_dir)
        self.auto_generate_gameplan = bool(auto_generate_gameplan)
        self.gameplan_model = gameplan_model
        self.gameplan_effort = gameplan_effort
        self._gameplan_transport = gameplan_transport
        self._gameplan_mem: dict[str, dict[str, Any] | None] = {}

    def source_files(self) -> tuple[Path, ...]:
        return (Path(general_llm.__file__), Path(deck_gameplan.__file__), Path(__file__))

    def validate_input(self, policy_input: sp.PolicyInput) -> sp.PolicyDecision | None:
        if policy_input.context["mode"] != "arena" or policy_input.state["kind"] != "traditional":
            return sp.PolicyDecision.stop(
                reason=f"{self.version}: requires an Arena gameplay observation",
                metadata={"generator_kind": "deterministic_rule", "route": "arena_mode_required"},
            )
        return None

    def system_prompts(self) -> tuple[str, str, llm_client.UserPromptRenderer | None]:
        single = f"{general_llm.SINGLE_SYSTEM_PROMPT}\n\n{ARENA_GUIDANCE}"
        plan = f"{general_llm.PLAN_SYSTEM_PROMPT}\n\n{ARENA_GUIDANCE}"
        return single, plan, None

    def _resolve_gameplan(self, rows: list[dict[str, Any]], deck_class: str | None) -> dict[str, Any] | None:
        sha = deck_gameplan.deck_fingerprint(rows)
        if sha in self._gameplan_mem:
            return self._gameplan_mem[sha]
        cached = deck_gameplan.load_cached_gameplan(sha, cache_dir=self.gameplan_cache_dir)
        if cached is not None:
            self._gameplan_mem[sha] = cached
            return cached
        if self.auto_generate_gameplan or self._gameplan_transport is not None:
            generated = deck_gameplan.ensure_deck_gameplan(
                rows,
                deck_class=deck_class,
                mode="arena",
                model=self.gameplan_model,
                effort=self.gameplan_effort,
                transport=self._gameplan_transport,
                cache_dir=self.gameplan_cache_dir,
            )
            if generated is not None:
                self._gameplan_mem[sha] = generated
            return generated
        return None

    def build_deck_context(
        self,
        policy_input: sp.PolicyInput,
        candidates: list[dict[str, Any]],
        base_value: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, list[str]]:
        rows = policy_input.state.get("own_starting_deck")
        if rows is None:
            return None, ["own_starting_deck.unknown"]
        ctx: dict[str, Any] = {"own_starting_deck": _deck_summary(rows)}
        deck_class = (
            ((base_value.get("state") or {}).get("me") or {}).get("class") or {}
        ).get("original")
        gp = self._resolve_gameplan(rows, deck_class)
        if gp is not None:
            ctx["deck_gameplan"] = gp
        return ctx, []

    def build_fallback(self, seed: int | None) -> sp.PolicyBackend:
        return _ArenaDeterministicFallback()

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
        assert isinstance(fallback_policy, _ArenaDeterministicFallback)
        return fallback_policy.decide_with_context(
            policy_input, version=self.version, tag=tag, failure=failure,
        )

    def extra_features(self) -> tuple[str, ...]:
        return ("arena_starting_deck_context", "arena_deck_gameplan_cache")

    def descriptor_config(self, base_config: dict[str, Any]) -> dict[str, Any]:
        return {**base_config, "mode": "arena"}


class ArenaPlayPolicy(llm_core.UnifiedLLMPolicy):
    """Arena gameplay policy backed by UnifiedLLMPolicy + ArenaExtension."""

    policy_name = ArenaExtension.policy_name
    version = ArenaExtension.version
    route = ArenaExtension.route
    guidance = ArenaExtension.guidance_id
    single_prompt = f"{general_llm.SINGLE_SYSTEM_PROMPT}\n\n{ARENA_GUIDANCE}"
    plan_prompt = f"{general_llm.PLAN_SYSTEM_PROMPT}\n\n{ARENA_GUIDANCE}"
    diagnostic_schema = ArenaExtension.diagnostic_schema
    fallback_version = ArenaExtension.fallback_version
    selector = ArenaExtension.selector

    def __init__(
        self,
        *,
        gameplan_cache_dir: Path = deck_gameplan.DEFAULT_GAMEPLAN_CACHE_DIR,
        auto_generate_gameplan: bool = False,
        gameplan_model: str | None = None,
        gameplan_effort: str = "low",
        gameplan_transport: v2.Transport | None = None,
        **kwargs: Any,
    ) -> None:
        ext = ArenaExtension(
            gameplan_cache_dir=gameplan_cache_dir,
            auto_generate_gameplan=auto_generate_gameplan,
            gameplan_model=gameplan_model or kwargs.get("model") or "o4-mini",
            gameplan_effort=gameplan_effort,
            gameplan_transport=gameplan_transport,
        )
        super().__init__(ext, **kwargs)

