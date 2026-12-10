"""Cannon Warrior strategic LLM policy (v7) built as a pluggable extension on UnifiedLLMPolicy."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import hashlib
from pathlib import Path
from typing import Any

from ... import game_observation, lab_logging, policy_api as sp, policy_deck_binding
from .. import compact_player_view_v2 as v2, llm_client, llm_core
from . import beam, llm_planner, llm_tactical


VERSION = "cannon-warrior-strategic-llm-v7"
POLICY_NAME = "warrior_llm_v7"
ROUTE = "strategic_llm_v7"
GUIDANCE_ID = "cannon_warrior_static_v7"
INPUT_SCHEMA = v2.INPUT_SCHEMA
DEFAULT_MODEL = "o4-mini"
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_TIMEOUT_MS = v2.DEFAULT_TIMEOUT_MS
MAX_PLAN_ACTIONS = llm_planner.MAX_PLAN_ACTIONS
PLAN_SCHEMA_TOOL_NAME = llm_planner.PLAN_SCHEMA_TOOL_NAME
REASON_MAX_LENGTH = 240

# Confirmed 30-card Cannon Warrior decklist (deck ID 1000000001, 17 unique cards).
STANDARD_DECK_COUNTS: dict[str, int] = {
    "CAP_107": 2,       # 火炮长
    "CATA_585": 2,      # 烈火炙烤
    "CORE_DRG_024": 2,  # 空中悍匪
    "CORE_REV_990": 2,  # 赤红深渊
    "FIR_939": 2,       # 影焰晕染
    "CATA_582": 2,      # 灼热裂隙
    "CAP_104": 2,       # 炸药工程师
    "CAP_105": 2,       # 钩手拖曳
    "CORE_NEW1_027": 2, # 南海船长
    "CATA_584": 2,      # 喷发火山
    "CAP_103": 2,       # 手持火炮
    "CAP_102": 2,       # 眺望陆地
    "EDR_492": 2,       # 鸭妈妈
    "TIME_034": 1,      # 现场播报员
    "JAIL_421": 1,      # 突牙
    "CAP_106": 1,       # 克罗雷船长
    "JAIL_384": 1,      # 破链灾星霍格
}

MATCHUP_GUIDANCE = """火炮战打法参考（不是对手牌表或当前局面事实）：
用 state.opp.class 选职业条目，优先参考起始职业；职业不明就不套用。起手结合 context.going_first 和手牌里的幸运币，不从币的缺失猜先后手。留牌只看当前候选，不为历史统计牺牲曲线。

起手（数字依次为起手胜率%、留牌率%；HSReplay 2026-11-22 青铜到黄金近30天、6900尘火炮战样本，仅相关性）：
- 钩手拖曳 67.0/97.2，火炮长 64.3/98.6，空中悍匪 62.1/96.8：优先找核心低费启动牌。
- 炸药工程师 61.1/79.0：已有一费海盗或火炮手时留。手持火炮 59.7/46.3：有火炮长或钩手，或后手已能一费启动时留。
- 克罗雷船长 61.7/31.4：只在后手且一费启动、手持火炮都齐时留。南海船长：已有两张一费海盗，或一费海盗加钩手时留。
- 影焰晕染 60.2/55.2：对快攻留来解关键怪，对慢速换找一费。眺望陆地 60.0/33.9：通常换，有曲线且对慢速才考虑。
- 赤红深渊无一费随从不裸留；喷发火山对快攻且已有曲线才考虑；鸭妈妈只在对快攻且前两费顺滑时考虑。
- 烈火炙烤、灼热裂隙、现场播报员通常换（灼热裂隙仅有一费且遇极快攻时考虑，播报员防武器稍升值）；突牙、破链灾星霍格换回牌库。

按职业参考（只作起手倾向和中期风险提醒，已见牌和当前局面优先）：
- 战士（控制或镜像）：找一费启动和手持火炮；防4–6费叠甲清场，分两波施压；镜像先解敌方火炮手和工程师。
- 死亡骑士（中速控制）：一费海盗配工程师或火炮，抢前三回合；防邪爆、尸体清场和吸血，有场压时留克罗雷或第二把刀做第二波。
- 牧师（控制或节奏）：找一费主动随从和火炮，不裸留慢牌；防4–6费群解、回血嘲讽，别一次交完炮手。
- 术士（控制或铺场）：一费海盗加影焰晕染或钩手，压血限制抽牌；防3–5费自伤群解和吸血返场，留直伤或挥刀窗口。
- 法师（节奏直伤）：一费海盗配火炮，维持炮火压力；防冰冻、群解、奥秘和直伤斩杀，必要时叠甲。
- 圣骑士（场面节奏）：一费海盗加钩手、影焰晕染；清关键增益目标和圣盾嘲讽，防奉献或平等返场。
- 猎人（快攻或中速）：一费海盗加工程师、影焰晕染；算直伤和冲锋斩杀线，必要时解场叠甲。
- 恶魔猎手（快攻节奏）：一费海盗加影焰晕染或钩手；防武器与突袭爆发，保血线后靠火炮手反压。
- 潜行者（节奏组合技）：一费海盗配火炮或影焰晕染；防暗影步、低费返场与高攻单怪，及时解核心。
- 萨满祭司（中速铺场）：一费海盗加钩手、影焰晕染；先清图腾或核心随从，防嗜血和3–5费群解。
- 德鲁伊（跳费或铺场）：一费海盗加工程师、火炮，后手组件齐才留克罗雷；抓前五回合爆发，防大嘲讽和叠甲，留烈火炙烤或火山过墙。"""

_V7_ADDENDUM = """
v7战略增强（高分段/钻石段进阶与连续规划）：
1. 优先阅读本请求附带的 extra_info（含 board_tactics、deck_tactics 与 match_plan_context）：
   - deck_tactics.fire_spell_played_this_turn 是本回合火焰施法证据；deck_tactics.volcano_damage_now 是火山实例当前读数。null 表示未知，不是 false 或 3 伤。手牌火山可缺标签，即使已打过火焰。
   - board_tactics.confirmed_face_attack_damage / confirmed_lethal_visible 仅统计当前合法确定打脸伤害；deck_tactics.expected_volley_damage 明确为随机炮火，严禁算作确定斩杀。
   - board_tactics.confirmed_direct_spell_face_damage 为 null 时表示有打脸法术候选，但伤害未核实，不计入确认斩杀；confirmed_lethal_visible=false 不代表一定不能斩杀。
   - board_tactics.combined_attack_on_enemy_taunts 给出就绪友方随从对每个敌方嘲讽的合力总攻，用于判断多只小鸭子或海盗能否分步合力过墙。
   - board_tactics.free_board_slots 已扣除地标占格（地标与随从共用7格上限）；若 deck_tactics.board_slot_warnings 提示克罗雷船长（需3空位：本体+2火炮手）等召唤牌直接打出将爆格损失火炮手，且场上有可送掉换敌方随从的1血非火炮手随从（如3/1火炮长换敌方随从），必须先用该随从换怪腾出第3格，再下克罗雷（勿只打脸不腾格或爆格硬下）。
   - 只在本次发现的原生来源确认为钩手拖曳（CAP_105）时，deck_tactics 才提供 cannoneers_after_hook_resolve，这是按空位估算的炮手数，不是已结算结果。预计有>=2名火炮手且有费用当回合打出时，优先考虑炸药工程师。
   - deck_tactics.remaining_deck_upper_bound 给出己方剩余牌库关键组件上限（手持火炮/克罗雷/工程师/火山/火焰法术/突牙/霍格），据此决定是全力爆发还是留后手。
2. 跨回合战略连贯（extra_info.match_plan_context 与输出字段 next_turn_plan）：
   - match_plan_context（若有）是上一己方回合留下的单次建议，仅作参考；一旦发现、抽牌或局面出现高价值新选项，立刻以当前真实收益覆盖旧建议，绝不为保留2费叠甲而放弃核心海盗引擎（如炸药工程师）。
   - 面对控制/高分段对手注意分两波施压（前期海盗/火炮手第一波，手持火炮+克罗雷/霍格第二波），没有当回合攻击、炮火或交换收益时减少裸下炸药工程师与火炮手。
   - 起手留牌结合下方打法参考、先后手与当前手牌，不要机械一套模板打所有职业。
3. reason 只解释本次选择；next_turn_plan 只写给下一次己方回合的一句建议（最多 80 字，写清依赖条件），起手换牌或无明确建议时填 null。"""

SINGLE_SYSTEM_PROMPT = f"{llm_tactical._GUIDANCE}\n{_V7_ADDENDUM}\n\n{MATCHUP_GUIDANCE}\n\n{v2.SYSTEM_PROMPT}"
PLAN_SYSTEM_PROMPT = f"{llm_planner._PLAN_GUIDANCE}\n{_V7_ADDENDUM}\n\n{MATCHUP_GUIDANCE}\n\n{llm_planner._PLAN_BASE_SYSTEM}"
PLAN_SYSTEM_PROMPT_SHA256 = hashlib.sha256(PLAN_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
PLAN_SYSTEM_PROMPT_BYTES = len(PLAN_SYSTEM_PROMPT.encode("utf-8"))


def _estimate_remaining_deck(
    observation: dict[str, Any],
    history: dict[str, Any] | None,
) -> dict[str, int]:
    deck_count = (observation.get("self") or {}).get("deck_count")
    if deck_count == 0:
        return {
            "deck_count": 0,
            "hand_cannon": 0,
            "crowley": 0,
            "engineer": 0,
            "volcano": 0,
            "fire_spells": 0,
            "cannoneer_generators": 0,
            "tusk": 0,
            "hogger": 0,
        }
    choice_origin_eids: set[int] = set()
    choice_obj = observation.get("choice")
    if isinstance(choice_obj, dict):
        for eid in choice_obj.get("candidate_entity_ids") or ():
            if type(eid) is int:
                choice_origin_eids.add(eid)
    for event in (history or {}).get("events") or ():
        for change in event.get("changes") or ():
            if change.get("field") == "zone" and (
                change.get("after") == "choice" or change.get("before") == "choice"
            ):
                ceid = change.get("entity_id")
                if type(ceid) is int:
                    choice_origin_eids.add(ceid)

    seen_entities: dict[int, str] = {}
    for ent in observation.get("entities") or ():
        if ent.get("controller") != "self":
            continue
        cid = ent.get("card_id")
        eid = ent.get("entity_id")
        if isinstance(cid, str) and cid in STANDARD_DECK_COUNTS and type(eid) is int:
            if eid in choice_origin_eids:
                continue
            zone = ent.get("zone")
            if zone in ("hand", "play", "weapon", "graveyard", "secret"):
                seen_entities[eid] = cid
    played_without_eid: Counter[str] = Counter()
    for event in (history or {}).get("events") or ():
        if event.get("actor") != "self":
            continue
        action_kind = (event.get("action") or {}).get("kind")
        if event.get("kind") != "action_effect" and action_kind not in (
            "play_minion", "play_location", "play_weapon", "cast_spell", "play_hero",
        ):
            continue
        cids = [c for c in (event.get("card_ids") or ()) if isinstance(c, str) and c in STANDARD_DECK_COUNTS]
        eids = [e for e in (event.get("entity_ids") or ()) if type(e) is int]
        src_eid = (event.get("action") or {}).get("source_entity_id")
        if len(cids) == 1 and type(src_eid) is int:
            if src_eid not in choice_origin_eids:
                seen_entities[src_eid] = cids[0]
        elif len(cids) == 1 and len(eids) == 1:
            if eids[0] not in choice_origin_eids:
                seen_entities[eids[0]] = cids[0]
        else:
            for cid in cids:
                played_without_eid[cid] += 1
    seen_counts = Counter(seen_entities.values())
    for cid, cnt in played_without_eid.items():
        seen_counts[cid] = max(seen_counts[cid], cnt)

    def rem(cid: str) -> int:
        return max(0, STANDARD_DECK_COUNTS[cid] - seen_counts[cid])

    result: dict[str, int] = {
        "hand_cannon": rem("CAP_103"),
        "crowley": rem("CAP_106"),
        "engineer": rem("CAP_104"),
        "volcano": rem("CATA_584"),
        "fire_spells": rem("CATA_582") + rem("CATA_585") + rem("FIR_939"),
        "cannoneer_generators": rem("CAP_107") + rem("CAP_105") + rem("CAP_102"),
        "tusk": rem("JAIL_421"),
        "hogger": rem("JAIL_384"),
    }
    if type(deck_count) is int:
        result["deck_count"] = deck_count
        for key in ("hand_cannon", "crowley", "engineer", "volcano", "fire_spells", "cannoneer_generators", "tusk", "hogger"):
            result[key] = min(result[key], deck_count)
    return result


def build_cannon_warrior_deck_tactics(
    observation: dict[str, Any],
    catalog_list: list[dict[str, Any]],
    legal_actions: list[dict[str, Any]],
    history: dict[str, Any] | None,
    *,
    board_tactics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically project Cannon Warrior-specific combo/volley/volcano/deck metrics."""
    catalog = {row["card_id"]: row for row in catalog_list if isinstance(row, dict) and row.get("card_id")}
    entities = {row["entity_id"]: row for row in observation.get("entities") or ()}
    self_side = observation.get("self") or {}

    friendly_board = [entities[i] for i in self_side.get("board_entity_ids") or () if i in entities]
    hand = [entities[i] for i in self_side.get("hand_entity_ids") or () if i in entities]
    if board_tactics is not None and type(board_tactics.get("free_board_slots")) is int:
        free_board_slots = board_tactics["free_board_slots"]
    else:
        max_board_slots = self_side.get("max_board_slots") if type(self_side.get("max_board_slots")) is int else 7
        free_board_slots = max(0, max_board_slots - len(self_side.get("board_entity_ids") or ()))
    mana_available = (self_side.get("resources") or {}).get("mana_available")

    def _active(ent: dict[str, Any]) -> bool:
        attrs = ent.get("attributes") or {}
        return attrs.get("silenced") is not True and attrs.get("dormant") is not True

    cannoneers = sum(1 for e in friendly_board if e.get("card_id") == "CAP_107t" and _active(e))
    engineers = sum(1 for e in friendly_board if e.get("card_id") == "CAP_104" and _active(e))
    crowleys = sum(1 for e in friendly_board if e.get("card_id") == "CAP_106" and _active(e))
    captains = sum(1 for e in friendly_board if e.get("card_id") == "CORE_NEW1_027" and _active(e))
    pirates = sum(
        1 for e in friendly_board
        if "pirate" in (e.get("effective_tribes") or (catalog.get(e.get("card_id") or "") or {}).get("tribes") or ())
    )

    weapon_id = self_side.get("weapon_entity_id")
    weapon = entities.get(weapon_id) if type(weapon_id) is int else None
    hand_cannon_equipped = bool(weapon is not None and weapon.get("card_id") == "CAP_103" and _active(weapon))
    hand_cannon_durability = (
        (weapon.get("attributes") or {}).get("durability")
        if hand_cannon_equipped and weapon is not None
        else 0
    )

    shots_per_trigger = cannoneers * (1 + crowleys)
    dmg_per_shot = 1 + engineers
    expected_volley = shots_per_trigger * dmg_per_shot

    fire_played = game_observation.fire_spell_played_this_turn(observation)
    volcanoes = {
        str(condition["entity_id"]): condition["damage_hint"]
        for entity in (*friendly_board, *hand)
        if (condition := game_observation.volcano_condition(entity)) is not None
    }

    ready_rush_ducklings = sum(
        1 for e in friendly_board
        if e.get("card_id") == "EDR_492t"
        and ((e.get("attributes") or {}).get("attacks_remaining") or 0) > 0
        and (e.get("attributes") or {}).get("exhausted") is not True
    )

    pending_hook_cannoneers = None
    choice = observation.get("choice")
    if observation.get("phase") == "choice" and choice and choice.get("kind") == "general_single":
        src_eid = choice.get("source_entity_id")
        source_card_id = (entities.get(src_eid) or {}).get("card_id") if type(src_eid) is int else None
        if source_card_id == "CAP_105":
            pending_hook_cannoneers = min(2, free_board_slots)
        elif not source_card_id:
            lab_logging.warning(
                "cannon_warrior_tactics", "Native choice source is unknown; Hook's Tow prediction omitted",
                code="choice_source_unknown", turn=observation.get("turn"),
                observation_id=observation.get("observation_id"), choice_id=choice.get("choice_id"),
                source_entity_id=src_eid,
            )

    board_slot_warnings: list[dict[str, Any]] = []
    if observation.get("phase") == "main_action" and type(mana_available) is int:
        slot_requirements = (
            ("CAP_106", "克罗雷船长", 3),
            ("CAP_105", "钩手拖曳", 2),
            ("CAP_102", "眺望陆地", 2),
            ("EDR_492", "鸭妈妈", 4),
        )
        seen_warn_cids: set[str] = set()
        for ent in hand:
            cid = ent.get("card_id")
            if cid in seen_warn_cids:
                continue
            cost = (ent.get("attributes") or {}).get("cost")
            if type(cost) is not int or cost > mana_available:
                continue
            for req_cid, label, needed in slot_requirements:
                if cid == req_cid and 0 < free_board_slots < needed:
                    seen_warn_cids.add(cid)
                    board_slot_warnings.append({
                        "card_id": cid,
                        "name": label,
                        "needed_free_slots": needed,
                        "free_board_slots": free_board_slots,
                        "tokens_lost_if_played_now": needed - free_board_slots,
                    })

    tactics: dict[str, Any] = {
        "deck_family": "cannon_warrior",
        "fire_spell_played_this_turn": fire_played,
        "cannoneers_on_board": cannoneers,
        "engineers_on_board": engineers,
        "crowley_on_board": crowleys,
        "southsea_captains_on_board": captains,
        "pirates_on_board": pirates,
        "hand_cannon_equipped": hand_cannon_equipped,
        "hand_cannon_durability": hand_cannon_durability,
        "cannoneer_shots_per_trigger": shots_per_trigger,
        "damage_per_cannoneer_shot": dmg_per_shot,
        "expected_volley_damage": expected_volley,
        "volley_is_random": True,
        "remaining_deck_upper_bound": _estimate_remaining_deck(observation, history),
    }
    if pending_hook_cannoneers is not None:
        tactics["pending_cannoneers_from_hook"] = pending_hook_cannoneers
        tactics["cannoneers_after_hook_resolve"] = cannoneers + pending_hook_cannoneers
    if board_slot_warnings:
        tactics["board_slot_warnings"] = board_slot_warnings
    if volcanoes:
        values = set(volcanoes.values())
        tactics["volcano_damage_now"] = next(iter(values)) if len(values) == 1 else None
        if len(volcanoes) > 1:
            tactics["volcano_damage_by_entity"] = volcanoes
    if ready_rush_ducklings > 0:
        tactics["ready_rush_ducklings"] = ready_rush_ducklings
    return tactics


class CannonWarriorV7Extension(llm_core.PolicyExtension):
    """Cannon Warrior v7 pluggable extension: deck_tactics, matchup priors, and beam fallback."""

    policy_name = POLICY_NAME
    version = VERSION
    route = ROUTE
    guidance_id = GUIDANCE_ID
    diagnostic_schema = "warrior_strategic_llm_diagnostic_v1"
    fallback_version = beam.VERSION
    selector = "cannon_warrior_v7_strategic_planner"
    default_model = DEFAULT_MODEL
    default_reasoning_effort = DEFAULT_REASONING_EFFORT
    reason_max_length = REASON_MAX_LENGTH
    deck_family = "cannon_warrior"
    requires_expected_deck_id = True

    def source_files(self) -> tuple[Path, ...]:
        return (
            Path(beam.__file__),
            Path(llm_tactical.__file__),
            Path(policy_deck_binding.__file__),
            Path(game_observation.__file__),
            Path(__file__),
        )

    def system_prompts(self) -> tuple[str, str, llm_client.UserPromptRenderer | None]:
        return SINGLE_SYSTEM_PROMPT, PLAN_SYSTEM_PROMPT, None

    def build_deck_tactics(
        self,
        policy_input: sp.PolicyInput,
        candidates: list[dict[str, Any]],
        board_tactics: dict[str, Any],
    ) -> dict[str, Any] | None:
        obs = policy_input.state["observation"]
        catalog_cards = (policy_input.state.get("card_catalog") or {}).get("cards") or []
        return build_cannon_warrior_deck_tactics(
            obs, catalog_cards, candidates, policy_input.history, board_tactics=board_tactics,
        )

    def build_fallback(self, seed: int | None) -> sp.PolicyBackend:
        return beam.WarriorBeamPolicy(seed=seed)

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
            reason=f"{self.version}: beam_fallback({tag},{failure}); {fallback.reason}",
            metadata={
                "generator_kind": "beam_fallback",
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
        return ("cannon_warrior_deck_tactics", "static_matchup_guidance")

    def descriptor_config(self, base_config: dict[str, Any]) -> dict[str, Any]:
        return policy_deck_binding.cannon_warrior_config(base_config)


class WarriorStrategicLLMPolicy(llm_core.UnifiedLLMPolicy):
    """Cannon Warrior v7 on UnifiedLLMPolicy + CannonWarriorV7Extension."""

    def __init__(self, *, extension: llm_core.PolicyExtension | None = None, **kwargs: Any) -> None:
        super().__init__(extension if extension is not None else CannonWarriorV7Extension(), **kwargs)
