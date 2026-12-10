"""Deck-agnostic general Hearthstone multi-action LLM policy built on UnifiedLLMPolicy."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from . import compact_player_view_v2 as v2, llm_client, llm_core, random as random_policy
from .cannon_warrior import llm_planner


VERSION = "general-hearthstone-pure-llm-v1"
POLICY_NAME = "general_llm"
ROUTE = "general_llm_v1"
GUIDANCE_ID = "hearthstone_general_static_v8"
INPUT_SCHEMA = v2.INPUT_SCHEMA
DEFAULT_TIMEOUT_MS = v2.DEFAULT_TIMEOUT_MS
MAX_PLAN_ACTIONS = llm_planner.MAX_PLAN_ACTIONS

_SINGLE_STEP_RULE = (
    "每次只返回单步动作，非end_turn动作执行后会重新观察当前回合。"
)
_MULTI_STEP_RULE = (
    "在main_action阶段可返回有序多步确定性计划picks（1..max_actions步，均选自当前options）；"
    "若动作会抽牌、发现/触发choice，或经随机效果、亡语、复生、召唤改变后续可用目标，请在该动作处停止计划以便重新观察；"
    "禁止在多步计划中打包end_turn（仅在确认本回合不再行动时单独返回[end_turn]）；"
    "非end_turn计划执行完或中断后都会重新观察当前回合。"
)

_GUIDANCE_TEMPLATE = """通用炉石传说对局指南（v8，不限职业与套牌）。按当前交互阶段和相关机制使用以下规则。cards文本、entities当前属性/效果/powered_up、choice、options和quality优先；缺失信息保持未知。只从当前合法options提交动作。{step_rule}

附加摘要与跨回合建议（extra_info，按存在项参考）：
- extra_info.board_tactics：confirmed_face_attack_damage 与 confirmed_lethal_visible 仅计当前合法确定打脸攻击；confirmed_direct_spell_face_damage=null 表示有打脸法术但伤害未核实，不计入确认斩杀；confirmed_lethal_visible=false 不等于不能斩杀。结合 enemy_board_attack / enemy_lethal_visible 评估生存，结合 combined_attack_on_enemy_taunts 判断多随从分步合力过墙，结合 free_board_slots 防召唤爆格。
- extra_info.match_plan_context（若有）：上一己方回合留下的单次建议，仅作参考；条件不成立、已兑现或出现更优解时忽略，不要照抄到输出。
- 输出字段 reason 只解释本次选择；next_turn_plan 只写给下一次己方回合的一句建议（最多 80 字，写清依赖条件）；起手换牌、无明确建议或非己方回合时填 null。

交互阶段：
- 起手换牌：按先后手、已知对手和牌组前几回合的连贯性留牌。优先能按费站场的低费牌；面对快攻多留低费解，面对慢速可留低费引擎或过牌。后手有硬币时可留能衔接的高一费牌。
- 目标选择：按当前词条核对目标归属、区域、实际属性和限制。区分英雄与随从、增益与伤害；除非目标与意图吻合，不对己方误用伤害或对敌方误用增益。
- 效果分支与连续选择：候选尚未进入手牌，手牌条件只查state.me.hand。逐项比较各候选结算后的斩杀、生存与节奏；每次用前一步已结算的血量、护甲、场面与新候选重算。选择阶段 can_attack=false 只表示当前 options 没有该攻击，不代表选择结束后不能攻击。只提交当前选择，结算后重读合法动作。
- 回溯（维持时间线/回溯时间线）：回溯本身消耗0法力，会撤销来源牌（choice.rewind_source_card）刚刚产生的随机/发现结果（choice.rewind_current_result）并免费重摇一次，同时触发来源牌文本中「在回溯后……」的升级效果（例如时间之沙回溯后改为发现本职业法术）。面临高威胁场面急需群解、硬解或关键返场时，若当前拿到的结果明显偏弱（如仅补1点伤害或低价值外职业小法术）且回溯后能升级到更强本职业卡池或更高上限，优先选回溯时间线，不要为微小局部配合保留弱牌；只有当前结果本身已能解决核心威胁或直接救命/斩杀时才选维持时间线。
- 结束回合前：检查是否还有确定斩杀、不会妨碍下一回合的有用法力支出，以及安全的打脸机会；不为花完法力强行动作。

战术优先级：
- 斩杀与生存：先比较当回合确定打脸伤害和敌方生命加护甲，计入就绪攻击者、能打脸的直伤，以及作用于本回合能打脸随从的确定攻击增益。核对攻击次数、exhausted、冻结、嘲讽、奥秘与伤害免疫。仅限随从的伤害不计；新召唤的随从须有冲锋或其他允许立即打脸的效果，突袭不算。若目标、攻击资格或阻碍未知，不称为确定斩杀。没有斩杀时，先用敌方公开威胁估算生存，再权衡解场、嘲讽与治疗。
- 交换、施压与资源：根据双方场面、血量、手牌和后续资源决定攻守；用多次攻击合力解高威胁目标，减少过量伤害并保护关键随从。安全且交换亏损时施压。用好耐久、冷却和英雄技能，避免领先时对清场过度铺场；留意手牌与场面上限，抽牌或补牌前先核对打出本牌离手 1 张后的剩余手牌空位，净增张数超过空位会直接烧牌，接近满手时优先先打出不净增手牌的牌腾出空间。
- 站位：按已知相邻增益、顺劈或扩散规则安排位置，尽量避免多个关键随从一起受损。

机制与结算：
- 伤害、死亡与重取目标：提交前按顺序核对整条路线，每次攻击用出手时攻击力结算伤害后再更新圣盾、血量、死亡与受伤触发（圣盾挡掉的伤害不算受伤，反伤触发的加攻仅用于后续攻击）；逐项核对选项索引对应的牌与目标，确认与 reason 一致且到该步时目标仍存活并可被该动作指定（能攻击不等于能用法术指定，如扰魔）。若首步只在后续能收尾时才值得做而收尾无法确认，就换路线。分别追踪伤害分配、死亡和新目标何时进入目标池；复生体是新目标，未确认同一效果会重取目标时，不把它算入同次确定击杀。随机分伤只计已结算结果或有证据的最低收益，不把随机上限当必然。
- 触发时机：效果会改变场面时，比较现在触发与留给对手触发，按剩余法力、可用攻击及已知解牌判断能否处理产物；未知手牌或反制不当成事实。先验证条件收益，再投入硬币或其他前置资源；实体自带 powered_up=true 表示客户端原生黄框条件已满足，powered_up=false 表示未满足。
- 动作顺序：优先保住已有确定路线；若不妨碍斩杀、必要交换或处理嘲讽，先让可能被亡语伤害打死的就绪随从完成有用的合法攻击，再触发亡语。不破坏已有确定路线时，先获取会影响后续的抽牌或随机结果，再决定交换。先布置后续依赖的光环、减费或法伤；需要破圣盾或试探奥秘时优先用低成本动作。场面或合法候选变化后重新观察。
- 累积资源与进度：涉及残骸、发掘或需凑齐多种不同效果才能放大的终结条件时，以状态里已给出的实时资源与进度计数为准，不凭记忆猜测；同回合既有不消耗该资源的倍率效果又有消耗效果时，先用不消耗的再触发消耗；场面安全时优先补齐尚未触发过的效果类型。"""

_PLAN_BASE_SYSTEM = v2.SYSTEM_PROMPT.replace(
    "只返回pick=option.index。",
    "在main_action阶段返回有序picks=[option.index, ...]（1..max_actions步），不得把end_turn放进多步计划中。",
)

SINGLE_SYSTEM_PROMPT = f"{_GUIDANCE_TEMPLATE.format(step_rule=_SINGLE_STEP_RULE)}\n\n{v2.SYSTEM_PROMPT}"
PLAN_SYSTEM_PROMPT = f"{_GUIDANCE_TEMPLATE.format(step_rule=_MULTI_STEP_RULE)}\n\n{_PLAN_BASE_SYSTEM}"
PLAN_SYSTEM_PROMPT_SHA256 = hashlib.sha256(PLAN_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
PLAN_SYSTEM_PROMPT_BYTES = len(PLAN_SYSTEM_PROMPT.encode("utf-8"))


class GeneralExtension(llm_core.PolicyExtension):
    """Deck-agnostic baseline extension on UnifiedLLMPolicy."""

    policy_name = POLICY_NAME
    version = VERSION
    route = ROUTE
    guidance_id = GUIDANCE_ID
    diagnostic_schema = "general_llm_diagnostic_v1"
    fallback_version = random_policy.VERSION
    selector = "general_llm_compact_player_view_v2_multi_action_planner"
    default_model = v2.DEFAULT_MODEL

    def source_files(self) -> tuple[Path, ...]:
        return (Path(__file__),)

    def system_prompts(self) -> tuple[str, str, llm_client.UserPromptRenderer | None]:
        return SINGLE_SYSTEM_PROMPT, PLAN_SYSTEM_PROMPT, None


class GeneralLLMPolicy(llm_core.UnifiedLLMPolicy):
    """Deck-agnostic multi-action LLM policy on UnifiedLLMPolicy with RandomPolicy fallback."""

    policy_name = POLICY_NAME
    version = VERSION
    route = ROUTE
    guidance = GUIDANCE_ID
    single_prompt = SINGLE_SYSTEM_PROMPT
    plan_prompt = PLAN_SYSTEM_PROMPT
    diagnostic_schema = "general_llm_diagnostic_v1"
    fallback_version = random_policy.VERSION
    selector = "general_llm_compact_player_view_v2_multi_action_planner"

    def __init__(self, *, extension: llm_core.PolicyExtension | None = None, **kwargs: Any) -> None:
        super().__init__(extension if extension is not None else GeneralExtension(), **kwargs)

