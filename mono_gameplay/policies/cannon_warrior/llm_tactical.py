"""Cannon Warrior tactical LLM policy (v5) built on compact_player_view_v2."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
from typing import Any

from ... import decision_protocol_v1 as p, policy_api as sp, policy_deck_binding
from .. import compact_player_view_v2 as v2, llm_contract
from . import beam


VERSION = "cannon-warrior-pure-llm-v5-tactical"
POLICY_NAME = "warrior_llm_v5"
ROUTE = "pure_llm_v5_tactical"
GUIDANCE_ID = "cannon_warrior_static_v5"
INPUT_SCHEMA = v2.INPUT_SCHEMA

_GUIDANCE = """火炮战战术指南（v5）。当前cards文本、entities当前属性/效果、choice、完整合法options和quality是权威；补丁、动态文本、合法性或下列策略冲突时以当前请求为准，缺失信息保持未知。options是唯一动作域，每次只返回单步动作，非end_turn动作执行后会重新观察当前回合，不会跳过回合末火炮手开火。

六步决策清单：
1. 核对目标阵营与条件：任何带target的动作必须先查entities[str(target)]的controller、hp、atk与keywords。choice阶段中choice.candidates尚未进入state.me.hand，手牌条件只查state.me.hand。
2. 先算本回合确定斩杀（英雄/武器确定攻击、冲锋/可攻击随从、确定直伤），再查对手下回合公开可见致命；随机炮火/随机火山分配不计入确定斩杀。若native合法options提供穿过可见嘲讽打敌方英雄的attack且确定伤害斩杀，合法候选与斩杀优先于简化嘲讽假设。
3. 严禁友军误伤：绝对禁止对controller=="self"的友方随从施放烈火炙烤或影焰晕染（无任何例外；烈火炙烤溢出回手耗费且永久亏伤，烧己方随从必是严重负收益，切勿用单解烧友军凑自伤）。赤红深渊先造1伤再+2攻：对无divine_shield/immune的1血随从使用会直接致死，严禁误点无保护的己方1血随从当增益；点敌方1血随从前先查亡语/复生，避免触发更强召唤或放大敌方加攻亡语。
4. 同回合增伤与开火顺序：只有火炮手(1/1海盗)在英雄攻击后及回合末开火；火炮长(3/1海盗)无开火被动；小鸭子是野兽不是海盗。严格遵守：(a)先下炸药工程师/南海船长光环，再让海盗攻击或触发炮火；(b)英雄每回合仅1次攻击，持手持火炮时必须先召唤完本回合火炮手(钩手拖曳/火炮手/克罗雷/眺望陆地)并下好增伤，最后挥刀；场上0火炮手且非斩杀/紧急解场保命时保留手持火炮耐久，勿无故下现场播报员顶毁手持火炮；(c)本牌组火焰法术仅灼热裂隙、烈火炙烤、影焰晕染；对已受伤必死目标先打确定烈火炙烤，再开随机喷发火山（若尚未施放火焰法术，先烈火炙烤还能把火山3变6）。
5. 多随从分步合力交换与白板突袭：禁止孤立按“单次攻击source.atk < target.hp就是白送”跳过交换！统计当前所有可合法攻击同一敌方随从的就绪友方随从总攻击力(含炸药工程师海盗+1)：(a)小鸭子(1/1突袭)无回合末效果，只要多只随从分步合力能解掉敌方嘲讽/有效威胁（如3只1/1小鸭子分三步解3/3嘲讽），或攻击atk==0目标(零反伤存活)，必须先出第一击；(b)火炮手在合力仍打不死高血随从(如总攻2对5血嘲讽)时选end_turn保炮火，但若合力能高性价比换掉高攻致命威胁(如两个2/2换5/3或两个1/1换5/2)或打0攻怪/1血无亡语高危怪，则分步完成交换。
6. 收尾检查：优先完成正常出牌、召唤与有利交换；仅当准备选end_turn结束时，若剩余法力>=2且hero_power合法无负面联动则先叠2甲，若opp.secret_count==0且存活随从可无损打敌方英雄则先打脸，下一步再end_turn。

起手留牌与对局节奏：
- T1主动核心：火炮长、钩手拖曳、空中悍匪。起手无任何T1时全换寻找主动1-2费源，严禁在零主动随从时把赤红深渊、灼热裂隙、喷发火山、手持火炮当1-2费曲线裸留。
- T2组合留牌(需已有至少1张T1)：可留炸药工程师；已有火炮长/钩手拖曳或后手有T1海盗时留手持火炮；已有两张1费海盗或1费海盗+钩手拖曳时可留南海船长；后手有T1+手持火炮完整链时可留克罗雷。破链灾星霍格、突牙、眺望陆地、现场播报员、烈火炙烤起手必换。
- 前3回合全力抢第一波场面；已有>=3个随从持续场攻且面对清场叠甲慢速态势时，保留第二张炸药工程师、克罗雷或火炮耐久防单张AOE打空。

机械闭合短例：
- conditions: Fire spell先手使Volcano 3→6且只有该顺序确定斩杀；choice: 先Fire spell；reason: 保留唯一确定斩杀线。
- conditions: 敌方空场、英雄或存活随从可合法无损打脸 vs end_turn；choice: 先attack敌方英雄；reason: 造成确定伤害且随从存活后回合末照常开火。
- conditions: 仅两个1/1火炮手面对3/5嘲讽(合力总攻2<5，无hero_power)；choice: end_turn；reason: 合力无法击杀嘲讽，保留火炮手结算炮火。
- conditions: 三只可攻击1/1突袭小鸭子面对敌方3/3嘲讽(合力总攻3>=3)；choice: 先派一只小鸭子attack该嘲讽；reason: 分三步合力解掉3/3嘲讽保护鸭妈妈，不误判为单次白送。
- conditions: 仅剩end_turn与hero_power(剩2费，场上有火炮手)；choice: hero_power；reason: 单步先叠2甲不跳过回合末炮火，下一步再end_turn。
- conditions: 烈火炙烤合法target的entities[str(target)].controller=="self"；choice: 绝不选该烈火炙烤；reason: 绝对禁止烧死或伤害己方随从。"""

SYSTEM_PROMPT = f"{_GUIDANCE}\n\n{v2.SYSTEM_PROMPT}"
SYSTEM_PROMPT_SHA256 = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()
SYSTEM_PROMPT_BYTES = len(SYSTEM_PROMPT.encode("utf-8"))


class WarriorTacticalLLMPolicy(beam.WarriorBeamPolicy):
    """Cannon Warrior tactical LLM policy using pure compact_player_view_v2."""

    def __init__(
        self,
        *,
        seed: int | None = None,
        endpoint: str | None = None,
        model: str = v2.DEFAULT_MODEL,
        reasoning_effort: str | None = None,
        max_output_tokens: int = v2.DEFAULT_MAX_OUTPUT_TOKENS,
        timeout_ms: int = v2.DEFAULT_TIMEOUT_MS,
        transport: v2.Transport | None = None,
        diagnostics_dir: Path | None = None,
        evidence_provider: v2.EvidenceProvider | None = None,
    ) -> None:
        super().__init__(seed=seed)
        p.require(
            type(timeout_ms) is int and 100 <= timeout_ms <= v2.MAX_TIMEOUT_MS,
            "INVALID_REQUEST",
            f"timeout_ms must be in 100..{v2.MAX_TIMEOUT_MS}.",
        )
        resolved_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else v2.default_reasoning_effort_for_model(model)
        )
        v2.validate_reasoning_effort_for_model(model, resolved_effort)
        p.require(
            type(max_output_tokens) is int and 1 <= max_output_tokens <= v2.MAX_OUTPUT_TOKENS_LIMIT,
            "INVALID_REQUEST",
            f"max_output_tokens must be in 1..{v2.MAX_OUTPUT_TOKENS_LIMIT}.",
        )
        resolved_endpoint = endpoint if endpoint is not None else v2.default_endpoint_for_model(model)
        self.endpoint = resolved_endpoint
        self.model = model
        self.reasoning_effort = resolved_effort
        self.max_output_tokens = max_output_tokens
        self.timeout_ms = timeout_ms
        self.evidence_provider = evidence_provider
        self.client = v2.CompactResponsesClient(
            resolved_endpoint,
            model,
            system_prompt=SYSTEM_PROMPT,
            reasoning_effort=resolved_effort,
            max_output_tokens=max_output_tokens,
            diagnostic_schema="warrior_tactical_llm_diagnostic_v1",
            transport=transport,
            diagnostics_dir=diagnostics_dir,
        )

    def descriptor(self) -> sp.PolicyDescriptor:
        digest = hashlib.sha256()
        digest.update(Path(beam.__file__).read_bytes())
        digest.update(Path(v2.v1.__file__).read_bytes())
        digest.update(Path(v2.__file__).read_bytes())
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
            "selector": "llm_compact_player_view_v2_with_tactical_guidance",
            "input_schema": INPUT_SCHEMA,
            "max_input_bytes": v2.MAX_INPUT_BYTES,
            "system_prompt_sha256": SYSTEM_PROMPT_SHA256,
            "system_prompt_bytes": SYSTEM_PROMPT_BYTES,
            "guidance": GUIDANCE_ID,
            "evidence_source": (
                "injected" if self.evidence_provider is not None else "adapter_snapshot"
            ),
            "fallback": beam.VERSION,
        }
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
        try:
            evidence = self.evidence_provider(policy_input) if self.evidence_provider else None
            request = v2.build_compact_request(
                policy_input,
                candidates,
                adapter_evidence=evidence,
            )
            candidate_id, reason, latency_ms = self.client.select_compact(
                policy_input,
                request,
                tag=tag,
                timeout_ms=call_budget_ms,
            )
        except v2.LLMSelectionError as error:
            return self._fallback(policy_input, tag=tag, failure=error.code)
        except p.DecisionError as error:
            return self._fallback(policy_input, tag=tag, failure=error.code)
        return sp.PolicyDecision.act(
            candidate_id,
            reason=(
                f"{VERSION}: llm({tag}) {latency_ms:.0f}ms "
                f"-> {candidate_id}: {reason}"
            ),
            metadata={
                "generator_kind": "llm",
                "route": "primary_compact_selection",
                "model": self.model,
                "reasoning_effort": self.reasoning_effort,
                "max_output_tokens": self.max_output_tokens,
                "latency_ms": round(latency_ms, 1),
                "input_schema": INPUT_SCHEMA,
                "candidate_count": len(candidates),
                "input_bytes": request.input_bytes,
            },
        )
