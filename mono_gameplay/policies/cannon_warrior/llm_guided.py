"""Guided Cannon Warrior policy layered on the compact V3 evidence boundary."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
from pathlib import Path
import time
from typing import Any

from ... import decision_protocol_v1 as p, policy_api as sp
from ... import lab_logging, private_store
from . import llm_compact as compact


VERSION = "cannon-warrior-pure-llm-v4-guided"
POLICY_NAME = "warrior_llm_v4"
ROUTE = "pure_llm_v4_guided"

_GUIDANCE = """火炮战静态指南。当前cards文本、entities当前属性/效果、choice、完整合法options和quality是权威；补丁、动态文本、合法性或下列策略冲突时以当前请求为准，缺失信息保持未知。options是唯一动作域。

五步决策清单：
1. 逐项核对当前条件是否已满足，不凭牌名、职业或隐藏信息补事实。
2. 先计算当前确定斩杀，再检查对手下回合公开可见的立即致命。
3. 比较确定收益：条件已满足的确定性消灭通常优于低攻击随从fight-to-death，尤其面对高攻、嘲讽或复生威胁；斩杀、保命或等价更优动作可以覆盖。
4. 检查同回合顺序增益：若当前文本确认Fire spell可使Erupting Volcano从3变6，且该顺序对当前斩杀/解场更优，先火焰法术再地标；不要把兼具英雄攻击、自伤联动或火山增伤的法术只当AOE。
5. 结束回合前比较合法攻击与end_turn。合法攻击不等于必须攻击；按斩杀、保命、关键交换和存活随从的回合末/后续价值选择。Hand Cannon在场时评估英雄攻击；face不是无条件动作。

核心规则：
- 这是前期争节奏、中期集中火炮爆发的快攻/中速组合技。默认保留火炮长和低费曲线；有后续时保留炸药工程师。默认换掉突牙、克罗雷等高费牌，除非后手已有曲线或公开状态支持。
- 手持火炮在英雄攻击后触发所有火炮手。克罗雷增加开火并召唤火炮手；炸药工程师增加友方海盗每次伤害。通常先部署确定增伤/额外开火来源，再触发炮火。
- 1/1火炮手攻击后必死且无斩杀、保命或关键交换时，通常end_turn以保留火炮手并结算回合末炮火；不要因attack合法连续撞高血随从。
- 随从合法攻击敌方英雄通常不受反击；若当前状态没有自伤/死亡效果，face后仍存活并结算回合末炮火，不要把face误判成牺牲。
- 随机炮火不能当确定斩杀；分开计算英雄/武器确定伤害与炮火范围。若native合法options提供穿过可见嘲讽的face且确定伤害斩杀，合法候选与斩杀优先于简化嘲讽假设。
- 灼热裂隙会伤害全场并增加英雄攻击，避免误杀关键火炮手。烈火炙烤只能伤害受伤随从，按当前生命计算溢出伤害回手。突牙要求同回合四个不同友方角色受伤。
- 抽牌/发现/生成前检查手牌空位；召唤前检查场面空位。对快攻优先生存，对控制避免一次铺光，镜像优先处理火炮/增伤/武器链；不得仅凭职业编造对手套牌。

机械闭合短例：
- conditions: 当前文本确认Fire spell先手使Volcano 3→6，且只有该顺序达到确定斩杀；choice: 先Fire spell；reason: 保留唯一确定斩杀线。
- conditions: 敌方空场、英雄6攻、存活Cannoneer、合法options只有face或end；choice: face；reason: 使用确定攻击并触发炮火，不能浪费为end。
- conditions: 仅end_turn或两个1/1 Cannoneer撞5血随从，且无斩杀/保命/关键交换；choice: end_turn；reason: 保留火炮手并结算炮火。"""

SYSTEM_PROMPT = f"{_GUIDANCE}\n\n{compact.SYSTEM_PROMPT}"
SYSTEM_PROMPT_SHA256 = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()
SYSTEM_PROMPT_BYTES = len(SYSTEM_PROMPT.encode("utf-8"))


class _GuidedPromptTransport:
    def __init__(
        self,
        transport: compact.llm.Transport,
        reasoning_effort: str,
    ) -> None:
        self.transport = transport
        self.reasoning_effort = reasoning_effort

    def __call__(self, payload: dict[str, Any], timeout_seconds: float) -> dict[str, Any]:
        try:
            system_text = payload["input"][0]["content"][0]
        except (KeyError, IndexError, TypeError) as error:
            raise compact.llm.LLMSelectionError(
                "invalid_payload",
                "Compact client did not produce the expected system prompt slot.",
            ) from error
        p.require(
            system_text.get("type") == "input_text"
            and system_text.get("text") == compact.SYSTEM_PROMPT,
            "INVALID_REQUEST",
            "Guided V4 requires the unchanged compact V3 system contract.",
        )
        system_text["text"] = SYSTEM_PROMPT
        payload["reasoning"] = {"effort": self.reasoning_effort}
        return self.transport(payload, timeout_seconds)


class GuidedCompactResponsesClient(compact.CompactResponsesClient):
    def __init__(
        self,
        endpoint: str,
        model: str,
        reasoning_effort: str,
        *,
        transport: compact.llm.Transport | None = None,
        diagnostics_dir: Path | None = None,
    ) -> None:
        super().__init__(
            endpoint,
            model,
            transport=transport,
            diagnostics_dir=diagnostics_dir,
        )
        self.reasoning_effort = reasoning_effort
        self.transport = _GuidedPromptTransport(
            self.transport,
            reasoning_effort,
        )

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
        error: compact.llm.LLMSelectionError | None,
    ) -> None:
        if self.diagnostics_dir is None:
            return
        path = self.diagnostics_dir / (
            f"llm-call-{policy_input.decision_seq:06d}-{time.time_ns()}.json"
        )
        record = {
            "schema_version": "warrior_guided_llm_diagnostic_v1",
            "status": "failed" if error is not None else "completed",
            "decision_seq": policy_input.decision_seq,
            "phase": policy_input.state["observation"].get("phase"),
            "uncertainty_tag": tag,
            "endpoint": self.endpoint,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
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
                "warrior_guided_llm",
                "failed to persist LLM diagnostic",
                error_type=type(diagnostic_error).__name__,
                error_message=str(diagnostic_error),
                decision_seq=policy_input.decision_seq,
            )


def _rewrite_identity(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace(compact.VERSION, VERSION).replace(
            "pure_llm_v3_compact",
            ROUTE,
        )
    if isinstance(value, dict):
        return {key: _rewrite_identity(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite_identity(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_rewrite_identity(item) for item in value)
    return value


class WarriorGuidedLLMPolicy(compact.WarriorCompactLLMPolicy):
    """Use V3's compact evidence closure with fixed Cannon Warrior guidance."""

    def __init__(
        self,
        *,
        seed: int | None = None,
        endpoint: str = compact.llm.DEFAULT_ENDPOINT,
        model: str = compact.llm.DEFAULT_MODEL,
        reasoning_effort: str = "none",
        timeout_ms: int = compact.llm.DEFAULT_TIMEOUT_MS,
        transport: compact.llm.Transport | None = None,
        diagnostics_dir: Path | None = None,
        evidence_provider: compact.EvidenceProvider | None = None,
    ) -> None:
        p.require(
            reasoning_effort in sp.LLM_REASONING_EFFORTS,
            "INVALID_REQUEST",
            f"reasoning_effort must be one of {sp.LLM_REASONING_EFFORTS}.",
        )
        super().__init__(
            seed=seed,
            endpoint=endpoint,
            model=model,
            timeout_ms=timeout_ms,
            transport=transport,
            diagnostics_dir=diagnostics_dir,
            evidence_provider=evidence_provider,
        )
        self.reasoning_effort = reasoning_effort
        self.client = GuidedCompactResponsesClient(
            endpoint,
            model,
            reasoning_effort,
            transport=transport,
            diagnostics_dir=diagnostics_dir,
        )

    def descriptor(self) -> sp.PolicyDescriptor:
        base = super().descriptor()
        digest = hashlib.sha256()
        digest.update(base.artifact_sha256.encode("ascii"))
        digest.update(Path(__file__).read_bytes())
        config = deepcopy(base.config)
        config.update({
            "selector": "llm_compact_evidence_closed_player_view_with_static_guidance",
            "system_prompt_sha256": SYSTEM_PROMPT_SHA256,
            "system_prompt_bytes": SYSTEM_PROMPT_BYTES,
            "guidance": "cannon_warrior_static_v3",
            "reasoning_effort": self.reasoning_effort,
        })
        return sp.PolicyDescriptor(
            name=POLICY_NAME,
            version=VERSION,
            backend_kind=base.backend_kind,
            artifact_sha256=digest.hexdigest(),
            config=config,
        )

    def decide(self, policy_input: sp.PolicyInput) -> sp.PolicyDecision:
        decision = super().decide(policy_input)
        metadata = _rewrite_identity(decision.metadata)
        metadata.update({
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
        })
        return replace(
            decision,
            reason=_rewrite_identity(decision.reason),
            metadata=metadata,
        )
