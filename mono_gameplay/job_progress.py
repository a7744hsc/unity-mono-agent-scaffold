"""Local streaming terminal timeline for bounded jobs."""

from contextvars import ContextVar
from datetime import datetime
import json
import os
from pathlib import Path
import secrets
import sys
import time
import unicodedata

from . import lab_logging
from .decision_protocol_v1 import DecisionError
from .private_store import private_directory

CURRENT = ContextVar("strategy_terminal_progress", default=None)
DEFAULT_LEVEL = "info"
WARNING_EVENTS = frozenset({
    "lifecycle_failed", "model_failed", "notify_failed", "session_stopped", "schema_or_payload_error",
})
INFO_EVENTS = frozenset({
    "run_start", "run_done", "model_wait",
    "lifecycle_action_start", "lifecycle_action_done",
    "step_dispatch", "step_result", "step_skipped", "match_terminal",
    "settlement_start", "settlement_done",
})
LIFECYCLE_ACTIONS = frozenset({
    "idle-reconnect", "practice-modes", "practice-adventure", "practice-enter",
    "practice-deck", "practice-opponent", "practice-start",
    "practice-back",
    "practice-normal-mode",
})
LABELS = {
    "run_start": "启动", "service_check": "服务检查", "service_ready": "服务可达",
    "prepare_start": "校验构件", "prepare_ready": "构件就绪", "lifecycle_start": "阶段开始",
    "lifecycle_done": "阶段结束", "lifecycle_failed": "阶段失败", "resume_start": "续接检查",
    "lifecycle_action_start": "准备菜单操作", "lifecycle_action_done": "菜单操作结果",
    "resume_ready": "续接就绪", "session_start": "对局控制", "capture_start": "采集",
    "capture_retry": "本地重采", "probe_released": "本次探针已释放", "observation": "局面", "opponent_wait": "等待对手",
    "model_request": "请求策略", "model_response": "策略返回", "model_failed": "策略失败",
    "model_retry": "新局面再决策", "model_wait": "策略等待", "step_preflight": "动作复验",
    "step_dispatch": "准备执行（尚未确认派发）", "step_result": "动作结果", "step_skipped": "跳过后续动作",
    "plan_result": "计划结果", "notify_start": "发送反馈", "notify_retry": "重传通知",
    "notify_ack": "反馈已确认", "notify_failed": "反馈未确认", "match_terminal": "终局",
    "session_stopped": "控制已停止", "session_done": "对局记录完成",
    "settlement_start": "正常结算", "settlement_done": "结算完成", "run_done": "退出",
    "debug_evidence": "内部调试状态", "debug_source": "原始状态记录",
}
FIELDS = {
    "mode": "模式", "records": "记录", "progress_file": "进度记录", "scope": "范围",
    "stage": "阶段", "status": "状态", "code": "原因码", "message": "说明",
    "session_id": "会话", "match_id": "对局", "decision_seq": "决策序号", "request_id": "请求",
    "turn": "回合", "phase": "阶段", "hand": "手牌数", "self_board": "本方场面",
    "opponent_board": "对方场面", "mana": "可用法力", "candidates": "候选数",
    "attempt": "尝试", "limit": "上限", "budget_ms": "预算ms", "elapsed_ms": "耗时ms",
    "actions": "动作数", "execution_mode": "执行方式", "step": "步骤", "action": "动作",
    "outcome": "结果", "notification": "通知", "event_id": "事件", "wait_ms": "等待ms",
    "duration_ms": "耗时ms", "synthetic": "合成演示",
    "dispatches": "实际派发次数", "self_health": "本方英雄生命", "opponent_health": "对方英雄生命",
    "observation_id": "快照", "log_level": "日志级别",
    "source": "原始记录", "sha256": "证据hash", "evidence": "调试记录",
    "internal_state": "内部状态", "native_error": "原生错误", "reason": "原因",
}
VALUES = {
    "synthetic": "合成演示（不连接游戏）", "live": "实机普通练习",
    "resume": "续接已记录对局", "continue_unstarted": "续接首次决策前的开局",
    "mulligan": "起手", "choice": "必选", "main_action": "本方行动",
    "opponent_turn": "对方回合", "terminal": "终局",
    "effect_confirmed": "效果已确认", "commit_confirmed": "提交已确认（不等于牌效全部结束）",
    "not_dispatched": "未派发", "effect_unknown": "效果未知，禁止重发",
    "cleanup_unconfirmed": "清理未确认，禁止继续", "skipped": "未执行",
    "completed": "完成", "interrupted": "中断", "stopped": "停止", "act": "执行",
    "no_effect": "未派发／无效果",
    "wait": "等待", "stop": "停止", "single": "单步", "validated_sequence": "逐步验证序列",
    "execution_report": "执行反馈", "match_end": "终局通知",
    "win": "胜", "loss": "负", "draw": "平",
}
STAGES = {
    "connection": "内部连接状态", "idle-reconnect": "正常重连", "scene": "当前场景",
    "practice-modes": "其他模式", "practice-adventure": "冒险模式", "practice-scene": "普通练习检查",
    "practice-enter": "进入练习", "practice-deck": "保留合法套牌并展示对手",
    "practice-opponent": "选择普通练习对手", "practice-start": "正常开局",
    "practice-binding": "绑定新对局", "mulligan-readiness": "等待起手就绪",
    "practice-back": "从闲置传统菜单正常返回主界面",
    "practice-normal-mode": "通过正常选择处理器切到普通练习",
}


def emit(event, **fields):
    reporter = CURRENT.get()
    if reporter is not None:
        reporter.emit(event, **fields)


def safe_text(value):
    text = str(value)
    return "".join(f"\\u{ord(char):04x}" if unicodedata.category(char).startswith("C") or char in "\u2028\u2029"
                   else char for char in text)


def action_summary(action, frame):
    names = {row["card_id"]: row["name"] for row in frame.catalog["cards"]}
    entities = {row["entity_id"]: row for row in frame.observation["entities"]}

    def entity(entity_id):
        row = entities.get(entity_id)
        name = row.get("effective_name", names.get(row["card_id"], row["card_id"])) if row else "实体"
        return f"{name} (#{entity_id})"

    kind = action["kind"]
    if kind == "end_turn":
        return "结束回合"
    if kind == "mulligan":
        ids = action["replace_entity_ids"]
        return f"起手全留 (choice #{action['choice_id']})" if not ids else \
            "换牌 " + ", ".join(entity(entity_id) for entity_id in ids)
    if kind == "choose":
        return f"选择 (choice #{action['choice_id']}) " + ", ".join(entity(entity_id) for entity_id in action["entity_ids"])
    verb = {"play_minion": "打出随从", "play_weapon": "装备武器", "play_location": "打出场地",
            "activate_location": "激活场地", "attack": "攻击", "cast_spell": "施放法术", "hero_power": "英雄技能"}[kind]
    result = verb + " " + entity(action["source_entity_id"])
    if action.get("target_entity_id") is not None:
        result += " -> " + entity(action["target_entity_id"])
    if kind in ("play_minion", "play_location"):
        placement = action["placement"]
        if placement.get("side", "self") == "opponent":
            result += " [敌方战场]"
        result += " [最右侧]" if placement["mode"] == "rightmost" else " [置于 " + entity(placement["entity_id"]) + " 之前]"
    return result


class Timeline:
    def __init__(self, directory, mode="text", *, level=None, stream=None, clock=time.monotonic):
        if mode not in ("text", "json", "off"):
            raise ValueError("Unknown terminal progress mode.")
        resolved_level = lab_logging.current_level() if level is None else level
        if resolved_level not in ("debug", "info", "warning"):
            raise ValueError("Unknown terminal log level.")
        self.directory, self.mode = Path(directory), mode
        self.display_level = resolved_level
        # Keep `self.level` within ("debug", "info") so receipt-locked `decision_debug.Trace` stays compatible.
        self.level = "debug" if resolved_level == "debug" else "info"
        self.stream = sys.stderr if stream is None else stream
        self.clock, self.started = clock, clock()
        self.sequence, self.token, self.file = 0, None, None
        self.path = self.directory / ("progress-" + secrets.token_hex(8) + ".jsonl")

    def __enter__(self):
        private_directory(self.directory)
        fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        self.file = os.fdopen(fd, "w", encoding="utf-8", buffering=1)
        self.token = CURRENT.set(self)
        return self

    def __exit__(self, *_):
        CURRENT.reset(self.token)
        self.file.close()

    def emit(self, event, **fields):
        self.sequence += 1
        level = "warning" if event in WARNING_EVENTS else "info" if event in INFO_EVENTS else "debug"
        record = {"schema": 1, "seq": self.sequence, "level": level, "time": datetime.now().astimezone().isoformat(timespec="seconds"),
                  "elapsed_ms": round((self.clock() - self.started) * 1000), "event": event, **fields}
        encoded = json.dumps(record, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        try:
            self.file.write(encoded + "\n")
            self.file.flush()
            if lab_logging.LEVELS[level] < lab_logging.LEVELS[self.display_level]:
                return
            if self.mode == "json":
                print(encoded, file=self.stream, flush=True)
            elif self.mode == "text":
                detail = []
                for key, value in fields.items():
                    if key == "stage":
                        value = STAGES.get(value, value)
                    elif isinstance(value, str) and key in ("mode", "phase", "outcome", "status", "execution_mode", "notification"):
                        value = VALUES.get(value, value)
                    detail.append(f"{FIELDS.get(key, key)}={safe_text(value)}")
                elapsed = record["elapsed_ms"] / 1000
                print(f"[{record['time'][11:19]} +{elapsed:6.1f}s] {level.upper()} {LABELS.get(event, event)}"
                      + (" | " + " | ".join(detail) if detail else ""), file=self.stream, flush=True)
        except (OSError, UnicodeError) as error:
            raise DecisionError("job_progress_write", "Progress output could not be saved or displayed; controller stopped.") from error
