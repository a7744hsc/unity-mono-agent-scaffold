# 策略提示词消融与公开基准说明

本目录保存火炮战提示词消融（Prompt Ablation）实验模板与公开基准说明，**不包含任何私人对局原始日志或模型请求回执**。

## 目录结构

```text
benchmark/
└── prompts/
    └── cannon-warrior/
        ├── minimal-control.md                            # 极简格式对照提示（不含套牌打法指导）
        ├── minimal-six-examples.md                       # 极简正文 + 6 道机制短例
        ├── minimal-six-examples-next-turn-plan.md.jinja  # warrior_llm_v8 双角色 Jinja2 模板
        ├── refactor-candidate.md                         # 五层结构化精简候选提示
        └── README.md                                     # 提示词消融设计与对照说明
```

## 公开脱敏评测集（`fixtures/`）

离线评测入口 [`tools/evaluate_policy_benchmark.py`](../tools/evaluate_policy_benchmark.py) 默认读取已提交的公开脱敏／合成数据集：

- **`fixtures/cannon_warrior_policy_benchmark.jsonl.gz`（38 题）**：涵盖 `classic_mechanics`（12）、`v4_guardrail`（6）、`diamond_dev`（14）、`diamond_heldout`（6），按首步合法候选判分。
- **`fixtures/arena_policy_benchmark.synthetic.jsonl.gz`（4 题，`--suite arena_mechanics`）**：竞技场合成机制题库，覆盖连续抉择强化斩杀、复生分伤、亡语触发时机与伤害亡语前先攻击。

若在本地自建扩展测试集，请按 `.gitignore` 约定放在 `benchmark/llm-tests/<类型>/{inputs,runs}/` 或 `local/` 下，切勿强制提交原始对局记录。执行命令详见 [`docs/testing.md`](../docs/testing.md)。
