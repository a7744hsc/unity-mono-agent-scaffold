# 文档总索引

本目录汇总项目的**三层桥接架构设计、开发方法论、决策协议接口规范与离线策略资料**。

## 1. 桥接架构与开发方法论

- [项目首页（README）](../README.md)：设计边界、跨平台说明与快速上手
- [Agent 开发与安全规范（AGENTS.md）](../AGENTS.md)：零 JIT Hook 铁律、自建靶机边界与 `op=0..4` 预检纪律
- **[V3 桥接架构与新通道开发指南](bridge-v3-guide.md)**：三层运行栈、CModule 双邮箱抢占、`Profile.demo.g.cs` 元数据生成、`bridge.probe` 反射探针与新增 C# 通道 SOP
- **[Game Truth 与 WAL 动作租约恢复设计](state-authority.md)**：双权威模型、`action_leases` 与 `op=4` 三态幂等结案
- [工具链与本地构建说明](tooling.md)：`offline_il` 固定版本 `.NET SDK / ILSpyCmd` 与 Mono 运行库配置
- [测试分层指南](testing.md)：`targeted / fast / contract / owned / full`
- [模块命名规范](naming-conventions.md)：职责命名与协议版本边界

## 2. 决策协议与 LLM 接口契约

- [决策协议 v1 规范](decision-protocol-v1.md) 与 [v1 JSON Schema](decision-protocol-v1.schema.json)
- [决策协议 v2 设计](decision-protocol-v2-design.md)、[v2 运行时契约](decision-protocol-v2-runtime.md) 与 [v2 JSON Schema](decision-contract-v2.schema.json)
- [合成协议消息示例](strategy-api/examples/)
- [紧凑玩家视角 LLM 输入／输出 Schema](llm-policy.schema.json)

## 3. 回合制卡牌规则与策略评测背景

- [公开评测集与提示词消融说明](../benchmark/README.md)
- [回合制卡牌机制与策略边界参考](hearthstone-game-knowledge.md)
- [竞技场曲线与选牌评估模型参考](arena-draft-strategy.md)
