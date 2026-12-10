# Game Truth 与统一恢复权威设计

## 1. 双权威边界

系统将状态划分为两个互不替代的权威来源：

1. **Game Truth（当前状态权威）**：通过 `BridgeRuntime` 执行无状态双读（`read.connection` + `read.scaffold_state`），只回答「靶机现在处于什么状态」，永不发送状态修改指令，也不受未决动作租约阻塞。
2. **Action Journal（历史动作权威）**：SQLite WAL 数据库 `control-state.sqlite` 中的 `action_leases` 与 `reconciliation_events` 表，加上每条请求不可变的 `.result.json` 原件，只回答「此前派发过什么、是否确认完成」。

| 数据 | 职责 |
| --- | --- |
| `game_truth_v1` | 双读稳定性校验后的当前场景与对局状态 |
| `control-state.sqlite` `action_leases` | 所有写通道的租约状态（`claimed` / `completed` / `no_effect` / `unknown` / `resolved` / `superseded`） |
| `Controller strategy.sqlite` | v2 决策协议请求、回执与事件流账本 |
| C# `RequestChannel.OutcomeUnknown` | 进程内通道级内存防重锁存门 |

## 2. `op=4` 三态幂等结案原子顺序

当某个动作在 `dispatch_attempts == 1` 后因异常或轮询超时进入 `unknown` 状态时，严禁直接重发该动作或先改写数据库：

1. **核验原件完整性**：`ActionLeaseStore.resolve_unknown_via_bridge()` 先核对磁盘上原始 `.result.json` 的 SHA-256，防止历史证据被篡改；
2. **获取新鲜外部证据**：调用只读 `game_truth.capture()` 确认当前对局已推进到更晚回合或已终局；
3. **清理进程内锁存门（`op=4`）**：向 `BridgeRuntime` 发送零派发 `op=4` 指令，清理（或幂等确认已清理）C# 通道的 `OutcomeUnknown` 标志；
4. **原子提交对账事件**：`op=4` 成功后，在同一个 SQLite WAL 事务中写入 `reconciliation_events` 并将租约状态更新为 `resolved` 或 `superseded`。
