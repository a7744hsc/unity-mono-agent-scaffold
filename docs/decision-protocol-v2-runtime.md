# 决策协议 v2：已实现的调用链

v2有独立可运行入口，不再只有设计和契约校验器。v1保持独立兼容，
旧评测、旧unknown和原始记录不迁移、不覆盖；没有隐式降级。
完整性目标仍以[设计](decision-protocol-v2-design.md)为准。
本轮实现普通/专家练习的现有读写边界；不宣称所有炉石模式和机制已实现。
后续已有实机单步核实：实际基础字段、换牌、
打随从、结束回合和英雄技能已核对；其他机制仍按各自证据状态处理。

## 共享模型与调用方向

`decision_protocol_v2.schema()`是组装后的唯一v2 Schema来源，
由adapter、控制器、HTTP服务和验收共同引用。
它复用原有公共实体/牌面字段和四项contract-parts定义，不复制另一套近似字段。
导出供外部策略实现使用：

```sh
local/mono-probe-venv/bin/python -m mono_gameplay.decision_protocol_v2
```

| 调用 | 输入与输出 |
| --- | --- |
| `Adapter.observe()` | 返回ObservationResult；包含同一份GameSnapshot、状态/完整合法动作/质量/一致性/控制绑定 |
| `Adapter.execute(candidate_id, context, execution_id, decision_id=..., step_id=...)` | 返回原始ExecutionReceipt、连续updates和当前view；原生指针/option索引不进入接口 |
| `Adapter.execution(execution_id)` | 查询同一执行记录；未完成的claim明确报未知，不重新派发 |
| `Adapter.record_update(update)` | 独立确认追加更新，保留原回执 |
| `Adapter.read_events(cursor)` | 持久化顺序事件，每批最多256项；无效游标明确失败，不订阅输入或保活 |
| `POST /v2/handshake` | hello/welcome：版本、特性、Schema指纹、消息上限、contract_id |
| `POST /v2/decide` | decision_request的payload就是adapter返回的ObservationResult，strategy返回精确candidate引用 |
| `POST /v2/events` | 相同观察/执行记录/终局payload；ACK绑定event_id、payload hash及execution_id/revision |

事件也包含PlanReport，明确每步已提交、零派发、未知或跳过以及计划中断原因；
其中executed不等于牌效完成，实际事实仍以所引用的ExecutionRecord为准。
主行动的 `gameplay.option` / `gameplay.end_turn` 在创建执行前先读 `read.gameplay_input_readiness`。未就绪期间只观察，不消耗出牌重试、不反复调用策略。旧选项包不能使用；同一交互的完整新快照若战术局面和合法动作不变，可用新包重绑原意图，不等同于全量决策指纹相同。确认交棒、新交互或战术局面变化后放弃计划尾部。剩余回合时间不足时不输入，计划截止后只读观察最多再 20 秒（不超过对局预算），没有明确状态才报告等待未解。

如果只读就绪检查和派发间出现竞争，只有明确 `CLIENT_INPUT_NOT_READY`、零派发且未提交才重新观察，原计划内最多重试两次。排过队时还要求关闭已确认、回调已失活。直指定目标的动作如果已开始修改客户端，之后任一原生阶段失败都视为结果未知，不按零派发重试。其他动作仍使用既有的有界重试；各次执行保留独立回执，PlanReport 将原步骤关联到最后一次尝试。

GameState分为传统完整状态、保留已知阶段/选择/质量事实的partial状态、
以及表达模式化玩家、资源、区域、公开实体和交互的mode状态。
unknown资源不能填0；隐藏区域只能提供计数，不能提供隐藏实体身份。
GameAction除了既有动作，还能表达目标/分支、多选/有序选择、确认/取消、
交易/锻造、主动能力及招募类动作。额外语义进入Schema不代表已有对应原生actor。
发现覆盖缺口时质量为incomplete，既有候选和已知状态仍保留在观察事件中，
但不请求一个裁剪过的“完整决策”。

控制器不重建费用、控制权、区域或候选。策略直接对共享字段评分，
复用v6规则的`rank`，没有先拼一份v1请求再调用旧服务。
`interaction_rules`保留边界已有规则元数据，不是用来过滤游戏合法候选的白名单。
未建模的额外分支/支付/多选，策略明确不评分，不擅自按普通动作解释。

## 运行（V3 常驻栈与合成验证）

日常实机运行统一通过 `service_stack` + `job_match_scheduler`（详见 [`docs/bridge-v3-guide.md`](bridge-v3-guide.md)）：

```sh
# 1. 启动常驻栈（可选策略：random / warrior / warrior_beam / warrior_beam_llm / warrior_llm / warrior_llm_v2 / warrior_llm_v3 / warrior_llm_v4）
local/mono-probe-venv/bin/python -m mono_gameplay.service_stack start \
  --policy warrior_beam

# 2. 临时调度进程发起单局或批次
local/mono-probe-venv/bin/python -m mono_gameplay.job_match_scheduler constructed \
  --queue ranked --allow-ranked \
  --expected-deck-id "<本地选中套牌ID>" \
  --batch-dir local/live-training/manual-run \
  --matches 1
```

若仅单独离线调试 `policy_service` 与合成 `decision_loop`（不连接炉石客户端）：

```sh
local/mono-probe-venv/bin/python -m mono_gameplay.policy_service \
  --port 8765 --policy random --seed 42 \
  --records local/strategy-v2-service/manual-run

local/mono-probe-venv/bin/python -m mono_gameplay.decision_loop \
  --synthetic --endpoint http://127.0.0.1:8765
```

自包含录制回放验收会启动并关闭自己的 loopback 服务：

```sh
local/mono-probe-venv/bin/python -m mono_gameplay.decision_acceptance \
  --records local/strategy-v2-acceptance/new-run \
  --recording local/state-capture/sessions/example-session

local/mono-probe-venv/bin/python -m mono_gameplay.recorded_gameplay_driver \
  --protocol v2 --session local/state-capture/sessions/example-session
```

## 执行、恢复与边界

- `gameplay_projection` 由实时驱动和模式已知的 V3 回放共用；缺少交互辅证时不会凭录制推断候选。旧格式仍走原回放路径。
- live observe比较三次真实读取的完整语义投影；每次底层仍执行已有main-thread
  组件稳定/根身份检查，关键状态/定义/动作变化则不给可行动快照。
  这不是原子快照证明，也不保证采样间没有不可见的变化后恢复。
- candidate绑定契约、逻辑对局、控制器、连接代次、snapshot及完整动作语义；
  fingerprint不含观察时间等采样元数据，但包含状态、动作、质量和控制前提。
  原生options索引只在fresh读写边界重新绑定。
- execution_id在输入前持久化。相同ID返回原记录；相同decision/step换ID也拒绝。
  崩溃后只有claim、派发未知或提交未知时停止，不用新的ID重试。
- 有序计划的后续步骤是语义意图，不持有未来candidate_id。
  adapter在新快照中精确绑定；新信息、阶段/回合变化、缺口或未知中断剩余步骤。
- 原回执与追加确认分别存储。独立观察只能补已证实进度，
  不因读到choice/终局或close成功就补造提交/牌效。
  服务端也保存不可变原回执和最高连续更新，不能被旧消息回退。
- 事件日志与outbox同事务；ACK丢失只重传消息。
  原握手、执行记录、游标和决策序号跨控制器重启保留。
  新连接不能覆盖旧未知；旧代次不能重新取得候选权。
- V3 只有在独立证据证明同局进入更晚回合、并收到匹配租约的 `op=4` 回执后，才可追加 `superseded`。这不确认旧动作是否生效。策略未 ACK 更正前不能继续决策；见[状态权威](state-authority.md)。
- loopback、严格JSON/字段/数值、大小和总deadline检查继续有效。
  `--live`仍显式授权新练习输入，Schema支持其他模式不授权消费或操作它们。

历史回归发现的原生覆盖缺口会明确阻塞v2输入；
新C13读端保留未绑定source/target的cached合法性，只可排除明确非法行，
有效或未知仍阻塞；不暴露隐藏牌面，也不回填旧录制。
把接口迁移完成与所有游戏机制支持完成混为一谈，仍然不正确。
当前逐职业固定评测继续保留v1历史版本，不因新入口存在自动恢复或混入新版本。
实现版本、验收及缺口见本轮记录。
