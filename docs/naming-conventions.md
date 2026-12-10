# 模块命名规范

命名首先表达**生命周期和职责**，协议版本只出现在确实受版本约束的 wire
模块中。不要把同一个宽泛前缀（如 `strategy_v2_`）扩散到服务、循环、存储、
游戏适配和策略实现。

## 1. 生命周期前缀

以下模块必须使用明确前缀：

| 前缀 | 含义 | 例子 |
| --- | --- | --- |
| `job_` | 有界临时进程或任务入口；完成后退出，不拥有常驻资源 | `job_match_scheduler.py` |
| `debug_` | 只读诊断或开发观察入口，不属于生产控制链 | `debug_state_viewer.py` |

常驻网络进程使用职责名加 `_service`，例如 `game_service.py`、
`policy_service.py`。负责启动多个服务的 supervisor 使用 `service_stack.py`。

不要用 `runner` 表示所有可执行模块：名称必须说明运行什么，以及是常驻服务
还是临时 job。

## 2. 职责词汇

| 词汇 | 只用于 |
| --- | --- |
| `game` | 与 Hearthstone 状态、动作或客户端连接/拉起直接相关（如 `game_service.py`、`game_truth.py`、`game_launcher.py`） |
| `match` | 一局从开局前到结算后的生命周期 |
| `decision` | 对局中的观察→候选→选择→执行周期及其记录 |
| `policy` | 根据局面和候选选择动作的代码、模型或 LLM |
| `protocol` | 跨进程消息格式和 wire 校验 |
| `contract` | 固定约束、兼容性和身份规则 |
| `adapter` | 在两种数据/接口形状之间转换并维持身份绑定 |
| `driver` | 对底层系统执行读取或派发 |
| `loop` | 有明确终止条件的重复控制过程 |
| `store` | 持久化和查询，不承担业务编排 |

`strategy` 不再作为通用基础设施前缀。真正的动作选择使用 `policy`；游戏状态
适配、HTTP客户端、循环和存储分别使用自己的职责名。

## 3. 版本号

只有协议、Schema和兼容契约保留版本号：

```text
decision_protocol_v2.py
decision_contract_v2.py
```

服务、循环、Adapter、Driver和Store不在文件名中携带 `v2`。它们通过导入的
协议模块声明兼容版本。实现自身版本放在源码常量、receipt或policy descriptor
中，不堆进文件名。

## 4. 正式模块命名

| 旧名称 | 目标名称 |
| --- | --- |
| `training_runner.py` | `job_match_scheduler.py` |
| `client_adapter_service.py` | `game_service.py` |
| `match_control_plane.py` | `match_lifecycle.py` |
| `strategy_v2_loop.py` | `decision_loop.py` |
| `strategy_v2_adapter.py` | `game_adapter.py` |
| `v2_unified_boundary.py` | `gameplay_driver.py` |
| `strategy_v2_client.py` | `policy_client.py` |
| `strategy_v2_service.py` | `policy_service.py` |
| `strategy_policy.py` | `policy_api.py` |
| `strategy_v2_store.py` | `decision_store.py` |
| `strategy_v2_protocol.py` | `decision_protocol_v2.py` |
| `strategy_v2_contract.py` | `decision_contract_v2.py` |
| `v2_commit_recovery.py` | `execution_recovery.py` |
| `strategy_v2_contract_replay.py` | `decision_contract_replay.py` |
| `strategy_v2_acceptance.py` | `decision_acceptance.py` |
| `strategy_v2_recorded_mock.py` | `decision_recorded_mock.py` |
| `state_viewer.py` | `debug_state_viewer.py` |
| `expert_v2_evaluation.py` / `job_expert_evaluation.py` | `job_match_scheduler.py` 的 `expert-evaluation` 子命令 |

上述目标名称均已成为正式模块路径；旧 Python 模块已移除，不保留转发。
协议端点、Schema版本、SQLite表名和既有local证据路径继续保留真实的v2标识，
因为它们是数据兼容边界，不是模块职责命名。

## 5. 公开服务与核心类型

| 层 | 正式名称 |
| --- | --- |
| 常驻游戏进程 | `GameServiceState` / `GameHTTPServer`，active manifest键为`game` |
| 常驻策略进程 | `PolicyServiceState` / `PolicyHTTPServer`，active manifest键为`policy` |
| 单局生命周期 | `MatchStartSpec` / `MatchJournal` |
| 局内循环 | `DecisionSession` |
| 游戏协议适配 | `GameAdapter` |
| 游戏读写 | `GameplayDriver` / `GameplaySessionBoundary` |
| 原生桥接与租约子包 | `mono_gameplay.bridge`（`BridgeRuntime` / `ActionLeaseStore` / `probe`） |
| 策略HTTP调用 | `PolicyClient` |
| 策略后端接口 | `PolicyBackend` |
| 决策持久化 | `DecisionStore` |

公开CLI和请求字段同样使用职责名：

```text
--game-url
--policy-url
--policy-records
--game-port
--policy-port
```

不要在服务层继续使用`adapter`或`strategy`作为泛称；`adapter`只指进程内
`GameAdapter`，`policy`只指动作选择服务/后端。

## 6. 新文件检查

新增模块前回答：

1. 它是常驻 service、临时 job、调试入口，还是普通库？
2. 它属于 game、match、decision、policy 中哪一层？
3. 后缀是否准确描述 service/client/adapter/driver/loop/store？
4. 是否真的需要协议版本号？
5. 名称能否在不阅读源码的情况下说明生命周期和职责？

同一职责已有模块时优先扩展或提取共享组件，不用旧名转发或新名字复制一层包装。

## 7. Policy目录结构

Policy服务基础设施继续位于`mono_gameplay/`根目录：

```text
policy_api.py
policy_client.py
policy_service.py
```

具体动作选择实现统一放在`mono_gameplay/policies/`。通用实现直接位于该包；
特定套牌或玩法共享规则、Beam和LLM实现时，再建立职责明确的子包：

```text
policies/
├── random.py
├── compact_player_view_v1.py
├── compact_player_view_v2.py
├── llm_contract.py
├── llm_client.py
├── llm_core.py              # UnifiedLLMPolicy + PolicyExtension 统一可插拔底座
├── deck_gameplan.py         # 30 张牌组作战计划生成与本地缓存
├── general_llm.py
├── general_llm_dual.py
├── arena_play.py
├── arena_draft.py
└── cannon_warrior/
    ├── rules.py
    ├── beam.py
    ├── beam_llm.py
    ├── llm_basic.py
    ├── llm_full.py
    ├── llm_compact.py
    ├── llm_guided.py
    ├── llm_tactical.py
    ├── llm_planner.py
    ├── llm_strategic.py     # warrior_llm_v7 (CannonWarriorV7Extension)
    └── llm_few_shot.py      # warrior_llm_v8 (CannonWarriorV8Extension)
```

包路径已经表达`policy`职责，文件名不重复添加`_policy`。CLI/descriptor中的历史
Policy名称和版本仍是兼容身份，不用来决定源码目录名。移动正式模块时同步更新全部
imports、测试、服务注册、源码证据路径和当前文档；不保留旧路径wrapper。

`rule_policy.py`暂留根目录。它不是`PolicyBackend`实现，而是旧Game Loop和固定
Attack/Minion/EndTurn Actor receipt共同绑定的快照选择源码；移动它需要为整条原生
构件链建立新版本和proof，不能在纯目录整理中伪造兼容。后续若迁移，必须作为独立
Actor版本升级，不得用wrapper绕过receipt。
