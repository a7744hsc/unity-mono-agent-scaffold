# 决策协议 v2：完整性与身份设计

游戏语义与字段/动作取值必须追溯原生事实词典和分组全景，
不能用本文或我们自己的Schema作为游戏事实证据。
实机样本、静态常量、项目归一化和未核实设计分别记录；
新增状态/动作先补对应家族的事实与约束，不按具体卡牌/任务/消息堆case。

状态：**v2 adapter/控制器/策略HTTP调用链已实现，普通/专家练习使用独立入口；
已有普通练习的实机单步核实，未做本轮完整对局验收，
不等于全部游戏机制已支持。** 字段/动作证据状态
将实际核实与预设类型分开。
运行方式和准确范围见[v2 runtime](decision-protocol-v2-runtime.md)。
本地实现见[decision_contract_v2](../mono_gameplay/decision_contract_v2.py)，
类型唯一定义在[contract-parts Schema](decision-contract-v2.schema.json)。
contract-parts本身不是完整报文；新报文统一由`decision_protocol_v2.schema()`定义。
v1服务、原生handler安全门、输入授权及原评测版本保持独立；
不能当作全部模式/机制已验收。

## 1. 首要不变量：游戏允许的，API能表达，adapter应实现

用户要求：

> 游戏允许 adapter就应该支持，至于adapter不支持 那是我们的实现不完整，
> 我们应该让adapter==游戏允许。如果有偏差则更新adapter。
>
> 我们当前的api应该能表达游戏的所有状态和action；
> 每次发现不知道的都应该补充到api，然后再adapter实现。

不建立“游戏合法动作全集”和“永久较小的adapter可执行集合”作为两套正常接口。
已知机制缺失是缺陷；不能删掉合法候选、让策略绕开或返回假的完整局面。
当前合法动作列表应同时是语义完整、adapter能精确执行的动作列表。
未知机制尚未覆盖时，明确记录缺口并停止受影响输入，不能用unknown字段、
默认值或任意脚本接口假装已经支持。

这里的完整性不授权读取玩家未知信息，也不自动扩大真实操作范围：
当前实机仍为传统规则的普通/专家练习；其他模式、付费、登录等权限边界保持。
API设计应能随新模式与机制扩展，不能将当前模式的局部覆盖称作所有炉石模式已实现。
被动抽牌、伤害、触发和结算属于状态/事件，不伪装成策略能直接调用的action。

## 2. 保留的职责

| 层 | 职责 |
| --- | --- |
| API | 明确玩家视角状态、完整动作语义、决策/反馈/终局、版本及身份契约 |
| Adapter/执行器 | 正确读取，完整映射游戏允许的动作，fresh复验、精确正常派发、独立确认及留证 |
| 策略 | 在收到的完整合法动作中判断收益；不修复原生调用、推测缺值或负责技术恢复 |

保留请求→决策→逐步执行反馈→重新观察→终局的结构。
PID、地址、原始option索引、Frida/cleanup和本机路径不发给策略；
技术恢复留在本地，公开反馈只表达稳定业务事实。
没有策略响应或状态不完整时，不偷偷切换策略、重发动作或替策略结束回合。

### 2.1 薄adapter，共用数据直接转发

```text
炉石客户端
  ↕ 内部读取/正常业务handler
GameAdapter
  ↕ 本地adapter契约
本地控制器
  ↕ HTTP JSON策略契约
策略服务
```

adapter是本地控制器的调用对象，策略服务是HTTP端点的提供方。
两者不是同一个传输接口，但应暴露同一份公共业务数据：
adapter在游戏读写边界完成必要适配，控制器校验/记录/调度/转发，
不在中间再翻译成另一套“策略专用状态”。

| 共享类型 | 语义 |
| --- | --- |
| `GameSnapshot` | 同一上下文下的状态、完整合法动作及观察质量；直接作为策略请求的业务payload |
| `GameContext` | 模式/规则版本、逻辑对局、控制器、连接代次与快照身份 |
| `GameState` | 玩家可见实体/资源/区域/控制权、客户端状态与游戏交互阶段 |
| `GameAction` | 策略选择与adapter执行使用的同一动作语义，不是原生调用名或网络索引 |
| `LegalActionSet` | 同一快照下完整合法动作、准确分支/参数及候选身份 |
| `ObservationQuality` | 字段已知/未知/不适用、状态/动作覆盖缺口及决策前提是否完整 |
| `ExecutionReceipt` | 相同执行ID对应的实际记录，作为反馈业务payload直接转发 |
| `ExecutionFacts` | 派发、提交、观察变化、待交互、终局及仍未知的事实 |
| `GameEvent` | 有序的玩家可知变化、观察引用和关联动作；不虚构因果 |

共享Schema只定义一次，由adapter输出和策略报文共同引用；
不得复制一份近似Schema，或维护GameSnapshot_A到StrategySnapshot_B的转换器。
“同一份”指解析后的业务值及字段语义完全一致，不要求本地对象和JSON具有相同内存表示，
也不把JSON键序变化当作业务变化。
HTTP层只在payload外添加请求ID、预算、幂等和ACK封装；
控制器可以拒绝无效数据，不能修改payload的归属、名称、数值、unknown、
阶段、观察身份或合法动作，也不能根据策略能力/偏好过滤候选。
策略选择的公共GameAction同样交给adapter，控制器不重新解释为另一套游戏命令。

必要的适配只发生在游戏边界：将原生标签/对象/选项绑定成稳定公共类型，
以及将明确公共动作映射到准确正常handler，连同fresh检查和独立确认。
完全省略这层会把客户端版本、对象生命周期和分支索引处理推给策略，
不是消除了转换，且不符合策略只做决策的边界。
原生对象、option index、PID和清理诊断属于私有绑定/诊断通道；
它们本来就不属于公共payload，不能先混入再由控制器做不透明裁剪。

### 2.2 Adapter本地契约

以下契约已有本地实现；Python精确参数见runtime说明，不构成调用授权：

```text
observe() -> ObservationResult
execute(action_ref, expected_context, execution_id) -> ExecutionReceipt
read_events(cursor) -> EventBatch
```

`observe`返回上下文、状态、合法动作及质量信息的同帧结果，
而不是先后调用两个无绑定接口再拼接state和actions。
`ObservationResult`封装状态类别及GameSnapshot，控制器直接转发这个完整的公共结果，
不另算一份费用/关键词/控制权或重建较小动作表。
快照不必来自一条native函数，但采集期间要验证身份/关键状态未变，
不一致时重新采集或明确返回缺口，不发布可行动的假完整快照。

观察结果至少区分：

| 结果 | 必须保留的含义 |
| --- | --- |
| 一致且可决策 | 当前阶段确需本方决策，必要状态和完整合法动作均已确认 |
| 一致但不需决策 | 对手回合、自动结算或终局等真实阶段；仍可输出状态/事件 |
| 不完整 | 已观察到的事实、未知字段/机制、缺口来源；不给出假完整决策 |
| 技术失败 | 稳定错误类别、观察未完成；私有诊断另存，不能当作游戏规则状态 |

“状态已读到”“动作已映射完整”“现在需要策略决策”是不同维度。
完整合法动作空集仅可在实际确认没有当前动作时输出；
读取失败、adapter不会执行或必要候选超限，不能伪装成完整空集。
可选字段未知可以保留unknown，不能因一项不适用信息缺失而阻塞无关的已验证动作。
一旦缺口影响当前必要语义或合法动作覆盖，停止受影响输入并修复，
而不是把缺口动作从策略请求中拿掉后继续。

`execute`只接当前候选引用和明确上下文，不接任意handler名、索引、脚本或坐标。
先校验原候选语义，再fresh绑定同一游戏意图；主线程派发前再次检查所需条件。
旧引用不授权复用原对象/索引。动作分支、来源/目标、侧别、锚点或交互身份变化时拒绝，
不回退到另一个合法动作。判断是否仍是同一决策状态时同时考虑状态和合法动作语义，
不能仅比较忽略候选变化的旧state_hash；观察时间和传输ID本身不应造成假变局。
第2.5节固定一致性比较的语义投影；GameState/GameAction及多步报文的
共享Schema由v2协议模块统一提供，不能由策略自行删减比较字段。

每次执行返回结构化receipt与第6节的事实，即使零派发或结果未知也不能只抛文本错误。
`execution_id`由控制器在输入前持久化，唯一关联逻辑对局、decision_id和step_id；
不能只用decision内可重复的step_id，也不能把会随采样改变的candidate_id当幂等键。
相同执行ID查询/消息重传返回原记录，不再次输入；不同业务payload复用ID必须冲突拒绝。
该记录跨控制器/连接恢复保持，新连接不能靠换ID重发原未知动作。
超时/原生异常后先保留已知派发与清理事实，
未知不能填成“未派发”，私有资源门与独立恢复规则保持。

`read_events`只读取adapter已经持有的事件记录，不以“订阅”暗中增加游戏输入、
保活或unsafe探针。事件带单调序号、match/连接身份和观察引用；
重复读取可去重，游标过旧或窗口有缺口必须明示，不能伪造连续完整历史。
控制器只为共享GameEvent/ExecutionReceipt添加消息封装，
不重新推导、合并成新事实或将技术错误改写为游戏阶段。

### 2.3 能力清单是实现与验收账本，不是候选白名单

每个已知机制在项目内登记一行或一份结构化记录：

| 内容 | 必须回答 |
| --- | --- |
| 机制与适用范围 | 机制ID、模式/规则/客户端版本、相关状态和动作分支是什么 |
| 共享语义 | API/Schema如何表达来源、目标、数量、顺序、费用、侧别及后继交互 |
| 观察契约 | 需要哪些字段、可见性/一致性条件和明确unknown处理 |
| 执行契约 | 前置条件、准确正常业务入口、派发前复验与幂等边界 |
| 确认契约 | 哪些事实足以确认提交/结果，什么仍未知或需要下一次交互 |
| 验收证据 | 实现源码版本、owned/回放/实机分别覆盖了什么、证据引用及剩余失败 |

“已定义”“已实现”“自有测试通过”“实机验证”分别记录，不能相互冒充，
也不能仅凭某行标为live_verified就永久跳过当前fresh检查。
这份账本用于发现和消除adapter与游戏之间的差距，不供策略过滤掉未实现的合法行为。
新机制的回归要证明合法分支全部表达/映射，拒绝条件与输入单次性成立，
再证明观察事实和反馈语义一致；只证明“不再选这张牌”不算完成。

### 2.4 四个独立维度，不再用一个ready代替

`ObservationQuality`采用下列必填字段；未列出的值、字段或原生诊断均拒绝：

| 字段 | 取值与来源 |
| --- | --- |
| `state` | `sufficient/incomplete/unavailable`；当前决策必需状态是否足够，不表示所有可选信息都已知 |
| `legal_actions` | `complete/incomplete/unknown/not_applicable`；依据当前机制的完整映射检查，不从“options读到了”推断完整 |
| `adapter` | `ready/blocked/unknown`；当前执行资源、清理和安全门，不是游戏规则阶段 |
| `decision` | `required/not_required/unknown`；当前游戏交互是否需要本方决策，不因adapter故障而改成not_required |
| `gaps` | 每项包含`dimension/code/path/blocks_decision`；保留具体缺口，可选未知不自动阻塞无关决策 |

维度独立更新：关闭读取器只能解除对应技术阻塞，不能将旧快照变完整、
将未知动作覆盖改成complete，或将原动作提交改为confirmed。
一个维度声称足够/完整/就绪时，不能同时含该维度的blocking gap。
`legal_actions=not_applicable`只适用于`decision=not_required`，不能隐藏本方choice。
对手回合、自动结算和终局仍可返回状态，即使adapter暂不可执行。

进入决策要求state=sufficient、legal_actions=complete、adapter=ready、
decision=required、一致性coherent及控制绑定confirmed同时成立。
`decision_blockers`仅检查这些契约前提；它不授权输入，也不代替实际派发前fresh检查。
历史记录投影不补造旧版没有记录的完整性或全局资源门证据。

### 2.5 一致性的范围和采集边界

`SnapshotConsistency`包含`method/status/checks/observation_refs`。
method为`atomic/guarded/legacy_unverified`，status为`coherent/changed/unknown`；
每个check为`verified/changed/unknown`。必须检查的六个语义维度固定为：

| check | 必须绑定的内容 |
| --- | --- |
| `match` | 观察到的对局/逻辑对局映射、模式/规则版本和本方玩家身份；菜单可明确为无局 |
| `connection` | controller_session_id、经过核验的connection_generation及所用契约/客户端版本 |
| `phase` | 客户端阶段、游戏交互阶段、回合、当前行动方及输入资格；不能只比较turn |
| `interaction` | 当前choice/target/子选项身份、来源、候选、数量/顺序及确认/取消约束；确无交互可明确null |
| `state` | 全部已观察公共业务状态和引用的可见牌面定义，包括资源、实体、控制权、区域/位置及当前属性 |
| `legal_actions` | 完整GameAction语义集合，含来源、目标、分支、费用、侧别、锚点和选择约束 |

`semantic_guard`仅忽略state顶层的snapshot_id、observation_id、observed_at_ms、
state_hash、remaining_time_ms；计时变化另由deadline/fresh检查处理。
动作按canonical JSON排序比较，外层集合顺序不影响结果；
动作内部的有序选择不排序，任何新业务字段默认参与比较。candidate包装ID不进入GameAction投影，
也不能将两侧/不同分支去重成同一动作。相同语义的重复候选应在发布前解决歧义。

guarded采集必须保留采集前、各组件绑定时以及采集后的投影和观察引用。
`compare_guards`要求组件投影，不能只比较相同的前后端点就放行：
任一已知值变化即changed；没有变化但任一所需证据缺失则unknown；全通过才coherent。
缺证据用缺键表达；null只在match/interaction中表示“已确认不存在”，不代表未知。
每个组件须能提供上述绑定或等价的已验证版本标记，不能把端点值复制到中途充当采样；
缺少该能力时返回unknown。纯比较器不证明调用者真的采了这些值。

guarded通过表示已核验规定的采集一致性，不声称每个字段同一CPU时刻读取，
也不保证采样间没有不可见的变化后恢复。执行前的业务fresh重验仍不可省略。
atomic同样要有规定维度的证据，不能仅改method字符串取得coherent。
旧432样本的atomic_combined_snapshot=false既不证明changed，也不证明coherent；
缺少新绑定证据时明确记legacy_unverified/unknown，不修改原录制。

## 3. 状态和动作表达

状态按两个轴表达，不能将“连接中”误作游戏规则阶段：

| 轴 | 必须能区分 |
| --- | --- |
| 客户端/连接 | 未运行、加载、在线、重连、断开、结束；每次观察的可靠程度和缺字段 |
| 游戏交互 | 无局/菜单、起手、正常行动、目标选择、效果分支、单选/多选/有序选择、确认/取消、自动结算、对手回合、终局及正常收尾 |

完整状态流与`decision_request`分开：非决策阶段可以发版本协商过的状态事件，
不因没有策略可执行动作就从API中消失；它不授权输入，也不触发重复决策。
必要数据未确认时，不生成可执行的完整决策请求。
unknown、缺失、不适用必须区别表达，不能把unknown变成0、false或空数组。
模式/格式/规则版本必须显式绑定；传统手牌/法力不能冒充战棋商店/金币。
已知的招募、购买/出售、刷新/冻结/升级、传牌、不同货币和玩法专有主动能力
同样进入机制目录，以模式化类型扩展，而不是因为当前只测Expert就从API目标排除。
这些属于接口覆盖要求，不是本轮获得了操作其他模式或消费资源的授权。

动作保留明确的判别类型与完整业务参数，而非卡牌专属例外或一个万能字符串：

| 语义 | 必须表达的差异 |
| --- | --- |
| 使用/放置 | 来源实体、普通或替代用法、目标侧、位置/实体锚点、费用及当前规则约束 |
| 攻击/主动能力 | 来源、合法目标、能力/分支、当前次数约束 |
| 选择 | 当前交互ID、候选、选择数量、顺序、是否另需确认 |
| 后继交互 | 选目标、选效果、确认、允许的取消；不能把选中来源当完整提交 |
| 起手/回合 | 可换牌集合及排除项、确认、结束回合 |

双侧放置、目标战吼、子选项、交易/锻造、重复选择等必须各有可校验语义，
不能仅因都属于“用一张牌”就合并为同一动作。仅实际允许的取消才能发布。
不要求现在把所有未知机制列完，但每次发现都必须补充类型/状态机、实例报文、
adapter实现、派发前检查、独立确认和回归；任一缺项均不能记作机制完成。
现存目标战吼、多选/子选项等缺口仍须登记，不因本次设计落盘视作已实现。

## 4. 快照绑定的候选身份

每次完整决策产生独立`decision_context_id`。候选由`candidate_id`与完整语义action组成。
ID绑定协议契约、逻辑对局、连接代次、当前快照和动作含义；
策略不能构造ID或利用上一轮ID指定另一张牌/分支。

以下只展示设计形状，不是当前可调用报文：

```json
{
  "schema_version": "2.0",
  "decision_context_id": "context-example",
  "action_candidates": [
    {
      "candidate_id": "candidate-example",
      "action": {
        "kind": "play_minion",
        "source_entity_id": 91,
        "placement": {"mode": "rightmost", "side": "opponent"}
      }
    }
  ]
}
```

首个响应动作引用当前候选ID；若回传action副本，必须与该ID语义完全一致。
本地私有映射保留准确option/分支，不按entity ID反查或“挑最后一个匹配”。
执行前仍fresh读取：旧ID只用于查原意图，不能直接使用旧索引/指针；
状态或候选变化使原意图失效时反馈stale，再建立新上下文重新决策。
重连、换局或契约变化都使旧候选失效。

保留有序计划的概念，但后续步骤必须独立fresh绑定，不持有未来快照的假candidate ID。
产生新信息/选择/未知效果时结束剩余计划；已确认前缀不回滚、不重放。
具体多步报文已在v2共享Schema和runtime中实现；本示例不是完整计划Schema。

## 5. 显式版本与特性协商

新接口使用明确的v2契约，不继续原地修改严格的`1.0`然后假设旧服务兼容。
开局前进行有界握手：双方支持的协议版本、语义特性、Schema指纹及消息上限，
返回选定版本与`contract_id`。本次所有请求/响应/反馈绑定同一契约。

特性描述协议能理解的机制，不是允许adapter少实现一部分游戏行为的白名单。
缺少当前模式必需语义或检测到新机制时，报告契约/实现缺口，先补齐；
不隐去相关合法动作后继续，不静默降级。
策略可以按战术不选择某个动作，但必须收到真实完整的动作语义。
未知字段、机制或版本不能未经协商当作可执行报文。

v1保留独立Schema和兼容入口；兼容转换必须无损，无法表达的新机制不能强塞回v1。
老报文被新服务接受不等于老服务能接受新字段。必要的主版本变化、
可选字段兼容策略和feature依赖在迁移测试中明确。
网络/ACK重传沿用原ID幂等，只重传消息，不重发游戏输入。

## 6. 执行事实不能只用一个“成功”

v1已有commit/effect/unknown区分，v2继续保留并补足结构化事实：

| 维度 | 需要回答的问题 |
| --- | --- |
| 派发 | 明确零派发、已派发或无法确认；绝不能把未知派发写成未派发 |
| 提交 | 本次业务提交是否确认；不等于服务器完整牌效结束 |
| 观察事实 | 已离手、实际落在哪一侧/由谁控制、攻击已处理等具体证据支持的事实 |
| 后继进度 | 仍在结算、等待哪类交互、已回到稳定阶段、终局或未知 |
| 原意图是否满足 | 本次动作约定确认到了什么；未确认项不能由策略推断补齐 |

反馈保留step/event身份及前后观察引用，每个事实标明观察依据而非臆造因果。
未知随机结果、后继选择未完成、观察缺口与动作提交未知不能混为一个错误。
终局只来自独立确认的实际结果；断线、清理失败或Start确认失败不能当作负局。
本地原生证据与清理细节仍私有，恢复结案追加新事件，不覆写历史unknown。

### 6.1 不可变回执、追加确认及当前视图

共享Schema已定义本轮最小`ExecutionFacts`：
`dispatch=unknown/not_dispatched/dispatched`、
`submission=unknown/not_submitted/confirmed`、
`effect=unknown/confirmed/not_applicable`及
`progress=unknown/resolving/awaiting_input/stable/terminal`。
具体实体变化和后继交互详情仍须在完整v2中扩展，不将这四个枚举称作完整效果模型。
零派发必须同时为not_submitted/not_applicable；confirmed effect必须有confirmed submission，
confirmed submission必须有dispatched。终局不会自动证明任意旧动作的提交或效果。

| 记录 | 必填关联 |
| --- | --- |
| `ExecutionReceipt` | execution_id、match_id、原controller/connection、decision_id、step_id、revision=0、facts、evidence_refs、observation_refs |
| `ExecutionUpdate` | event_id、相同execution_id/match_id、原receipt_sha256、递增revision、完整当前facts、独立evidence_refs/observation_refs |

原回执永久保留；同execution_id重传execute仍返回原回执，不再次输入。
后续结案由adapter输出ExecutionUpdate，控制器只封装转发，不自己将unknown改成功。
`execution_view(receipt, updates)`由同一共享规则产生当前事实、最新revision和依据引用；
读取执行记录须同时返回原回执、连续updates和这个view，而非只有原unknown或只有新结论。
后续runtime已接入持久化执行和本地查询；本轮仍没有向策略开放远程游戏execute端点。

revision从1连续递增；事件缺段必须补取，不能跳过后声称最新完整结论。
相同event_id相同内容可去重；同ID改内容、另一原回执digest、跨execution/match关联均拒绝。
dispatch/submission/effect只可从unknown补成已知，已知事实不能回退或互相矛盾。
progress允许resolving与awaiting_input互转并前进到stable/terminal；
stable只可保持或到terminal，terminal不可重新打开，也不能退回unknown。

策略ACK须指向event_id、execution_id及revision。ACK只证明收到该版本，
不证明动作成功；新控制器必须从共享执行记录补齐未ACK更新后再决策。
ACK传输和跨控制器持久化已接入独立v2路径，当前v1原始反馈保持不变。
历史读取器close仅证明技术清理，不能作为游戏动作的ExecutionUpdate伪造提交确认。

## 7. 逻辑对局、控制器和连接代次

| 身份 | 生命周期 |
| --- | --- |
| `match_id` | 一个逻辑对局；重连回同一局不增加胜率分母 |
| `controller_session_id` | 一次控制器运行/恢复；原退出或新控制器接手生成新ID |
| `connection_generation` | 一次经过独立核验的客户端连接绑定；新进程或重连重新核验后递增 |
| `decision_context_id` | 一次完整决策状态；新快照/候选/连接绑定后不复用 |

真实PID/UID/微秒启动时间和epoch映射保存在本机，不作为策略可执行令牌。
新连接读到相同epoch只是一项证据：仍须核验原owned Start、模式/mission/对手、
原未知动作/清理与可恢复范围；不能仅凭相同match_id自动接管。
保留原step/event单调历史，旧连接的响应全部作废，只重新观察/决策，
不将原动作重新发给新客户端。
v1的session_id在旧文档和跨进程恢复中的含义不一致，迁移时必须显式映射，
不能悄悄把它同时当作逻辑对局与进程身份。

### 7.1 观察到对局不等于持有已确认控制绑定

`ControlBinding`将以下事实分开：

| 字段 | 含义 |
| --- | --- |
| `status` | unbound：未观察到对局；observed：观察到了但尚未确认控制关联；confirmed：独立核验完成 |
| `observed_game_id` | 当前观察到的游戏身份，不暴露原生epoch；无局时null |
| `match_id` | 已关联的逻辑对局；未确认原Start关联时可为null，不能强行复用评测slot |
| `controller_session_id/connection_generation` | 当前控制器和已核验连接，不因相同epoch跳过重绑 |
| `start_execution_id` | 所关联的原Start执行；不通过新建ID绕过旧未知 |
| `checks` | start/identity/mode/opponent/connection/prior_executions/cleanup，分别verified/failed/unknown |
| `unresolved_execution_ids/evidence_refs` | 未解决的原执行与本次绑定依据；公共引用不是本机路径或native对象 |

unbound的observed_game_id/match_id均为null；observed保留已见游戏和未解决执行。
confirmed要求两个对局ID和原Start ID、非空证据、七项checks全部verified且无未解决执行。
这些值必须由本地证据核验产生，不接受策略用一组true/verified自授控制权。
连接或对局变化先退回unbound/observed，独立核验后才能confirmed；
同局恢复保留match_id，新控制器/连接身份另记。
旧未解决执行只能由其独立结案证据解除，不能因创建新绑定删除。

第21次Start的一次派发及后继独立GameState只足以表达“观察到对局、提交仍未知”；
它不能自动转成confirmed、结清Start或开始下一局。此处契约不新增恢复授权。

## 8. 落地与验收

v2 Schema/握手、候选身份、状态/执行事实已接到adapter、策略服务、
持久化及同客户端已解决journal恢复；v1原始记录保持可读。
同一份合成payload须分别经过本地adapter接口和HTTP传输后比较公共字段完全一致，
特别覆盖unknown、分支、侧别、费用、候选身份和结果事实，确保中间层没有二次转换。
每个已知机制都要有“API能表达→实际合法选项完整映射→精确执行→独立确认”的证据链；
只有Schema通过或策略不再选择某动作，不算adapter机制完成。

必测同实体多分支、两侧/锚点、stale候选、跨连接响应拒绝、版本/feature不兼容、
缺口不生成假完整请求、消息幂等、提交与后继选择、终局优先、同局恢复不重复计数。
owned/录制回放与真实客户端验收分别记录，固定评测不混版本；
未知机制的回归材料脱敏，原始游戏/账号/崩溃资料留ignored `local/`。
安全检查保持，发现缺口后修接口和实现，不通过关闭检查、放宽阈值或无限重试“兼容”。

四项契约的可执行回归入口：

```sh
local/mono-probe-venv/bin/python -m unittest tests.test_decision_contract_v2 -q
local/mono-probe-venv/bin/python -m mono_gameplay.decision_contract_replay \
  --manifest local/strategy-v2-contract-checks/four-fields-v1/manifest.json \
  --output local/strategy-v2-contract-checks/four-fields-v1/recheck.json
```

manifest指定recording/read/close/start/connection/recovery六个本机证据角色；
输出必须是新路径，不覆盖原结果。回放只读既有证据，不连接客户端或合成游戏后果。
432样本、关闭前后、Start未知及跨进程同局恢复的范围与结果见
四项契约实现记录。

相关现状：[当前v1](decision-protocol-v1.md)、
双侧放置的实际实现、
20局完成后的Start确认中断。
