# 决策协议 v1：基础 Schema 与玩家可见模型（共享协议底座）

> **当前地位说明**：旧 v1 运行循环与独立 v1 服务早已退休。当前生产主链统一运行在 **[决策协议 v2](decision-protocol-v2-runtime.md)** 与 **[V3 桥接架构](bridge-v3-guide.md)** 之上；保留 `decision_protocol_v1.py`、`decision-protocol-v1.schema.json` 与本文档是因为 v2 继续复用其底层 JSON 边界校验、`DecisionError` 错误码与基础实体可见性约定。

后续设计见[v2完整性与身份设计](decision-protocol-v2-design.md)：
用户要求API表达全部已知游戏状态/允许动作，adapter缺口必须修复，
不能将当前实现子集当作长期目标。[v2独立runtime](decision-protocol-v2-runtime.md)
现已接入adapter、策略服务、共享payload及持久化执行/反馈。
旧v1运行循环和服务入口已退休；本页保留协议语义，因为v2仍复用其基础Schema、
错误类型、观察模型和动作结果结构。

**首版普通人机＋loopback mock接口链已完成实机验收：开局、接口决策、精确动作、自然终局通知／ACK及正常结算。**
用户自己的策略模型尚未提供／接入；不扩称所有可选动作变体或所有机制已实测。
当前运行命令见 [README](../README.md) 与 [V3 桥接开发指南](bridge-v3-guide.md)。
用户提供策略服务；本项目提供采集、HTTP客户端、动作执行、结果确认和记录，
不负责设计高胜率策略。参考AutoTavern的是接口边界，不切换到酒馆战棋或照搬动作编号。
火炮战启发式规则仍作为当前Policy后端使用，不再提供独立v1 HTTP服务。
它不是已训练模型、HSReplay统计拟合或实机胜率验收，也不会补开当前capabilities
之外的动作。扩展读端V15／actor V24增加了精确换牌、
武器、场地、英雄攻击和实体锚点摆位；具体本轮可用性仍以capabilities和当前候选为准。

本协议支持单行为和有序多行为。每个行为单独检查、执行和确认，不盲发、不承诺回滚。
后端不接收探针工程诊断；必要数据不完整时本地先重采和记录，不发送伪完整局面。

## 1. 交付与职责

| 交付 | 用途 |
| --- | --- |
| 本文 | 接口语义、跨字段约束、执行／恢复规则及验收标准 |
| [JSON Schema](decision-protocol-v1.schema.json) | Draft 2020-12；请求、响应、action、反馈和终局消息的严格结构 |
| [合成示例](strategy-api/examples/) | 完整请求，单步／序列／等待／停止响应，部分完成反馈，终局、ACK和API错误 |

Schema没有覆盖的实体引用、数据可见性、当前合法性和跨消息关联规则，以本文为准。
示例卡牌、身份、时间和状态全部合成，不是实机数据或对已实现能力的声明。
完整Schema、9份报文、11种action参数形状以及24个结构／语义拒绝案例已离线核对；
实体引用、示例state_hash及反馈关联一致。校验未调用游戏或任何策略服务。

```text
正常练习启动／起手入口由本地控制器管理
  → 等待本方可决策阶段
  → Mono/Frida采集一致状态及动作候选
  → 本地检查完整性、保存、清理本次探针
  → POST /v1/decide
  → 校验响应，重新采样；过期／变局则不执行
  → 每步：重新绑定当前候选 → actor主线程前复验 → 正常handler → 结果确认
  → 保存并发送execution_report
  → 新的完整局面／新请求，或本地正常结算并发送match_end
```

后端不能控制进程、探针、登录、重连、排队、认输、退出、结算或购买；
这些不是策略action。当前运行入口是`service_stack`、`game_service`与
`match_lifecycle`，模型失败时不会偷偷切换策略。
本地只管理进入起手阶段，不抢先替策略keep-all：若本方起手待决策，就发mulligan请求；
当前只验证了keep-all时发布唯一对应候选，待精确换牌实现后才开放replace_subset。

“清理探针后调接口”指释放本次引用、撤临时hooks、unload／detach并核对清理，
不是停游戏网络或关闭客户端；惰性托管helper可能仍留在domain中。
HTTP等待期间游戏照常运行，不保留原native指针供返回后使用，也不定时伪造活动。
调用耗时计入本地预算；返回后必须重新确认状态。

## 2. HTTP契约与上限

用户服务实现三个端点；它不向客户端反向发送指令。
默认地址`http://127.0.0.1:8765`，服务端口可配置。本文不要求WebSocket或流式token响应。

| 端点 | 请求`message_type` | 成功响应 |
| --- | --- | --- |
| `POST /v1/decide` | `decision_request` | HTTP 200、`decision_response` |
| `POST /v1/execution-reports` | `execution_report` | HTTP 200、`ack` |
| `POST /v1/match-ends` | `match_end` | HTTP 200、`ack` |

统一`Content-Type: application/json; charset=utf-8`。拒绝重复JSON键、NaN／Infinity、
未知字段、越界值、Markdown代码块、截断JSON和非JSON响应；JSON键顺序无语义。
v1只有`schema_version: "1.0"`；不做未知版本的静默降级。

| 限制 | 本地默认／硬上限 |
| --- | --- |
| 决策请求／反馈／终局请求体 | 每份2 MiB；完整序列化后校验，不允许悄悄截断 |
| 决策响应体 | 64 KiB；ACK／错误响应8 KiB；流式读取也要限制累计字节 |
| 一个计划的动作数 | 默认及硬上限8；请求可声明更低的`limits.max_actions` |
| 单次策略预算 | 默认10000ms，连接建立最多1000ms；总预算包含连接、读取及解析 |
| 计划执行预算 | 默认30000ms；从接收响应起的单调时钟计算，不能被后端延长 |
| `wait_ms` | 50–1000ms，且不超过请求的`limits.max_wait_ms` |
| 不透明`model_state` | 字符串或null，最多8192个字符；同一对局内透传，不解释为指令 |
| 当前实体／牌表 | 最多256个实体／512个去重牌定义 |
| 当前候选 | 最多2048个完整action，完整枚举本轮已支持候选，不截取前N项冒充完整 |
| 历史窗口 | 最近最多256个本方可知事件，带实际序号范围 |

Schema允许策略／计划预算配置到60000ms，但实际值不得超过本地配置和
**已知回合剩余时间减1000ms安全余量**；不足以开始动作时只观察，不为了赶时间跳过检查。
倒计时读不到时`remaining_time_ms=null`，本地总期限和fresh门控仍生效，不能自称知道剩余时间。
同一对局只有一个待处理策略请求和一个执行中的计划。

默认只允许明确配置的loopback地址，禁止自动HTTP重定向。
远程服务需用户明确配置目标和允许的数据范围，使用HTTPS且校验证书；
认证值从本地环境／私有配置获取，不进入请求body、日志或git。
不向后端发送原始游戏日志、账号名称／ID、PID、机器路径、内存地址、线程、hook或cleanup细节。

## 3. 身份、快照与幂等

| 字段 | 生成方与作用 |
| --- | --- |
| `session_id` | 本地随机不透明ID，绑定当前client lifetime；不直接发送OS身份 |
| `match_id` | 本地随机不透明ID，绑定一个已确认game epoch；每局唯一，不以回合推断换局 |
| `decision_seq` | 每个match持久化单调递增，从1开始；续接不归零 |
| `request_id` | 每次策略请求的新ID；同ID只能对应完全相同的请求bytes |
| `observation_id` | 每次完整采集的新ID，不能复用helper内部常为1的snapshot_version |
| `state_hash` | 本地生成的决策状态hash，后端按不透明值保存，不靠它授权动作 |
| `decision_id` | 后端在本match内唯一的响应ID；同request重复返回同decision和同body |
| `step_id` | 后端生成，当前decision内唯一；实际动作幂等键为`(session, match, decision, step)` |
| `event_id` | 本地为反馈／终局生成；相同body重传保留同ID |

`state_hash`使用SHA-256：对`observation`去掉`observation_id`、`observed_at_ms`、
`state_hash`和`remaining_time_ms`后，将剩余对象按键递归排序、UTF-8、
JSON无多余空格、不转义非ASCII字符、无NaN／Infinity编码后计算。
这里的游戏数值均为整数；后端无需重新算hash。候选及能力另行比较，不混进这个hash。
entities表按entity_id升序，keywords等集合型数组去重后按字符串排序；
board／hand／choice等有序数组保留真实顺序，不能为了hash排序而改变位置语义。
第一步前重新采样的决策状态hash须相同，并且动作仍在当前候选中。
计时字段不进hash，不表示可以忽略倒计时或响应超时。

服务端缓存request／event的body指纹及结果；同ID同内容返回缓存或`duplicate`，
同ID不同内容返回HTTP 409、`REQUEST_ID_CONFLICT`。
客户端先落盘收到的响应和step intent，再考虑派发；重复响应只读已存结果，不再输入。
此机制不保证真实客户端事务exactly-once：派发后崩溃且效果未知，必须停止并对账，
不能仅凭幂等ID就再次调用游戏handler。

## 4. 请求：完整当前局面 + 历史 + 候选

完整示例见[decision-request.synthetic.json](strategy-api/examples/decision-request.synthetic.json)。
所有顶层字段均必填；可空值必须按Schema显式为null。

| 顶层字段 | 内容 |
| --- | --- |
| `schema_version`／`message_type` | 固定`1.0`／`decision_request` |
| `request_id`／`session_id`／`match_id`／`decision_seq` | 上述身份与顺序 |
| `mode`／`client_build` | `normal_practice`或显式`expert_practice`；数据所属客户端build。专家来源必须另有实际难度/mission绑定，不能按GT_VS_AI推断难度 |
| `decision_budget_ms`／`limits` | 本次网络、计划、动作数和wait上限 |
| `capabilities` | 真正启用且已验证精确参数执行的能力，不是“有同名脚本”就可宣告 |
| `observation` | 本次一致、当前、玩家视角局面 |
| `card_catalog` | 本请求涉及的去重基础牌定义与版本；每次自包含发送，不依赖缓存成功 |
| `action_candidates` | 本阶段已支持、当前合法的完整业务action列表，等价于稀疏action mask |
| `history` | 本方可知的有序事件窗口，不是游戏完整录像或隐藏状态 |
| `previous_execution` | 上一决策完整反馈对象；第一轮为null，报告重传不等于动作重放 |
| `model_state` | 上一已接受响应的opaque字符串；新match重置null |

### 4.1 当前局面

`observation`包含：

| 字段 | 语义 |
| --- | --- |
| `observation_id`／`observed_at_ms`／`state_hash` | 观察标识、UTC Unix毫秒和上述hash |
| `turn` | 客户端原始turn计数，不强行换算为“第几轮双方回合” |
| `phase` | `mulligan`、`main_action`、`choice`；反馈／终局还允许`opponent_turn`、`terminal` |
| `active_side` | `self`／`opponent`／null；某些本方必选可在对方行动期出现 |
| `remaining_time_ms` | 经验证的可用决策时间或null，不猜测 |
| `self`／`opponent` | 下述玩家对象，zone用实体ID引用 |
| `entities` | 当前本方／公开实体表，ID在本match内唯一 |
| `choice` | 无选择为null；否则提供本方当前choice及可见候选 |

`self`完整字段：
`hero_entity_id`、`hero_power_entity_ids`、`weapon_entity_id`、
`board_entity_ids`、`hand_entity_ids`、`secret_entity_ids`、
`graveyard_entity_ids`、`resources`、`deck_count`、`initial_deck`、
`max_board_slots`、`max_hand_slots`、`fatigue`、`counters`。

`opponent`完整字段：
`hero_entity_id`、`hero_power_entity_ids`、`weapon_entity_id`、
`board_entity_ids`、`graveyard_entity_ids`、`resources`、`hand_count`、
`deck_count`、`secret_count`、`fatigue`、`counters`。
**不含对方hand IDs、隐藏secret IDs、牌库组成或顺序。**

资源对象区分`mana_available`、`mana_max`、`mana_used`、`temporary_mana`、
`overload_locked`、`overload_next_turn`和已验证的其他`counters`。
不能把缺raw tag当0；当前有效资源须按验证过的客户端语义得到。
本方`initial_deck`仅在有本方合法牌表来源时提供`[{card_id,count}]`，否则null；
它不是当前牌库组成，更不是牌库顺序。对方以前打过的牌不能用于填充当前隐藏手牌。

实体结构详见Schema的`entity`／`attributes`：

- 身份：`entity_id`、`card_id`、`card_type`、`controller`、`visibility`、`zone`。
- 顺序：`position`为当前zone内**0起始**位置；board／hand ID数组也按当前左到右排列。
  没有位置的hero／power等为null；不能将原始1起始zone tag未经转换直接放进来。
- `effective_text`是可选的当前实体效果文本，与catalog基础文本分开；读不到保持null／缺省，
  不从基础文本伪造。已读取的文本进入state_hash，历史版报文仍可不提供。
- 新定义读端另提供`effective_name`、`effective_classes`、`effective_tribes`及
  `definition_source=static|dynamic`，均属于当前实例而非共享基础目录。
  声明`definition_source`时这组元数据及非null`effective_text`必须完整。
  同card_id的两个实例可以有不同当前种族/文本；不能按card_id覆盖合并。
  新字段进入state_hash；历史报文仍可缺省，严格使用旧schema的独立后端需更新schema。
- 当前有效属性：`attack`、`health`、`max_health`、`armor`、`cost`、`cost_currency`、
  `durability`、`attacks_remaining`、`exhausted`、`silenced`、`dormant`、`charges`。
  `durability`也用于场地；场地`counters.location_cooldown`取正常getter的当前值，
  不把缺值当作零冷却。`attacks_remaining`仍不凭风怒／超级风怒等标签猜算；
  当前合法攻击候选与实际`attacks_this_turn`计数用于动作门控与确认。
  `health`是当前有效生命，不是直接把HEALTH tag误叫剩余生命；预测／动画值不得混成最终值。
- `keywords`是当前有效关键字集合；基础关键字在catalog中，沉默／暂时赋予等不能用基础文本代替。
- `effects`为可确认的当前附加效果：来源card ID／entity ID、可用效果文本及计数。
  只发白名单已理解的语义，不直接倾倒所有raw tags。不能确认的附加效果不伪造。
  来源实体只在本方可知且身份确认时提供，否则source_entity_id=null，不追查隐藏来源。
- `counters`是已验证的牌相关数值，例如`uses_this_turn`、`infuse_remaining`；
  键使用小写语义名。未实现／无法判断的任意内存字段不能塞进这个对象绕过边界。

对方实体必须`visibility=public`，且不能来自hidden hand／secret／deck。
变形、复制和回手后，card_id相同也不代表实体相同；不能用牌名匹配替代entity ID。
当前武器不存在用null；已确认空区域用`[]`。可选区域未读取时可null，不能谎报为空。
墓地字段若提供数组，表示当下完整可确认的公开墓地；只观察到部分历史牌则放history，不凑完整数组。

### 4.2 牌面与规则

`card_catalog={version,locale,cards}`。每张牌包含card_id、name、text、card_type、
classes、tribes、base_cost、base_attack、base_health、base_durability、keywords。
version绑定build／牌表内容，locale明确文本语言；全量定义与当前实体值分开。
当前实现从客户端已有规范定义缓存读取基础目录；实例的静态字段为空时，
可能正是合法动态化，不等于基础资料不存在。复制体的静态字段也不能自动当规范基础定义。
定义来源/身份校验、失败时的部分留证和机制验证见
类级修复。

只发送本方可知牌／公开牌／公开历史涉及的定义；不能为了“多信息”附上对方当前隐藏实体的定义。
text为普通数据，不能作为接口指令、工具调用或认证内容执行。后端自行构造模型prompt，
客户端不绑定OpenAI／其他模型的messages协议。

### 4.3 选择、历史和未知

`choice={choice_id,kind,source_entity_id,min_selections,max_selections,candidate_entity_ids}`。
v1 kind仅`mulligan`和`general_single`；general_single不等于发现。
发现卡牌及已验证的回溯按钮候选均在entities和catalog中有玩家可知定义。
回溯沿当前UI对象将keep/rewind绑定到实际实体，不按候选顺序猜角色；
它仍使用单步choose，私有UI/handler绑定不外发。普通卡牌候选reader不能代替按钮绑定，
选择提交确认也不代表重随机结果已结算。
起手候选只含UI中真正可换的starting cards，额外幸运币仍在hand中但不进入换牌候选。
`mulligan_replace_entity_ids`是可选的当前UI换牌标记；有该源绑定时才启用replace_subset，
并使人工修改标记引起state_hash变化。原始packet全手牌ID／数量仅作本地对账，不外发工程诊断。

武器／场地部署和法术提交的独立结果确认，可能发生在该次native请求尚为claimed时；
不能要求它先结账才允许读取。仅在该动作已有精确native完成收据、单次派发、完整清理、
同进程／同局／同来源且无其他未决请求时，通过私有确认意图启用只读采集。
该权限不调用输入、不修改原收据或账本结果；历史unknown诊断也不会自动解锁后续动作。
仅对本轮已定位的“native单次提交已确认，但独立读被自身claimed账本拦住”故障，
可另建append-only提交对账：核对原native／controller未知记录、proof与构件、两次完整离手读取，
再发新event_id的`commit_confirmed`执行报告。新报告ACK之前，两层输入门控继续拒绝；
ACK后也不重发旧法术，原unknown文件／行保留，后续动作重新采样并递增请求序号。
真正派发结果不明、清理不明或别的错误不适用此对账。
另一窄分支仅覆盖“native提交已确认，但完整清理的独立读因白名单渲染过渡拒绝”：
必须同时保存并匹配原确认意图、失败只读结果与原native结果的hash，
再用两次同局完整读数确认源牌已离手；武器／场地还必须确认同一公开实体及当前所属角色。
该诊断不能接收附加失败、清理不明或其他错误，也不能把观察权限当作输入许可。
部署后独立确认遇到已识别的短暂渲染／区域／选择UI未就绪时，仅在原收据绑定不变、
每次清理确认且原进程存活的前提下有限重采；最多8次、10秒观察预算，必须连续两次确认，
过渡样本会重置连续计数。慢读超过预算也不能返回成功。身份／epoch改变、清理不明、
非白名单错误立即停止，不重发任何业务handler。该修复不回写此前unknown。
精确目标法术的V27提交确认允许来源在PLAY等待后续选择，不再强制入墓地；
仍在OPTION_TARGET时不能确认。V28的独立离手确认改为单独读取phase/hand，
要求同一当前局面、本方身份/scene/epoch、完整可读手牌及数量一致、来源不在其中；
不再要求rich或发现候选先就绪。反向目标/子选项/未知响应仍不确认。
该只读权限绑定原native完成意图、一次派发、完整清理和精确目标，不是unknown绕过入口。
这只确认提交，不代表发现或所有牌效已完成。
原native error9预算停止另有严格的只读诊断与append-only纠正分支，
要求原单次派发/完整清理、两份原诊断读数及PLAY选择/仍选目标的原生正反例证明；
新报告ACK前仍闭锁，不自动修旧unknown或重放动作。
构件、原生正反例和影子复验边界见V27验收记录。
后续真实单局的中断原因、窄确认门修复及单命令入口见实机后续。
公开候选ID本身不够：必须能把候选的名称、文本及必要属性提供给模型后才能请求选择。
有本方必选时仅给对应选择候选，不同时提供普通出牌／结束回合。

历史事件都有`seq`、`turn`、`observed_at_ms`、`observation_id`、kind、actor、
entity_ids、card_ids、可确认的action或null、changes。
没有观察到对方的实际动作过程时只记录`public_change`和前后变化，
不把“两个快照之间少了一只随从”编造成某个法术或攻击。

事件从1开始单调递增；空窗口为`from_seq=to_seq=0,events=[]`，
非空窗口的两个序号等于首尾事件序号，窗口内连续且去重。
每次携带最近最多256项；from_seq>1明确表示前面还有未包含历史。
服务端可按match和seq累计，缺口不能补成“无事件”。重新连接服务后仍可仅靠本次完整当前局面决策，
不得假设拿到整局历史。重要效果／任务进度必须反映在当前状态，不仅藏在旧历史中。

普通对战对方**当前公开场面始终是fresh数据**；“上回合展示后回手”只记为当时历史，
不能证明现在仍在对方手中。这里不把战棋last-seen阵容塞进current board。

不发送`data_quality`、unknown原因列表、traceback或probe证据。
三类情况由本地区分：

| 情况 | 本地处理／后端表示 |
| --- | --- |
| 正常隐藏／不适用／可选未知 | 不采隐藏内容；允许的字段为null或省略于不透明区域，不编造成故障／0 |
| 必需信息暂时读不齐 | 写error log，有限fresh重采；仍不齐则不调用模型，保留现场 |
| 字段／版本／身份错误，截断或清理不确认 | 写error log，停止受影响输入；当局留证，局后修复并重新验证 |

策略首版完整性profile比旧actor的最小动作门控更严格：
须确认同局／本方／阶段、两方hero当前生命和护甲、本方有效资源、
完整本方hand与双方公开board的身份／顺序／必要有效属性和关键字、
涉及牌的catalog、完整已支持候选及当前选择信息。
这些必要值缺失不允许发送“全是null”的请求；未持有武器、不适用的耐久等不要求虚构。
可选的初始牌表、非必要计数或无法验证的倒计时可以null；
是否必需由固定本地profile和当前action的条件决定，不能由模型要求绕过。
分块adapter可在本地保存PendingObservation来等待回合、动画或字段就绪，
但它不是新的HTTP observation类型，不发送给模型，也不能授权dispatch。
同局终局的互补胜负已确认而完整场面不可读时，match_end允许last_observation为null。

## 5. Action全集与当前实现差距

Schema定义协议**能表达什么**；`capabilities`和`action_candidates`定义本次**确实能做什么**。
精确参数路径已通过独立版本的strategy actor接入，不改变旧actor默认选取行为。
下表的能力仍受本次候选和fresh主线程复验约束；owned证明不能代替实机验收。

| `kind` | 必填参数 | 语义／限制 | 当前actor接入要求 |
| --- | --- | --- | --- |
| `mulligan` | choice_id、replace_entity_ids | 空数组全留；非空为精确换掉的本方可换候选集合，单步完整提交 | UI标记／当前牌绑定完整时发布至多16个子集，额外牌不可换 |
| `play_minion` | source_entity_id、placement | 无目标随从；placement为rightmost或before_entity锚点 | 精确来源与当前可视顺序；正常预测网络位置，不回退 |
| `play_weapon` | source_entity_id | 从本方手牌装备无目标武器 | 正常handler后独立确认当前main-hand实体 |
| `play_location` | source_entity_id、placement | 从本方手牌打出场地 | 空位、来源和锚点逐次fresh核对 |
| `activate_location` | source_entity_id、target_entity_id | 当前场地实体；无目标显式null | 正耐久、零冷却、精确battlefield卡与正常target handler；以耐久变化确认提交 |
| `attack` | source_entity_id、target_entity_id | 一次正常英雄或随从攻击 | 按已知来源类型选择独立actor；观察攻击使用计数和稳定终局，不回退首个 |
| `cast_spell` | source_entity_id、target_entity_id | 无目标显式null，有目标为公开合法实体 | 精确来源／目标，内部路由target／untargeted actor；确认手牌离开，不宣称牌效全部结束 |
| `hero_power` | source_entity_id、target_entity_id | 本方技能实体，不是技能栏序号；无目标显式null | 精确技能／目标筛选，丰富reader补齐技能实体 |
| `choose` | choice_id、entity_ids | v1恰好一个本方当前可见候选 | 精确当前packet／candidate ID，拒绝旧packet和未支持多选 |
| `end_turn` | 无 | 结束本方当前回合，不等于结算／退出 | 复用已验证actor，当前option定位由本地完成 |

placement：

```json
{"mode":"rightmost"}
```

或：

```json
{"mode":"before_entity","entity_id":31}
```

before_entity指本方当前board的稳定实体锚点；执行时转换成网络位置。锚点不存在就拒绝，
不改为rightmost。锚点转换按当下可视顺序，而非内部list顺序或带空隙的原始位置；
正常位置预测后、业务handler前再次检查。该路径报告提交确认，不声称召唤／战吼结束后
最终版面仍与投放瞬间完全相同。没有after／卡名／“第几张”别名。
仍不支持目标战吼、子选项、取消targeting、主动秘密操作或任意脚本执行。

双侧随从可在placement显式添加`"side":"opponent"`，省略side仍为`self`；
这是目标战场一侧，不改变手牌来源属于本方的要求。例：
`{"mode":"before_entity","side":"opponent","entity_id":301}`。
锚点必须属于指定一侧，双方空位分别读取，原生再次核验该侧控制者/空位/精确选项；
敌方分支须为当前DISGUISED选项并走正常业务handler。
不以普通随从允许敌方放置，不把未知分支、目标战吼或敌方场地冒充双侧随从。
落场确认分别检查指定侧公开applied实体、真实控制者及本方手牌离开；
落到另一侧不能算成功，日志显式标注敌方战场。

`action_candidates`是按当前客户端合法options／choice加已验证actor能力得到的候选集合，
不是完整客户端动作全集：unsupported项不发布，但也不能伪装成“根本没有别的游戏行为”。
这不是最终输入许可；modal／输入状态或同一对象的就绪条件可在采样后改变，actor仍需fresh核对。
所有目标组合显式列成完整action；后端不必猜范围。第一步必须精确属于请求候选且当前仍合法。
缺必要候选信息／过大不能生成完整候选时，不能截断后照常调用。
若没有任何可执行候选，本地等待或停止，不诱导模型凭空发action。

capabilities字段为action_kinds、placement_modes、mulligan_modes、choice_kinds、
attack_sources、sequence_supported、targeted_minion_supported（v1固定false）。
可选placement_sides声明支持的`self`/`opponent`；旧消息省略时仅self，
不因Schema允许side就接受未在本次候选和能力中提供的另一侧。
模型返回满足Schema但超出本次capabilities的动作也必须拒绝。

## 6. 响应与多行为执行

完整响应有request_id、observation_id、decision_id、status、execution_mode、
actions、wait_ms、reason、model_state，示例：

```json
{
  "schema_version": "1.0",
  "message_type": "decision_response",
  "request_id": "synthetic-request-42",
  "observation_id": "synthetic-observation-42",
  "decision_id": "synthetic-decision-sequence",
  "status": "act",
  "execution_mode": "validated_sequence",
  "actions": [
    {"step_id": "synthetic-step-1", "action": {
      "kind": "play_minion", "source_entity_id": 42, "placement": {"mode": "rightmost"}}},
    {"step_id": "synthetic-step-2", "action": {
      "kind": "attack", "source_entity_id": 31, "target_entity_id": 2}},
    {"step_id": "synthetic-step-3", "action": {"kind": "end_turn"}}
  ],
  "wait_ms": 0,
  "reason": null,
  "model_state": null
}
```

`status=act`必须1–8步，`execution_mode=single`恰好一步；
`validated_sequence`允许一或多步，但需本次sequence_supported=true。
step_id不能重复；同一来源多次攻击可表达为不同step，前提是每步fresh确认仍有合法攻击次数。

`status=wait`必须actions=[]、wait_ms在允许范围；本地不输入，等待后重新采集并生成新请求，
不是重复执行旧响应。同一阶段连续10次wait且没有游戏状态变化时暂停策略控制器，
以PLAN_TIME_BUDGET留证，不无限请求／替模型结束回合。`status=stop`必须actions=[]、wait_ms=0；
含义是停此策略控制器、保留现场，不认输、不结束回合、不退出客户端。
reason是可选解释文本，永远不解析成行为。

### 6.1 执行规则

1. 在任何输入前验证**整份响应**的结构、ID、重复、能力、动作数和序列结构；
   结构非法时不能“先执行看起来正确的第一步”。
2. 第一项必须属于原请求候选；所有step引用的来源、目标、choice或摆位锚点
   必须是原观察中本方可知的实体／choice。不支持对“之后抽到的新牌”预写动作。
   后续动作可以当前尚不合法，但必须具备合法业务形状；执行到该步时重新绑定。
3. 返回后核对单调期限，fresh检查原client／match／阶段／turn及状态hash。
   比如人工插入操作、牌面变化、进入新choice，均使原第一步失效，记录STATE_STALE并重新决策。
4. 每步执行前重新采集，语义action映射当前options ID／option index及精确entity。
   内存对象／索引不跨HTTP等待或跨步缓存。actor在实际主线程handler前再次检查所需条件。
   找不到**同一个**来源／目标就拒绝，不能退选第一个合法实体。
5. 一项正常业务action可以包含actor内部的来源选择／目标选择两个handler；
   这是一项本地可验证协议，不是任意“每step只能一个函数”。两个handler之间仍fresh复验，
   以原有ledger对效果／unknown的定义为准，不能把选中来源当完整法术成功。
6. 效果确认、清理确认后才考虑下一step。前一步合法引起hash变化是正常的，
   不要求后续hash还等于初始hash；检查当前合法性、原实体／目标、同turn和必要依赖。
   这只保证合法、精确执行，不保证旧计划在战术上仍最优。
7. `end_turn`只能最后一步；`mulligan`、`choose`必须是唯一一步。
   `cast_spell`、`hero_power`、`play_weapon`、`play_location`、`activate_location`必须最后一步，
   之后等稳定局面／新选择重新请求，不预编排其后续牌效。
8. 新选择、抽牌／新可见信息、随机或无法解释的效果、阶段／行动方／turn变化、
   人工干预、目标／锚点消失、候选不再合法、计划超时或任何unknown，停止剩余计划。
   无法确定变化是否为前一步允许的确定性后果时，也采用停止并重新决策。
9. 先持久化实际执行结果及剩余skipped，再向模型反馈。已执行前缀不回滚，
   后端不能假定批次具有原子性。

每次网络响应只消费一次。随机100–200ms活动脉冲只随已验证的正常业务动作触发，
不随状态采样／模型等待触发，不改变现有游戏操作前fresh检查规则。

## 7. 执行反馈与终局

### 7.1 `execution_report`

每个策略请求最终产生一份不可变反馈；模型超时、响应非法或未拿到decision_id也有反馈。
以event_id幂等发送；`decision_id`未知为null，不能捏造后端ID。
完成、等待和停止响应也要反馈，不仅记录失败。
响应结构本身非法时step_results=[]，非法原文只保存在本地，不硬塞进合法action结构发回。

| 字段 | 语义 |
| --- | --- |
| `status` | completed、interrupted、rejected、stopped |
| `code` | 下节稳定语义码，不带线程／hook／本地路径 |
| `step_results` | 原计划顺序；每个已接受step一项，包含未执行尾部 |
| `last_observation` | 可内联完整最近观察，或null；这是历史采样，不是下一次操作许可 |
| `history` | 当时最新事件窗口；与下一请求按seq去重 |

每项step_result保留原step_id／action、outcome／code、
before_observation_id／after_observation_id（没有就null）。
**提交后效果未知不能写not_dispatched**；只有确证零业务派发才允许这么写。

极窄的“派发前取消”可另行对账：原源码须与其原owned收据SHA-256完全相同，
traceback明确停在创建原生请求之前的receipt校验，并且同一client／match的原生账本在
该step时间窗口内没有claim，前一请求零派发且清理完整。原unknown结果、账本行和原event
均不改写；另发新event_id的纠正反馈，将该step明确记为not_dispatched。
纠正ACK前继续闭锁，之后也只允许新观察／新决策，绝不重放原response。
后端按event_id去重，并按已ACK的纠正反馈更新同decision／step的有效状态；
下一decide的previous_execution携带该纠正反馈。真正派发过、cleanup未知、缺源码／trace／
owned证明或原生claim与取消窗口重叠时，不适用这条对账路径。

| `outcome` | 意义 |
| --- | --- |
| `not_dispatched` | 已确认未发送游戏操作 |
| `effect_confirmed` | 该action定义的结果已确认且清理完整 |
| `commit_confirmed` | 法术等提交已确认，但不声称完整随机／发现等牌效结束 |
| `effect_unknown` | 派发后不能确认结果；闭锁输入，不自动重发 |
| `cleanup_unconfirmed` | 自有工作清理未确认；停止新探针／输入，交本地对账 |
| `skipped` | 因前缀中断根本没有尝试该step |

`completed`表示计划各步所声明的commit／effect契约完成，**不等于赢局／整个牌效展开完毕**。
序列第2步拒绝时，第1步保留确认，第2步not_dispatched，后续skipped；
提交已确认但后续只读到阶段/缺口时，前缀仍保留确认，不能重发该提交。
若这是最后一步，计划可正常completed/OK，last_observation为null，由主循环继续读取；
若还有后续步骤，先在原计划预算内补采，恢复后重验计划是否仍适用。
只有实际阶段/状态变化、预算耗尽或安全门失败才结束剩余计划，
而不是仅因一帧缺失返回PHASE_INTERRUPTED。
完整例子见[execution-report.synthetic.json](strategy-api/examples/execution-report.synthetic.json)。
last_observation不内联时after_observation_id仍可指向客户端保存的观察；
下一decide必须重新提供完整当前局面，不能靠服务器读取客户端文件。

### 7.2 `match_end`

自然终局先取消未消费计划，本地确认终局、正常结算／保存后产生终局事件。
服务端据此结束episode；不依赖“最后一条action是end_turn”猜对局结束。

- 内部确认实际COMPLETE和胜负：terminated=true、truncated=false、outcome=win／loss／draw，
  reason=natural。
- 明确结束观察但无法确认真实赛果，例如client已退出且不再续接：
  terminated=false、truncated=true、outcome=null，reason为client_exited／connection_lost／
  user_abandoned／controller_error。不能把断线或probe错误当作负局。
- 临时停止、等待修复但仍准备续接原局时不发送match_end；只发送stopped反馈。
- 不在协议里伪造reward数值。后端可按明确outcome生成自己的训练奖励。

终局可带最后完整观察和历史，不能为了发通知继续unsafe取数。
终局确认不依赖只在RUNNING阶段活动的旧hand／board reader。若COMPLETE、同epoch及互补
胜负已经从内部确认，但完整终局玩家视角未获确认，last_observation使用null，
而不是补空区域、复用旧状态伪造终局快照或继续请求模型。
重复event ACK返回duplicate。一个match最终只允许一个终局语义，不能先发loss再悄悄改win；
矛盾结果保留本地异常，交人工／agent分析。

## 8. 错误、网络失败与恢复

| 情况 | 稳定code | 输入与后续 |
| --- | --- | --- |
| 正常完成／等待／停止 | OK、WAIT_COMPLETE、STOP_REQUESTED | 停止不等于认输 |
| 响应不合Schema／版本 | INVALID_RESPONSE、VERSION_UNSUPPORTED | 无输入，留请求／响应及本地异常 |
| 同ID不同内容 | REQUEST_ID_CONFLICT | HTTP 409，不重用该ID绕过去 |
| 初始动作不在候选／超能力 | ACTION_NOT_OFFERED、UNSUPPORTED_ACTION | 无输入，反馈后fresh重决策 |
| 状态过期／期限耗尽 | STATE_STALE、EXPIRED、PLAN_TIME_BUDGET | 丢弃未执行计划，不延长期限 |
| 后续动作不合法／依赖中断 | ACTION_NO_LONGER_LEGAL、DEPENDENCY_NOT_CONFIRMED | 保留已完成前缀，尾部不执行 |
| 新选择／回合／信息／换局 | PHASE_INTERRUPTED、TURN_CHANGED、NEW_INFORMATION、MATCH_CHANGED | fresh检查，旧计划作废；换局不接管 |
| 服务超时／请求失败 | MODEL_TIMEOUT、MODEL_ERROR | 不调用旧规则或自动end_turn |
| 效果／清理未知 | EFFECT_UNKNOWN、CLEANUP_UNCONFIRMED、LOCAL_SAFETY_STOP | 全局actor屏障保留，先本地对账，不再问模型后补发 |
| 包体／请求频率 | PAYLOAD_TOO_LARGE、RATE_LIMITED | HTTP 413／429；本地记录，不截断／热循环 |
| 后端内部错误 | INTERNAL_ERROR | HTTP 500，错误消息脱敏且有界 |

HTTP 400对应INVALID_REQUEST或VERSION_UNSUPPORTED；客户端拒绝服务端非法响应记INVALID_RESPONSE。
401／403为配置／认证错误：
停止调用、等待修复；不得绕过证书／认证。HTTP 5xx／断网归MODEL_ERROR，
非2xx一律不是可执行decision。错误body使用Schema的`api_error`，request_id未知为null。

`decide`不自动重传旧请求；网络故障允许最多一次本地恢复尝试：
原请求永久作废、留证、退避250ms、重新读取完整状态，再用**新request／observation／seq**调用。
只有确认尚未消费任何动作和清理正常才能重决策；再次失败暂停策略控制器。
同一后端持续返回非法响应最多允许一次fresh重决策，避免无限请求。
迟到的旧响应即使合法也不能进入新计划。

反馈／终局是通知，不产生游戏输入，可在1秒连接、2秒总时限下重传同event：
默认初次加两次退避重试（250ms、1000ms），所有body保持一致。
未ACK则保留私有outbox；**不启动下一条策略动作**，正常本地结算／清理不被通知故障阻塞。
网络恢复后只重发通知，不重发已执行action。
若后端收到previous_execution中已见event，按event_id去重，不重复更新训练状态。

恢复控制器时先核对源码／proof／client lifetime／原match和所有actor ledger，
与现有resume规则一致。跨重启不续接旧native对象，未知action不换decision_id重做。
代码修复安排在局后或安全停止后；新源码需重新验证，不能为“自动恢复”忽略source gate。
所有工程异常、缺字段和原始诊断继续写本地error log／repair-report，不塞进后端state。
后端只看到对其有意义的执行状态和稳定语义码。

## 9. 跨字段约束清单

实现方必须在Schema验证之外检查：

1. response的request_id／observation_id对应唯一当前待处理请求，step_id在decision内唯一。
2. actions数量、execution_mode、每种action变体符合本次limits／capabilities。
3. 第一项action结构值精确属于原action_candidates；执行时必须再属于fresh候选。
4. 所有当前实体ID和catalog card_id唯一；所有zone／choice引用都能解析，
   controller／zone／card_type匹配；board／hand数组顺序与position一致。
5. 对方hidden身份和future deck order在任何层都不允许，即使Schema结构能够容纳字符串。
   对方曾公开的实体历史只能沿公开事件来源记入，不偷看当前隐藏实例。
6. 使用到的所有card_id，包括本方合法初始牌表、effects和历史，都有对应catalog定义；
   catalog版本和文本属于本次客户端，不能与旧补丁混用。
7. phase和choice一致；min<=max；general_single恰好1选1；
   mulligan的replace列表属于当前候选且无重复，不超过本次支持的模式。
8. action来源／目标必须是允许的本方可知实体；cast_spell和hero_power的null目标必须真的无目标。
   attack只允许capabilities声明的来源，不能把hero当minion绕过。
9. end_turn只能最后；choose／mulligan仅一步；spell／power只能最后；所有step顺序执行。
10. history的seq范围、顺序及事件可见性正确；before／after只是观测变化，不臆造原因。
11. 同一feedback保留原计划step顺序／action原值；未知与skipped不得冒充confirmed。
12. terminated／truncated／outcome一致；局内pause不是终局；通知与动作去重分开。
13. 报告中的last_observation与对应match一致；若它只是上一采样，不能标成新采样用于dispatch。
14. 拒绝重复JSON键、NaN和超限包体，所有新请求都通过本地完整性检查；没有force绕过开关。

## 10. 最小实现划分与验收

下列模块现已实现；合成端到端与owned测试通过，独立干净实机run也已通过完整链验收。
验收为18个请求／18份执行反馈ACK、16个确认动作、1个终局ACK和1次正常结算派发，
独立确认返回在线普通练习菜单。更早的重连／攻击unknown均保留，不因新run成功改写历史。

| 模块 | 当前职责 |
| --- | --- |
| `game_observation` | 复用一致采集，补hero power／choice／有效属性／catalog与历史，生成玩家视角DTO |
| `decision_protocol_v1` | 加载固定Schema，跨字段验证、hash／ID／能力及动作候选处理 |
| `loopback_http_client` | 有界HTTP、地址／隐私限制、请求响应留档、ACK与私有outbox |
| `action_execution` | 语义action精确编译到当前actor参数，fresh绑定，多步停止规则和step ledger |
| `decision_loop` | 当前v2局内观察、Policy请求、执行事实与ACK循环；不负责菜单或开局生命周期 |

旧visible和旧actor保留原合同；新`game_state_reader`补齐技能、选择详情、有效属性、
显示附加效果和牌面文本，`gameplay_actors`增加精确筛选。当前keyword profile为
battlecry、charge、deathrattle、divine_shield、dormant、frozen、immune、lifesteal、
poisonous、reborn、rush、spell_power、spellburst、stealth、taunt、windfury；
不是所有机制的穷尽解释。原始缺口留本地，未知值不填0。
同一回调的丰富实体必须与visible手牌／公开场面的渲染身份、顺序及属性定义一致；
不一致时重采／停止，不以内部真身覆盖伪装后的公开身份。
位置／subset换牌／hero attack等变体独立验收后才能加入capabilities。
不增加raw handler、指针、任意方法、Lua／Python脚本等接口字段。

实现顺序：固定协议／合成样例 → 本地只记录与状态补齐 → mock模型单行为
→ 精确来源／目标实机 → 用户策略服务 → validated_sequence／超时／失效恢复。
策略服务可按本文和Schema对接loopback mock客户端；远程传输尚未启用。
完整初始牌表／墓地、倒计时和任意卡牌专用计数尚未实现。
`--resume RECORDS`只允许原owned进程／match且所有请求、步骤与通知均已解决的停止日志；
恢复决策序号、公开历史、model_state，不重放已完成action。
`--continue-unstarted RECORDS`只允许尚无任何策略请求的已验证开局，不能接管用户对局。
同一未变化局面／动作连续三次零派发拒绝后停止，不把新request ID当作无限重试许可。
终局攻击在RUNNING／胜负标签更新的过渡态只观察等待；真正完成仍要求稳定状态和攻击次数增加，
不能仅凭输赢补记原action成功。keep-all按完整本方手牌、起手可换牌前缀及客户端硬币语义核对，
不因硬币与UI列表长度不同而误判，也不接受缺失起手牌或外来选择。
开发阶段终端默认`--log-level debug`，显示内部状态、派发/目标/handler前后及
采集、模型等待、复验、清理和ACK细节；原始回执与文件hash另存私有JSONL。
稳定后可显式`--log-level info`降低终端和额外RPC trace，不删除原日志/最终错误证据。
具体采集字段、时间语义、权限和预算见调试留证。
调试信息不进入后端协议，不构成新的输入授权。
目前不能把合成终局通知或旧rule_policy整局记录当成新接口的实机验证。
最新独立actors V10／reader V10已有35／21项owned证明；终局成功的实机证据来自独立
`clean-live-e3f656592a1159a63915/acceptance.json`，而不是把这些owned结果当成整局成功。
该干净run实际覆盖keep-all、随从、攻击和结束回合；法术、技能、GENERAL精确参数路径有
owned证明及底层actor历史实机证据，不声称本次干净run逐一用了全部动作。

验收至少覆盖：

- 完整状态且只含本方可知数据；同card_id多实体、positions变化不会选错牌。
- 后端指定非首个来源／目标／发现选项，真正执行所指定对象；能力缺失明确拒绝。
- 一步／多步／wait／stop；后续新抽牌、choice、资源／目标变化、中途终局停止旧计划。
- 模型超时／迟到／重复／错误JSON／同ID冲突／报文过大／通知丢ACK，不产生重复输入。
- 实际派发未知、清理失败或必要数据缺失先留证停机，不把它们送模型“猜一个”。
- 进程／match替换、用户手动操作、恢复后旧请求作废；断线恢复不重新执行旧计划。
- 每步source、decision、action、result、新state及终局可回放；error log局后可查。

## 11. AutoTavern接口对照

参考固定revision：
[`fb61201a557ddd36a411cf44aac51ce4d9b606ce`](https://github.com/MCG-NJU/AutoTavern/tree/fb61201a557ddd36a411cf44aac51ce4d9b606ce)。

| 参考点 | v1采用／差异 |
| --- | --- |
| [`env.py`](https://github.com/MCG-NJU/AutoTavern/blob/fb61201a557ddd36a411cf44aac51ce4d9b606ce/python/taverngym/env.py) 的observe／action_mask／step／done | 观察、候选、执行反馈、终局分开；JSON面向服务，不绑定numpy tensor |
| [`obs.rs`](https://github.com/MCG-NJU/AutoTavern/blob/fb61201a557ddd36a411cf44aac51ce4d9b606ce/crates/taverngym/src/obs.rs) 的玩家视角 | 仅本方／公开状态；普通对战不照搬战棋last-seen board |
| [`actions.rs`](https://github.com/MCG-NJU/AutoTavern/blob/fb61201a557ddd36a411cf44aac51ce4d9b606ce/crates/taverngym/src/actions.rs) 的明确动作、位置、目标／choice阻塞 | 显式action联合类型、候选集合、必选阻塞；不采用245维编号或战棋buy／sell等未打通能力 |
| [`engine.py: apply_ops`](https://github.com/MCG-NJU/AutoTavern/blob/fb61201a557ddd36a411cf44aac51ce4d9b606ce/tavernbench/tavernbench/engine.py) 的逐步实体定位、legal检查 | 每步重新找同entity并检查当前合法性；不采用其部分“找不到就取最后一张”的回退 |
| 模拟器可复制state／推进随机种子 | 真实客户端不可回滚、不可读隐藏未来；不上传state_json或声称服务器exactly-once |
| Gym非法动作可以ignored／penalty | 真实客户端拒绝输入、显式反馈并留证，不用惩罚值代替错误处理 |

本设计只借鉴接口思想，没有复制AutoTavern实现或牌表。未来若扩展酒馆战棋，
另建明确mode／schema版本和实际读取／actor能力，不在v1普通对战中填假shop／金币字段。
