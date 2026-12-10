# Agent 开发与架构安全规范

本仓库是研究型架构脚手架。修改桥接层、协议层或策略模块前，请先阅读 [`docs/README.md`](docs/README.md) 与 [`docs/bridge-v3-guide.md`](docs/bridge-v3-guide.md)。

## 1. 合规与自建靶机硬边界

- **仅限连接自有合成靶机（`v3-owned-host`）**：`BridgeRuntime` 与 `resident_agent.js` 必须保留 64 位随机 `owner_nonce` 强校验，严禁添加扫描、注入或控制任何第三方商业游戏客户端、战网启动器或绕过反作弊／防暂离机制的代码。
- **零专有资产入库**：禁止向仓库提交任何第三方 `.dll`、动态库、反编译源码、批量导出的商业程序集字段表或个人对局原始日志。本地构建与测试产物一律写入 Git 忽略的 `local/`。

## 2. 原生插桩与 Mono JIT 内存安全铁律

由 [`tests/test_no_jit_hooks.py`](tests/test_no_jit_hooks.py) 在每次 `contract` / `full` 测试中静态强制检查：

- **严禁挂钩或修改 Mono JIT 代码页**：在 macOS ARM64 上，内存页大小为 16 KB，Mono 会将数十个 JIT 编译后的 C# 方法放入同一共享 `rwx` 页，后台线程可能并发写入新方法或跳板。对任何托管 JIT 方法执行 `Interceptor.attach`、`mono_compile_method` 或 `Memory.protect` 会临时将该页改为 `r-x`，引发并发写入线程 `SIGBUS (KERN_PROTECTION_FAILURE)` 崩溃。
- **仅挂钩预编译静态导出**：Frida `Interceptor.attach` 只允许挂接 `libmonobdwgc-2.0.dylib` 的静态导出函数 `mono_runtime_try_invoke` 与 `mono_runtime_invoke`。
- **零 C# 字符串拼接**：所有托管桥接逻辑必须作为标准多文件 C# 源码放在 `mono_gameplay/bridge/csharp/` 下由 Roslyn `csc` 编译，严禁在 Python 中拼接 C# 源码。
- **GC 句柄严格配平**：C 引擎中每次 `mono_gchandle_new_v2` 必须在同次操作退出前 `mono_gchandle_free_v2`，由 `op_quiescent()` 校验 `handles_allocated == handles_freed`。

## 3. 动作预检与双权威恢复原则

- **原生状态优先，未知不猜**：只读通道如实反映当前托管状态；缺失或不适用保留 `null` / 未知，不得用历史推算伪造当前状态。
- **`op=0..4` 四阶段动作纪律**：
  1. `op=0`（Inspect）：主线程只读预检并生成 `snapshot_version`；
  2. `op=1`（Queue）：校验版本号与 TTL 后投递至 `UnitySynchronizationContext`；
  3. 主线程实际执行委托前必须立即二次复检（`RecheckAndDispatch`），若状态已变则零派发拒绝（`dispatch_attempts == 0`）；
  4. 已派发但未确认完成的动作标为 `unknown`，严禁自动重发；必须经独立 `Game Truth` 核实后通过 `op=4`（`ResolveUnknown`）幂等解除锁存。

## 4. 验证要求

新增或修改模块后，按 [`docs/testing.md`](docs/testing.md) 运行对应分层测试：
- 修改桥接／C／C#／服务栈：运行 `python -m tools.run_tests contract` 与 `python -m tools.run_tests owned`；
- 修改协议／策略：运行 `python -m tools.run_tests fast` 与 `python tools/evaluate_policy_benchmark.py --policy warrior_beam`。
