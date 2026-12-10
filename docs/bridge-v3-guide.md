# V3 桥接架构与新通道开发指南

本文档说明仓库中 **Bridge → Game Service → Policy Service** 三层脚手架的设计原理，以及如何在自建合成靶机（`v3-owned-host`）上开发和验证新的 C# 只读／动作通道。

---

## 1. 三层架构总览

```mermaid
flowchart TB
    subgraph CLI["开发探测与演示客户端"]
        PRB["python -m mono_gameplay.bridge.probe<br/>(status / dump / path)"]
        DEMO["service_stack run-demo"]
    end

    subgraph Stack["常驻服务栈 (service_stack)"]
        PS["Policy Service (:8765)<br/>random / warrior_beam / warrior_llm_v8 ..."]
        GS["Game Service (:8764 控制面 + :18764 /v1/read)"]
    end

    subgraph Storage["本地状态权威 (local/)"]
        CS["control-state.sqlite (WAL)<br/>action_leases + reconciliation_events"]
        DS["MatchJournal (strategy.sqlite)<br/>v2_executions + v2_outbox"]
    end

    subgraph Host["自建合成靶机 (v3-owned-host + LabFixtures.dll)"]
        DYLIB["libmonobdwgc-2.0.dylib 静态导出<br/>mono_runtime_try_invoke / mono_runtime_invoke"]
        CMOD["resident_engine.c (Frida CModule)<br/>command_mailbox 优先于 read_mailbox"]
        DLL["LabBridgeDemo.dll<br/>ReflectProbe + ScaffoldReaders + ScaffoldHandlers"]
    end

    DEMO -->|POST /v1/run_demo_match| GS
    PRB -->|POST /v1/read 零锁转发| GS
    GS -->|POST /v2/handshake, /v2/decide, /v2/events| PS
    GS --> CS
    GS --> DS
    GS -->|64-hex demo_probe_nonce 强校验<br/>real_attach_count=1| CMOD
    CMOD --> DYLIB
    CMOD -->|UnitySynchronizationContext.ExecuteTasks 边界| DLL
```

---

## 2. 核心设计机制

### 2.1 零 Mono JIT 代码页挂钩与主线程 Seam 捕获
- `resident_agent.js` 只挂接 `libmonobdwgc-2.0.dylib` 的两个静态 C 导出函数：`mono_runtime_invoke`（外层）与 `mono_runtime_try_invoke`（内层）。
- 当外层与内层调用同时命中主线程上的 `UnitySynchronizationContext.ExecuteTasks`（通过编译期提取的 Assembly Name + MVID + TypeToken + MethodToken 精确识别）时：
  - **`on_inner_enter`**（队列委托执行前）：若存在挂起的 `op=3`（Close/Cancel），立即在委托执行前将其标记取消，实现安全的零派发撤回；
  - **`on_inner_leave`**（队列排空后、主线程安全点）：每次最多执行 **1 个**邮箱请求，且 **`command_mailbox` 严格抢占 `read_mailbox`**，保证高频只读采样永远不会饿死控制指令。

### 2.2 编译期元数据 Token 绑定（`Profile.demo.g.cs`）
- `mono_gameplay/bridge/builder.py` 调用 `offline_il` 中的 `MetadataIndex.dll`（基于 `.NET System.Reflection.Metadata` 只读解析 PE 表，不加载执行目标 DLL），提取目标类型、字段、方法 Token 与枚举常量，生成纯数据表 `Profile.demo.g.cs`。
- C# `Metadata.cs` 在首次解析成员时同时核对 **程序集 MVID** 与 **MetadataToken**；若目标签名变更，在构建或预检阶段立即显式报错，绝不在运行期盲猜内存偏移。

### 2.3 `op=0..4` 动作生命周期与 WAL 租约
每个会修改状态的动作通道均实现 `IActionHandler` 并由 `dispatcher.execute_leased_action` 驱动：
- `op=0`（`InspectAndPrepare`）：主线程校验前置条件，返回 `snapshot_version`；
- `op=1`（`Queue`）：核对 `expected_version` 与剩余 TTL，通过 `SynchronizationContext.Post` 投递单次委托；
- 委托触发时先执行 `RecheckAndDispatch` 二次复检，通过后才真正修改状态并将 `dispatch_attempts` 置为 `1`；
- `op=2`（`PollCompletion`）：轮询动作完成态；
- `op=3`（`Close`）：释放引用并关闭槽位；若 `dispatch_attempts > 0` 且未完成，C# 通道置 `OutcomeUnknown = true` 且 SQLite `action_leases` 记为 `unknown`，阻断后续同目标动作；
- `op=4`（`ResolveUnknown`）：外部通过只读 `Game Truth` 确认状态已推进后，零派发清理 C# 锁存门并在同一 WAL 事务中写入对账事件。

---

## 3. 免重编反射探针（`bridge.probe`）

开发新通道前，可直接通过 `read.reflect_probe` 查看目标程序集中的类型结构与实时字段值，无需重编桥接 DLL：

```sh
# 若常驻栈已启动，自动走 :18764 /v1/read 零锁 HTTP 转发
local/mono-probe-venv/bin/python -m mono_gameplay.bridge.probe status
local/mono-probe-venv/bin/python -m mono_gameplay.bridge.probe dump GameState
local/mono-probe-venv/bin/python -m mono_gameplay.bridge.probe path GameState.s_instance.OppHeroHp
```

也可以在 Python 测试或脚本中直接针对 `OwnedHostProcess` 调用：

```python
from mono_gameplay.bridge import BridgeRuntime, OwnedHostProcess, build_all, probe

manifest = build_all()
with OwnedHostProcess(manifest) as host:
    rt = BridgeRuntime(host.target, owner_nonce=host.nonce, manifest=manifest)
    try:
        print(probe.dump_type("GameState", runtime=rt, host=host)["snapshot"])
    finally:
        rt.close()
```

---

## 4. 新增 C# 读写通道的标准步骤（Agent SOP）

1. **在靶机或目标模型中确认成员签名**：
   - 在 `mono_gameplay/bridge/csharp/Fixtures/ScaffoldFixtureGraph.cs` 中定义或确认合成靶机状态字段／方法；
   - 在 `mono_gameplay/bridge/builder.py` 的 `TYPE_ROLES`、`DECLARED_FIELDS`、`DECLARED_METHODS` 或 `DECLARED_ENUM_CONSTANTS` 中登记所需成员。
2. **编写 C# Handler**：
   - 只读通道：在 `csharp/Readers/` 下实现 `IReadHandler`，保证零状态写入；
   - 动作通道：在 `csharp/Handlers/` 下实现 `IActionHandler`，在 `InspectAndPrepare` 和 `RecheckAndDispatch` 中均校验场景、回合与目标身份；
   - 在 `csharp/Core/BridgeEntry.cs` 的 `EnsureInitialized()` 注册通道名称。
3. **运行靶机与合约测试闭环**：
   ```sh
   local/mono-probe-venv/bin/python -m tools.run_tests contract
   local/mono-probe-venv/bin/python -m tools.run_tests owned
   ```
   确认正反例（含前置条件不满足时的零派发拒绝与句柄配平）全部通过。
