# 测试分层与评测指南

所有测试均在离线环境或自建合成靶机（`v3-owned-host`）上运行，不接触任何外部商业游戏客户端。

## 1. 测试分层（`tools/run_tests.py`）

| 层级 | 命令 | 覆盖范围 |
| --- | --- | --- |
| `targeted` | `python -m tools.run_tests targeted tests.test_bridge_v3_owned` | 仅运行指定的模块、测试类或方法 |
| `fast` | `python -m tools.run_tests fast --quiet` | 纯离线协议、状态机、模拟推演、WAL 租约与 LLM/Beam 策略单测 |
| `contract` | `python -m tools.run_tests contract` | 静态架构安全扫描：零 Mono JIT 页 Hook、零源码拼接、强制 `owner_nonce` 与零商业客户端目标字符串 |
| `owned` | `python -m tools.run_tests owned` | 在真实 C/Mono 靶机 `v3-owned-host` 上验证 Frida 挂接、400KB 读取句柄配平、`op=3` 入桥前取消、`op=4` 结案及三层 HTTP 完整对局 |
| `full` | `python -m tools.run_tests full --quiet` | `fast` + `contract` + `owned` 全量回归 |

## 2. 离线策略基准评测（`tools/evaluate_policy_benchmark.py`）

```sh
# 火炮战 38 题公开脱敏题库（Beam Search 基线，无需模型网关）
python tools/evaluate_policy_benchmark.py --policy warrior_beam

# 竞技场 4 题合成机制题库
python tools/evaluate_policy_benchmark.py --policy general_llm --suite arena_mechanics
```

若本机 `:5001` 运行了兼容 `/v1/responses` 与 `/v1/chat/completions` 的本地代理网关，可运行可选的多模型兼容性烟雾测试：

```sh
HS_LIVE_LLM_COMPAT=1 python -m unittest -v tests.test_llm_model_compatibility
```
