# 本地工具链与靶机构建说明

项目通过 `offline_il/tooling.py`、`mono_demo/tooling.py` 与 `mono_gameplay/bridge/builder.py` 在本地 `local/` 目录内完成全部构建，不修改系统全局环境。

## 1. 固定版本离线工具链（`offline_il`）

执行以下命令自动下载并按 SHA-512 校验固定版本的 `.NET SDK 10.0.403` 与 `ILSpyCmd 11.2.0`：

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m offline_il.tooling bootstrap
```

多工作树开发可通过环境变量 `HS_LAB_TOOLCHAIN_DIR=/path/to/shared/local/offline-il` 零拷贝共享工具链。首次调用 `metadata_index_dll()` 时会自动用本地 `.NET SDK` 编译纯只读 PE 元数据提取器 `MetadataIndex.dll`。

## 2. Unity Mono 运行库解析与 `v3-owned-host` 构建

`mono_demo/tooling.py` 从官方开源仓库 [`Unity-Technologies/mono`](https://github.com/Unity-Technologies/mono) 拉取并按 Git blob SHA-1 校验 Mono C 嵌入头文件，随后链接本机 Unity Mono 运行库（`libmonobdwgc-2.0.dylib`、`libmono-native.dylib`、`mscorlib.dll`）编译原生测试宿主 `v3-owned-host`。

可通过以下环境变量显式指定运行库路径：
- `MONO_RUNTIME_DYLIB_PATH`：`libmonobdwgc-2.0.dylib` 路径
- `MONO_NATIVE_DYLIB_PATH`：`libmono-native.dylib` 路径
- `MONO_CORLIB_DLL_PATH`：`mscorlib.dll` 路径
- 或设置 `UNITY_MONO_BUNDLE_PATH` 指向任意包含上述标准运行库的本地 `.app` 目录。

构建命令：

```sh
local/mono-probe-venv/bin/python -c "from mono_gameplay.bridge.builder import build_all; print(build_all()['outputs']['demo']['assembly_mvid'])"
```

产物保存在 Git 忽略的 `local/bridge/build/` 下（`LabFixtures.dll`、`LabBridgeDemo.dll`、`Profile.demo.g.cs`、`v3-owned-host`）。
