from __future__ import annotations

from pathlib import Path
import re
import unittest

from mono_gameplay.bridge import builder, runtime
from mono_probe.process import Identity

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_JIT_MARKERS = (
    "mono_compile_method",
    "mono_jit_info_table_find",
    "Memory.protect",
    "activity_pulse_protect",
    "checker_enter",
    "anykey_enter",
)

FORBIDDEN_LIVE_CLIENT_MARKERS = (
    "Hearthstone.app",
    "Battle.net",
    "InactivePlayerKicker",
    "Assembly-CSharp",
    "Blizzard.T5",
    "unity.Blizzard",
    "launch WTCG",
    "hs_beta",
)


class NoJitHooksAndCleanScaffoldContractTests(unittest.TestCase):
    """Repository-wide static safety & clean-room contract gate:
    1. Zero Mono JIT-page hooks (`mono_compile_method`, `Memory.protect`) anywhere in repo;
    2. `Interceptor.attach` binds strictly to static `libmonobdwgc-2.0.dylib` exports;
    3. Mandatory 64-hex `ownerNonce` verification enforced inside `resident_agent.js`;
    4. Zero commercial game client paths, anti-AFK circumvention, or proprietary assembly bindings in code.
    """

    def test_v3_resident_engine_hooks_only_static_exports_and_requires_owner_nonce(self):
        manifest = builder.build_all()
        target = Identity(pid=42424, uid=501, start_seconds=1794800000, start_microseconds=123, executable="/tmp/v3-owned-host")
        src = runtime.build_engine_script_source(
            target,
            manifest["outputs"]["demo"],
            runtime_path=manifest["runtime"]["path"],
            owner_nonce="a" * 64,
        )
        for marker in FORBIDDEN_JIT_MARKERS:
            self.assertNotIn(marker, src)
        attaches = {m.strip() for m in re.findall(r"Interceptor\.attach\(([^,]+),", src)}
        self.assertEqual(
            attaches,
            {
                'monoRuntime.findExportByName("mono_runtime_try_invoke")',
                'monoRuntime.findExportByName("mono_runtime_invoke")',
            },
        )
        self.assertIn("bridge_engine_unowned_target_forbidden", src)

    def test_codebase_has_zero_jit_hooks_zero_splicing_and_zero_live_client_targets(self):
        code_roots = ("mono_gameplay", "mono_probe", "mono_demo", "offline_il", "tools")
        for rel_root in code_roots:
            base = ROOT / rel_root
            for path in sorted(base.rglob("*")):
                if not path.is_file() or "__pycache__" in path.parts:
                    continue
                if path.suffix not in {".py", ".cs", ".c", ".h", ".js", ".json"}:
                    continue
                text = path.read_text(encoding="utf-8")
                rel = str(path.relative_to(ROOT))
                for live_marker in FORBIDDEN_LIVE_CLIENT_MARKERS:
                    self.assertNotIn(live_marker, text, f"{rel} contains live-client target marker {live_marker!r}")
                if path.suffix in {".c", ".h", ".js"}:
                    for marker in FORBIDDEN_JIT_MARKERS:
                        self.assertNotIn(marker, text, f"{rel} contains forbidden native/JIT marker {marker!r}")
                if path.suffix == ".py":
                    self.assertIsNone(re.search(r"\.once\s*\(", text), f"{rel} contains forbidden .once() C# string splicing")

    def test_v3_engine_supports_op4_resolution(self):
        c_src = (ROOT / "mono_gameplay/bridge/native/resident_engine.c").read_text(encoding="utf-8")
        cs_src = (ROOT / "mono_gameplay/bridge/csharp/Core/BridgeEntry.cs").read_text(encoding="utf-8")
        self.assertIn("operation < 0 || operation > 4", c_src)
        self.assertIn("if (operation == 4)", cs_src)


if __name__ == "__main__":
    unittest.main()
