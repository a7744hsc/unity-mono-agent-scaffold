"""Multi-file C# builder for synthetic LabFixtures.dll, v3-owned-host, and LabBridgeDemo.dll."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from mono_demo import tooling
from mono_probe.process import ProbeError
from offline_il import tooling as il_tools

ROOT = Path(__file__).resolve().parents[2]
BRIDGE_DIR = Path(__file__).resolve().parent
CSHARP_DIR = BRIDGE_DIR / "csharp"
NATIVE_DIR = BRIDGE_DIR / "native"
LOCAL = ROOT / "local/bridge"
BUILD_DIR = LOCAL / "build"
MANIFEST_PATH = LOCAL / "build-manifest.json"
MANIFEST_SCHEMA = "scaffold_bridge_manifest_v3"

TYPE_ROLES: dict[str, int] = {
    "UnityEngine.UnitySynchronizationContext": 1,
    "SceneMgr": 0,
    "GameState": 0,
    "DemoEntity": 0,
    "OwnedFixtureHost": 0,
}

DECLARED_FIELDS: dict[str, tuple[str, ...]] = {
    "UnityEngine.UnitySynchronizationContext": ("m_MainThreadID",),
    "SceneMgr": ("s_instance", "m_mode", "m_nextMode", "m_sceneLoaded", "m_transitioning"),
    "GameState": (
        "s_instance", "MatchUuid", "StateTag", "Turn", "ManaAvailable", "ManaMax",
        "SelfHeroHp", "OppHeroHp", "Outcome", "ThrowAfterDispatch", "PendingTicksRemaining",
        "Hand", "FriendlyBoard", "EnemyBoard",
    ),
    "DemoEntity": ("EntityId", "CardId", "Name", "Kind", "Cost", "Attack", "Health", "Exhausted"),
}

DECLARED_METHODS: dict[str, tuple[tuple[Any, ...], ...]] = {
    "UnityEngine.UnitySynchronizationContext": (("ExecuteTasks", "ExecuteTasks", 0),),
    "SceneMgr": (("GetMode", "GetMode", 0),),
    "GameState": (
        ("CreateDefaultMatch", "CreateDefaultMatch", 1),
        ("GetTurn", "GetTurn", 0),
        ("IsRunning", "IsRunning", 0),
    ),
    "OwnedFixtureHost": (("ResetIdleMenu", "ResetIdleMenu", 0),),
}

DECLARED_ENUM_CONSTANTS: tuple[tuple[str, str, str], ...] = (
    ("Scene.INVALID", "DemoSceneMode", "INVALID"),
    ("Scene.HUB", "DemoSceneMode", "HUB"),
    ("Scene.GAMEPLAY", "DemoSceneMode", "GAMEPLAY"),
    ("Match.RUNNING", "DemoMatchState", "RUNNING"),
    ("Match.COMPLETE", "DemoMatchState", "COMPLETE"),
)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_private_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(path.name + ".tmp")
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _index_assembly(dll_path: Path) -> list[dict[str, Any]]:
    res = tooling.run([il_tools.dotnet_path(), il_tools.metadata_index_dll(), "index", dll_path])
    return [json.loads(line) for line in res.stdout.splitlines() if line.strip()]


def _select_token(
    rows: list[dict[str, Any]],
    kind: str,
    owner: str | None,
    name: str,
    argc: int | None = None,
) -> int:
    candidates = [
        r for r in rows
        if r["kind"] == kind and r["name"] == name and (kind == "type" or r.get("owner") == owner)
    ]
    if argc is not None:
        filtered = []
        for r in candidates:
            sig = r.get("signature") or ""
            if "(" not in sig or not sig.endswith(")"):
                continue
            params_part = sig.split("(", 1)[1][:-1].strip()
            count = 0 if not params_part else len(params_part.split(", "))
            if count == argc:
                filtered.append(r)
        candidates = filtered
    if len(candidates) != 1:
        raise ProbeError("bridge_member_ambiguous_or_missing", f"Expected unique {kind} {owner}.{name} (argc={argc}), got {len(candidates)}")
    return int(candidates[0]["token"], 16)


def extract_enum_constants(dll_path: Path) -> dict[tuple[str, str], int]:
    targets = sorted({owner for _, owner, _ in DECLARED_ENUM_CONSTANTS})
    res = tooling.run([il_tools.dotnet_path(), il_tools.metadata_index_dll(), "constants", dll_path, *targets])
    values: dict[tuple[str, str], int] = {}
    for line in res.stdout.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") == "enum_constant":
            values[(row["owner"], row["name"])] = int(row["value"])
    return values


def _collect_demo_profile(fixture_rows: list[dict[str, Any]], enum_values: dict[tuple[str, str], int]) -> dict[str, Any]:
    tokens: dict[str, int] = {}
    for type_name in sorted(TYPE_ROLES):
        tokens[type_name] = _select_token(fixture_rows, "type", None, type_name)
    for owner, fields in sorted(DECLARED_FIELDS.items()):
        for fname in fields:
            tokens[f"{owner}.{fname}"] = _select_token(fixture_rows, "field", owner, fname)
    for owner, methods in sorted(DECLARED_METHODS.items()):
        for key_suffix, actual_name, argc in methods:
            tokens[f"{owner}.{key_suffix}"] = _select_token(fixture_rows, "method", owner, actual_name, argc)
    for profile_key, enum_owner, const_name in DECLARED_ENUM_CONSTANTS:
        if (enum_owner, const_name) not in enum_values:
            raise ProbeError("bridge_enum_constant_missing", f"Missing enum constant {enum_owner}::{const_name}")
        tokens[profile_key] = enum_values[(enum_owner, const_name)]
    asm_meta = {"name": fixture_rows[0]["name"], "mvid": fixture_rows[0]["mvid"], "sha256": fixture_rows[0]["sha256"]}
    return {
        "is_owned_demo": True,
        "game": asm_meta,
        "core": asm_meta,
        "seam": {
            "assembly": asm_meta["name"],
            "mvid": asm_meta["mvid"],
            "type_token": tokens["UnityEngine.UnitySynchronizationContext"],
            "method_token": tokens["UnityEngine.UnitySynchronizationContext.ExecuteTasks"],
        },
        "tokens": tokens,
    }


def render_profile_cs(profile: dict[str, Any]) -> str:
    lines = [
        "// Auto-generated metadata token table. Do not edit manually.",
        "using LabBridge.Core;",
        "",
        "namespace LabBridge.Core",
        "{",
        "    internal static class Profile",
        "    {",
        "        internal const bool IsOwnedDemo = true;",
        f"        internal const string GameAssembly = {json.dumps(profile['game']['name'])};",
        f"        internal const string GameMvid = {json.dumps(profile['game']['mvid'])};",
        f"        internal const string CoreAssembly = {json.dumps(profile['core']['name'])};",
        f"        internal const string CoreMvid = {json.dumps(profile['core']['mvid'])};",
        "",
        "        internal static int AssemblyRole(string typeKey)",
        "        {",
        "            switch (typeKey)",
        "            {",
    ]
    for type_name, role in sorted(TYPE_ROLES.items()):
        if role != 0:
            lines.append(f"                case {json.dumps(type_name)}: return {role};")
    lines.extend([
        "                default: return 0;",
        "            }",
        "        }",
        "",
        "        internal static int Token(string key)",
        "        {",
        "            switch (key)",
        "            {",
    ])
    for key, tok in sorted(profile["tokens"].items()):
        lit = str(tok) if tok < 0 else f"0x{tok:08X}"
        lines.append(f"                case {json.dumps(key)}: return {lit};")
    lines.extend([
        '                default: throw new GateFailure("unapproved_metadata_key");',
        "            }",
        "        }",
        "    }",
        "}",
        "",
    ])
    return "\n".join(lines)


def bridge_csharp_sources() -> list[Path]:
    sources: list[Path] = []
    for sub in ("Core", "Readers", "Handlers"):
        folder = CSHARP_DIR / sub
        if folder.is_dir():
            sources.extend(sorted(folder.glob("*.cs")))
    return sources


def fixture_csharp_sources() -> list[Path]:
    return sorted((CSHARP_DIR / "Fixtures").glob("*.cs"))


def current_sources_digest() -> dict[str, str]:
    tracked = [*bridge_csharp_sources(), *fixture_csharp_sources(), NATIVE_DIR / "owned_host.c", NATIVE_DIR / "resident_engine.c", NATIVE_DIR / "resident_agent.js"]
    return {str(p.relative_to(ROOT)): _digest(p) for p in tracked}


def _bridge_output(out_dll: Path, profile: dict[str, Any]) -> dict[str, Any]:
    idx = _index_assembly(out_dll)
    return {
        "assembly_name": idx[0]["name"],
        "assembly_mvid": idx[0]["mvid"],
        "bridge_relpath": str(out_dll.relative_to(ROOT)),
        "bridge_sha256": _digest(out_dll),
        "bridge_type_token": _select_token(idx, "type", None, "LabBridge.Bridge"),
        "dispatch_method_token": _select_token(idx, "method", "LabBridge.Bridge", "Dispatch", 8),
        "profile": profile,
    }


def build_all(*, force: bool = False) -> dict[str, Any]:
    if not force and MANIFEST_PATH.is_file():
        try:
            return verify_manifest()
        except ProbeError:
            pass

    rt_cfg = tooling.prepare_mono_dirs()
    BUILD_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)

    fixtures_dll = BUILD_DIR / "LabFixtures.dll"
    tooling.compile_cs(fixture_csharp_sources(), fixtures_dll)
    fixture_rows = _index_assembly(fixtures_dll)

    owned_host_bin = BUILD_DIR / "v3-owned-host"
    tooling.compile_c(NATIVE_DIR / "owned_host.c", owned_host_bin)

    demo_enums = extract_enum_constants(fixtures_dll)
    demo_profile = _collect_demo_profile(fixture_rows, demo_enums)

    prof_cs = BUILD_DIR / "Profile.demo.g.cs"
    prof_cs.write_text(render_profile_cs(demo_profile), encoding="utf-8")
    demo_dll = BUILD_DIR / "LabBridgeDemo.dll"
    tooling.compile_cs([*bridge_csharp_sources(), prof_cs], demo_dll)

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "runtime": rt_cfg["runtime"],
        "corlib": rt_cfg["corlib"],
        "sources_sha256": current_sources_digest(),
        "fixtures": {
            "assembly_name": fixture_rows[0]["name"],
            "assembly_mvid": fixture_rows[0]["mvid"],
            "relpath": str(fixtures_dll.relative_to(ROOT)),
            "sha256": _digest(fixtures_dll),
        },
        "owned_host": {
            "relpath": str(owned_host_bin.relative_to(ROOT)),
            "sha256": _digest(owned_host_bin),
        },
        "outputs": {
            "demo": _bridge_output(demo_dll, demo_profile),
        },
    }
    _write_private_json(MANIFEST_PATH, manifest)
    return manifest


def build_development_bridge() -> dict[str, Any]:
    """Compile a fingerprinted assembly name (LabBridgeDemoDev_<hash>) for sequential re-attach testing."""
    manifest = build_all()
    base = manifest["outputs"]["demo"]
    name = f"LabBridgeDemoDev_{base['bridge_sha256'][:24]}"
    profile = base["profile"]
    root = LOCAL / "development"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)

    with TemporaryDirectory(dir=root) as temp:
        work = Path(temp)
        prof_cs = work / "Profile.g.cs"
        prof_cs.write_text(render_profile_cs(profile), encoding="utf-8")
        dll = work / f"{name}.dll"
        tooling.compile_cs([*bridge_csharp_sources(), prof_cs], dll, extra_args=(f"-pathmap:{work}=/_/bridge-development",))
        output = _bridge_output(dll, profile)
        published = root / output["bridge_sha256"] / dll.name
        published.parent.mkdir(exist_ok=True, mode=0o700)
        os.replace(dll, published)
        output["bridge_relpath"] = str(published.relative_to(ROOT))

    return {**manifest, "outputs": {**manifest["outputs"], "demo": output}}


def resolve_manifest_artifact(relpath: str, expected_sha256: str) -> Path:
    candidate = ROOT / relpath
    if candidate.is_symlink():
        raise ProbeError("bridge_artifact_symlink", f"Refusing symlinked bridge artifact: {relpath}")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(ROOT.resolve()) or not resolved.is_file():
        raise ProbeError("bridge_artifact_missing", f"Bridge artifact missing or outside root: {relpath}")
    if _digest(resolved) != expected_sha256:
        raise ProbeError("bridge_artifact_tampered", f"Bridge artifact SHA-256 mismatch: {relpath}")
    return resolved


def verify_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.is_file() or MANIFEST_PATH.is_symlink():
        raise ProbeError("bridge_manifest_missing", "Build manifest is missing; run builder.build_all().")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ProbeError("bridge_manifest_schema", "Unsupported manifest schema.")
    if manifest.get("sources_sha256") != current_sources_digest():
        raise ProbeError("bridge_sources_changed", "Bridge sources changed since last build.")
    resolve_manifest_artifact(manifest["fixtures"]["relpath"], manifest["fixtures"]["sha256"])
    resolve_manifest_artifact(manifest["owned_host"]["relpath"], manifest["owned_host"]["sha256"])
    demo = (manifest.get("outputs") or {}).get("demo")
    if not isinstance(demo, dict):
        raise ProbeError("bridge_manifest_missing_demo", "Manifest missing demo output.")
    resolve_manifest_artifact(demo["bridge_relpath"], demo["bridge_sha256"])
    return manifest
