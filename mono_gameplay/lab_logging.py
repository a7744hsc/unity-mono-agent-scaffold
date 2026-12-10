"""Three-level runtime logging (debug / info / warning), runtime JSON-Schema bypass, and error JSON dumper.

Normal runs default to `level="info"` and `skip_jsonschema=True`:
- `debug` logs and `decision_debug.Trace` disk dumps are completely suppressed unless `--log-level debug`
  (or `HS_LAB_LOG_LEVEL=debug`) is explicitly requested.
- Runtime JSON-Schema validation (`jsonschema`) is bypassed in favor of `try ... except` boundaries that
  dump any offending JSON payload + traceback to `local/schema-error-dumps/` at `WARNING` level for offline
  analysis (`python3 -m mono_gameplay.lab_logging analyze <dump.json>`).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sys
import time
import traceback
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
DUMP_DIR = ROOT / "local/schema-error-dumps"

LEVELS: dict[str, int] = {
    "debug": 10,
    "info": 20,
    "warning": 30,
}
VALID_LEVELS = ("debug", "info", "warning")
DEFAULT_LEVEL = "info"

_PROCESS_LEVEL: str = (
    os.environ.get("HS_LAB_LOG_LEVEL", DEFAULT_LEVEL).strip().lower()
    if os.environ.get("HS_LAB_LOG_LEVEL", DEFAULT_LEVEL).strip().lower() in LEVELS
    else DEFAULT_LEVEL
)
_CTX_LEVEL: ContextVar[str | None] = ContextVar("hs_lab_log_level", default=None)

_ENV_VALIDATE = os.environ.get("HS_LAB_VALIDATE_SCHEMA", "").strip().lower()
_PROCESS_SKIP_JSONSCHEMA: bool = False if _ENV_VALIDATE in ("1", "true", "yes") else False
_CTX_SKIP_JSONSCHEMA: ContextVar[bool | None] = ContextVar("hs_lab_skip_jsonschema", default=None)
_PROCESS_SKIP_LOOSE_WIRE_FILES: bool = False

_SAFE_STAGE_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def normalize_level(level: str | None) -> str:
    if level is None:
        return current_level()
    cleaned = str(level).strip().lower()
    if cleaned not in LEVELS:
        raise ValueError(f"Log level must be one of {VALID_LEVELS}, got {level!r}.")
    return cleaned


def current_level() -> str:
    ctx = _CTX_LEVEL.get()
    return ctx if ctx is not None else _PROCESS_LEVEL


def _sync_legacy_progress_default(norm: str) -> None:
    try:
        from . import job_progress
        job_progress.DEFAULT_LEVEL = "debug" if norm == "debug" else "info"
    except Exception:
        pass


def set_level(level: str) -> str:
    global _PROCESS_LEVEL
    _PROCESS_LEVEL = normalize_level(level)
    _sync_legacy_progress_default(_PROCESS_LEVEL)
    return _PROCESS_LEVEL


@contextmanager
def level_scope(level: str) -> Iterator[str]:
    norm = normalize_level(level)
    tok = _CTX_LEVEL.set(norm)
    _sync_legacy_progress_default(norm)
    try:
        yield norm
    finally:
        _CTX_LEVEL.reset(tok)
        _sync_legacy_progress_default(current_level())


def is_debug_enabled() -> bool:
    return LEVELS[current_level()] <= LEVELS["debug"]


def is_enabled_for(level: str) -> bool:
    return LEVELS[normalize_level(level)] >= LEVELS[current_level()]


def should_skip_jsonschema() -> bool:
    if _ENV_VALIDATE in ("1", "true", "yes"):
        return False
    if _ENV_VALIDATE in ("0", "false", "no"):
        return True
    ctx = _CTX_SKIP_JSONSCHEMA.get()
    return ctx if ctx is not None else _PROCESS_SKIP_JSONSCHEMA


def set_skip_jsonschema(skip: bool = True) -> None:
    global _PROCESS_SKIP_JSONSCHEMA
    _PROCESS_SKIP_JSONSCHEMA = bool(skip)


@contextmanager
def runtime_mode(*, level: str | None = None, skip_jsonschema: bool = True) -> Iterator[None]:
    lvl_tok = _CTX_LEVEL.set(normalize_level(level)) if level is not None else None
    sch_tok = _CTX_SKIP_JSONSCHEMA.set(bool(skip_jsonschema))
    try:
        yield
    finally:
        _CTX_SKIP_JSONSCHEMA.reset(sch_tok)
        if lvl_tok is not None:
            _CTX_LEVEL.reset(lvl_tok)


def should_write_loose_wire_files() -> bool:
    if is_debug_enabled():
        return True
    return not _PROCESS_SKIP_LOOSE_WIRE_FILES


def configure_runtime(*, level: str | None = None, skip_jsonschema: bool = True, skip_loose_wire_files: bool = True) -> str:
    """Configure process-wide logging level and disable runtime jsonschema checks for live services/CLI."""
    global _PROCESS_SKIP_LOOSE_WIRE_FILES
    effective = set_level(level) if level is not None else set_level(current_level())
    set_skip_jsonschema(skip_jsonschema)
    _PROCESS_SKIP_LOOSE_WIRE_FILES = bool(skip_loose_wire_files)
    return effective


VOLATILE_OBSERVATION_KEYS = ("snapshot_id", "observation_id", "observed_at_ms", "state_hash", "remaining_time_ms")
VOLATILE_COUNTER_KEYS = ("rope_remaining_ms", "rope_active")


def strip_volatile_observation_fields(observation: dict[str, Any]) -> dict[str, Any]:
    projection = {key: value for key, value in observation.items() if key not in VOLATILE_OBSERVATION_KEYS}
    for side in ("self", "opponent"):
        player = projection.get(side)
        if isinstance(player, dict) and isinstance(player.get("counters"), dict):
            counters = player["counters"]
            if any(k in counters for k in VOLATILE_COUNTER_KEYS):
                player_copy = dict(player)
                player_copy["counters"] = {k: v for k, v in counters.items() if k not in VOLATILE_COUNTER_KEYS}
                projection[side] = player_copy
    return projection


def v2_state_hash(observation: dict[str, Any]) -> str:
    from . import decision_protocol_v1 as p
    projection = strip_volatile_observation_fields(observation)
    return hashlib.sha256(p.canonical(projection)).hexdigest()


def _sanitize_inline(val: Any) -> str:
    try:
        text = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, separators=(",", ":"), default=repr)
    except Exception:
        text = repr(val)
    text = text.replace("\r", "\\r").replace("\n", "\\n")
    if len(text) > 240:
        text = text[:237] + "..."
    return text


def emit_log(level: str, scope: str, msg: str, /, *, stream: Any = None, **fields: Any) -> None:
    norm = normalize_level(level)
    if not is_enabled_for(norm):
        return
    out = sys.stderr if stream is None else stream
    ts = datetime.now().astimezone().strftime("%H:%M:%S")
    parts = [f"[{ts}] {norm.upper():7s} {scope} | {msg}"]
    for k, v in fields.items():
        if v is not None:
            parts.append(f"{k}={_sanitize_inline(v)}")
    try:
        print(" | ".join(parts), file=out, flush=True)
    except OSError:
        pass


def debug(scope: str, msg: str, /, **fields: Any) -> None:
    emit_log("debug", scope, msg, **fields)


def info(scope: str, msg: str, /, **fields: Any) -> None:
    emit_log("info", scope, msg, **fields)


def warning(scope: str, msg: str, /, **fields: Any) -> None:
    emit_log("warning", scope, msg, **fields)


def _private_write_json(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    encoded = (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, default=repr) + "\n").encode("utf-8")
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(encoded)
    return path


def dump_error_json(
    stage: str,
    payload: Any,
    error: BaseException,
    *,
    schema_kind: str | None = None,
    dump_dir: Path | None = None,
    **context: Any,
) -> Path:
    """Persist an offending JSON payload + exception details for offline analysis and emit a WARNING log."""
    existing = getattr(error, "_hs_lab_dumped_path", None) or getattr(getattr(error, "__cause__", None), "_hs_lab_dumped_path", None)
    if existing is not None:
        try:
            setattr(error, "_hs_lab_dumped_path", existing)
        except Exception:
            pass
        return existing
    safe_stage = _SAFE_STAGE_RE.sub("_", stage).strip("_")[:48] or "unknown_stage"
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    target_dir = DUMP_DIR if dump_dir is None else Path(dump_dir)
    out_path = target_dir / f"{stamp}-{safe_stage}-{secrets.token_hex(4)}.json"
    tb_lines = traceback.format_exception(type(error), error, error.__traceback__)
    doc = {
        "schema": "hs_lab_error_dump_v1",
        "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "epoch_ms": time.time_ns() // 1_000_000,
        "stage": stage,
        "schema_kind": schema_kind,
        "error": {
            "type": type(error).__name__,
            "code": getattr(error, "code", None),
            "message": str(error),
            "traceback": "".join(tb_lines[-12:]),
        },
        "context": context,
        "payload": payload,
    }
    written = _private_write_json(out_path, doc)
    try:
        setattr(error, "_hs_lab_dumped_path", written)
    except Exception:
        pass
    try:
        rel = str(written.relative_to(ROOT))
    except ValueError:
        rel = str(written)
    warning(
        "json_fallback",
        f"{stage} failed ({type(error).__name__}: {error}); raw JSON saved for offline analysis",
        dumped_json=rel,
        schema_kind=schema_kind,
        code=getattr(error, "code", None),
    )
    return written


def add_log_level_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--log-level",
        choices=VALID_LEVELS,
        default=None,
        help="Log verbosity: debug (includes native/wire debug traces), info (default), or warning.",
    )


def analyze_dump(dump_path: Path) -> dict[str, Any]:
    """Offline analyzer: run strict v2/contract jsonschema validation on a dumped error JSON file."""
    from . import decision_contract_v2 as contract, decision_protocol_v2 as wire

    doc = json.loads(Path(dump_path).read_text(encoding="utf-8"))
    payload = doc.get("payload")
    kind = doc.get("schema_kind")
    findings: list[dict[str, Any]] = []
    with runtime_mode(skip_jsonschema=False):
        if kind and kind in wire.schema()["$defs"]:
            for err in wire._kind_validator(kind).iter_errors(payload):
                findings.append({
                    "validator": "decision_protocol_v2",
                    "kind": kind,
                    "path": "/" + "/".join(str(p) for p in err.absolute_path),
                    "message": err.message,
                })
        elif kind and kind in contract.validator().schema["$defs"]:
            for err in contract._kind_validator(kind).iter_errors(payload):
                findings.append({
                    "validator": "decision_contract_v2",
                    "kind": kind,
                    "path": "/" + "/".join(str(p) for p in err.absolute_path),
                    "message": err.message,
                })
    return {
        "dump_file": str(dump_path),
        "stage": doc.get("stage"),
        "schema_kind": kind,
        "recorded_error": doc.get("error"),
        "schema_findings": findings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_an = sub.add_parser("analyze", help="Offline jsonschema analysis of a dumped JSON error file")
    p_an.add_argument("dump_file", type=Path)
    args = parser.parse_args(argv)
    if args.command == "analyze":
        res = analyze_dump(args.dump_file)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
