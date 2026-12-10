"""Cross-worktree process-identity lock and mandatory owned-host nonce gate."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import threading
import time
from typing import Any, Iterator

from .process import Identity, ProbeError

DEFAULT_LOCK_DIR = Path(os.path.expanduser("~")) / ".mono-scaffold" / "target-locks"
_INPROC_GUARD = threading.RLock()
_HELD_LOCKS: dict[tuple[str, str], "_HeldTargetLock"] = {}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class _HeldTargetLock:
    fd: int
    path: Path
    refcount: int
    owner_thread: int


def _ensure_private_dir(path: Path) -> Path:
    if path.is_symlink():
        raise ProbeError("target_lock_privacy", f"Target lock directory cannot be a symlink: {path}")
    if not path.exists():
        parent = path.parent
        if parent != path and not parent.exists():
            _ensure_private_dir(parent)
        path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
        raise ProbeError("target_lock_privacy", f"Target lock directory must be owned by current user: {path}")
    if info.st_mode & 0o077:
        os.chmod(path, 0o700)
    return path


def target_key(target: Identity | dict[str, Any]) -> str:
    payload = target.export() if isinstance(target, Identity) else dict(target)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def resolve_lock_dir(lock_dir: Path | None = None) -> Path:
    if lock_dir is not None:
        return _ensure_private_dir(lock_dir)
    override = os.environ.get("MONO_SCAFFOLD_LOCK_DIR", "").strip()
    return _ensure_private_dir(Path(override).expanduser() if override else DEFAULT_LOCK_DIR)


def assert_owned_host_nonce(owner_nonce: str | None) -> str:
    """Enforce that BridgeRuntime attaches ONLY to an owned synthetic host carrying a 64-hex nonce."""
    if not isinstance(owner_nonce, str) or _HEX64.fullmatch(owner_nonce) is None:
        raise ProbeError(
            "unowned_target_forbidden",
            "Scaffold BridgeRuntime only attaches to a self-spawned OwnedHostProcess with a verified 64-hex owner_nonce.",
        )
    return owner_nonce


class TargetProcessLease:
    """Explicitly held cross-worktree lock for one exact owned target Identity."""

    def __init__(self, target: Identity, *, worktree: Path | None = None, lock_dir: Path | None = None) -> None:
        self.target = target
        self.key = target_key(target)
        self.directory = resolve_lock_dir(lock_dir)
        self.path = self.directory / f"{self.key}.lock"
        self.worktree = str((worktree or Path(__file__).resolve().parents[1]).resolve())
        self._closed = False
        self._acquire()

    def _acquire(self) -> None:
        map_key = (str(self.directory), self.key)
        with _INPROC_GUARD:
            existing = _HELD_LOCKS.get(map_key)
            if existing is not None:
                existing.refcount += 1
                return
            fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or (info.st_mode & 0o077):
                    raise ProbeError("target_lock_privacy", "Target lock must be an owned 0600 regular file.")
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise ProbeError(
                        "target_process_busy",
                        f"Target PID {self.target.pid} is already locked by another controller.",
                    ) from error
                metadata = {
                    "target": self.target.export(),
                    "target_key": self.key,
                    "holder_pid": os.getpid(),
                    "worktree": self.worktree,
                    "acquired_at_ms": time.time_ns() // 1_000_000,
                }
                encoded = (json.dumps(metadata, sort_keys=True) + "\n").encode("utf-8")
                os.lseek(fd, 0, os.SEEK_SET)
                os.ftruncate(fd, 0)
                os.write(fd, encoded)
                os.fsync(fd)
                _HELD_LOCKS[map_key] = _HeldTargetLock(
                    fd=fd,
                    path=self.path,
                    refcount=1,
                    owner_thread=threading.get_ident(),
                )
            except BaseException:
                os.close(fd)
                raise

    def release(self) -> None:
        if self._closed:
            return
        self._closed = True
        map_key = (str(self.directory), self.key)
        with _INPROC_GUARD:
            held = _HELD_LOCKS.get(map_key)
            if held is None:
                return
            held.refcount -= 1
            if held.refcount <= 0:
                _HELD_LOCKS.pop(map_key, None)
                try:
                    fcntl.flock(held.fd, fcntl.LOCK_UN)
                finally:
                    os.close(held.fd)


@contextmanager
def hold_target_lock(
    target: Identity,
    *,
    worktree: Path | None = None,
    lock_dir: Path | None = None,
) -> Iterator[TargetProcessLease]:
    lease = TargetProcessLease(target, worktree=worktree, lock_dir=lock_dir)
    try:
        yield lease
    finally:
        lease.release()
