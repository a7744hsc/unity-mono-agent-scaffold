"""macOS local process identity reader via libproc (restricted to owned test hosts)."""

import ctypes
from dataclasses import asdict, dataclass
import errno
import os
import sys


class ProbeError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Identity:
    pid: int
    uid: int
    start_seconds: int
    start_microseconds: int
    executable: str

    def export(self) -> dict:
        return asdict(self)


class BSDInfo(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint32) for name in (
            "flags", "status", "xstatus", "pid", "ppid", "uid", "gid", "ruid",
            "rgid", "svuid", "svgid", "reserved",
        )
    ] + [
        ("comm", ctypes.c_char * 16),
        ("name", ctypes.c_char * 32),
    ] + [
        (name, ctypes.c_uint32) for name in ("nfiles", "pgid", "pjobc", "tdev", "tpgid")
    ] + [
        ("nice", ctypes.c_int32),
        ("start_seconds", ctypes.c_uint64),
        ("start_microseconds", ctypes.c_uint64),
    ]


class MacProcesses:
    def __init__(self):
        if sys.platform != "darwin":
            raise ProbeError("unsupported_platform", "macOS libproc process identity requires darwin.")
        self.uid = os.geteuid()
        self.lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        self.lib.proc_pidpath.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
        self.lib.proc_pidpath.restype = ctypes.c_int
        self.lib.proc_pidinfo.argtypes = (
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.byref(BSDInfo).__class__ if False else ctypes.c_void_p, ctypes.c_int,
        )
        self.lib.proc_pidinfo.restype = ctypes.c_int

    def _path(self, pid: int) -> str | None:
        buffer = ctypes.create_string_buffer(4096)
        if self.lib.proc_pidpath(pid, buffer, len(buffer)) <= 0:
            return None
        return os.fsdecode(buffer.value)

    def read(self, pid: int) -> Identity:
        path = self._path(pid)
        if path is None:
            raise ProbeError("target_unavailable", "The owned target process is no longer readable.")
        info = BSDInfo()
        used = self.lib.proc_pidinfo(pid, 3, 0, ctypes.byref(info), ctypes.sizeof(info))
        if used != ctypes.sizeof(info):
            code = ctypes.get_errno()
            if code == errno.ESRCH:
                raise ProbeError("target_unavailable", "The owned target process exited.")
            raise ProbeError("process_identity_failed", "Unable to read complete macOS process identity.")
        if info.pid != pid or info.start_seconds == 0 or self._path(pid) != path:
            raise ProbeError("target_changed", "Process identity changed while inspected.")
        return Identity(pid, info.uid, info.start_seconds, info.start_microseconds, path)
