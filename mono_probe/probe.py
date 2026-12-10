"""Bounded Frida cancellation window, error sanitizer, and owned-process liveness check."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import threading

from .process import Identity, MacProcesses, ProbeError


def describe_error(error: Exception, stage: str) -> dict:
    if isinstance(error, ProbeError):
        code = error.code
    else:
        code = {
            "PermissionDeniedError": "attach_denied",
            "ProcessNotFoundError": "target_unavailable",
            "ProcessNotRespondingError": "target_not_responding",
            "TimedOutError": "timeout",
            "OperationCancelledError": "timeout_or_cancelled",
            "TransportError": "transport_error",
            "ServerNotRunningError": "local_transport_unavailable",
            "NotSupportedError": "not_supported",
            "ExecutableNotSupportedError": "executable_not_supported",
            "InvalidOperationError": "invalid_operation",
            "InvalidArgumentError": "invalid_argument",
            "ProtocolError": "frida_protocol_error",
            "ModuleNotFoundError": "dependency_missing",
        }.get(type(error).__name__, "diagnostic_error")
    message = str(error).replace(str(Path.home()), "~")[:1200]
    description = {"code": code, "type": type(error).__name__, "stage": stage, "message": message}
    from .error_log import record_exception
    failure = record_exception(error, description)
    if failure is not None:
        description["error_log_failure"] = failure
    return description


@contextmanager
def cancellation_window(backend, seconds: float):
    if seconds <= 0:
        raise ProbeError("timeout", "The diagnostic deadline expired.")
    cancellable = backend.Cancellable()
    timer = threading.Timer(seconds, cancellable.cancel)
    timer.daemon = True
    timer.start()
    try:
        with cancellable:
            yield
    finally:
        timer.cancel()
        timer.join(timeout=0.1)


def process_alive(processes: MacProcesses, expected: Identity) -> tuple[bool | None, dict | None]:
    try:
        return processes.read(expected.pid) == expected, None
    except ProbeError as err:
        if err.code == "target_unavailable":
            return False, None
        return None, describe_error(err, "process_liveness")
