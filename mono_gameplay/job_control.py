"""One local scheduler at a time, with stop requests independent of the HTTP wait."""

from contextlib import contextmanager
from contextvars import ContextVar
import fcntl
import os
import re
import secrets

from . import decision_protocol_v1 as p, private_store as store

LOCAL = p.ROOT / "local/job-control"
_job = ContextVar("job_id", default=None)


def current_job_id():
    return _job.get()


def _valid(job_id):
    return type(job_id) is str and re.fullmatch(r"[0-9a-f]{32}", job_id) is not None


@contextmanager
def bind(job_id):
    p.require(job_id is None or _valid(job_id), "INVALID_REQUEST", "Invalid job identity.")
    if job_id is not None:
        _require_owner(job_id)
    token = _job.set(job_id)
    try:
        yield
    finally:
        _job.reset(token)


@contextmanager
def claim():
    root = store.private_directory(LOCAL)
    fd = os.open(root / "scheduler.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise p.DecisionError("JOB_BUSY", "Another match job already owns the scheduler.") from None
        job_id = secrets.token_hex(16)
        pointer = root / "active.json"
        tmp = root / f".active-{job_id}.json"
        store.write(tmp, {"job_id": job_id})
        os.replace(tmp, pointer)
        try:
            with bind(job_id):
                yield
        finally:
            pointer.unlink()
    finally:
        os.close(fd)


def request_stop(*, after_current: bool):
    lock = LOCAL / "scheduler.lock"
    if not lock.is_file():
        return {"status": "no_running_job"}
    fd = os.open(lock, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                active = store.read(LOCAL / "active.json")
            except FileNotFoundError:
                return {"status": "no_running_job"}
            job_id = active.get("job_id")
            p.require(_valid(job_id), "LOCAL_SAFETY_STOP", "Invalid active job identity.")
            mode = "after-current" if after_current else "now"
            try:
                store.write(LOCAL / f"{job_id}.{mode}.json", {"job_id": job_id})
            except FileExistsError:
                pass
            return {"status": "stop_requested", "mode": mode, "job_id": job_id}
        return {"status": "no_running_job"}
    finally:
        os.close(fd)


def check_stop(*, between_matches=False):
    if stop_requested(between_matches=between_matches):
        raise p.DecisionError("JOB_CANCELLED", "The user stopped this job; no further actions will be scheduled.")


def stop_requested(*, between_matches=False):
    job_id = current_job_id()
    if job_id is None:
        return False
    _require_owner(job_id)
    return ((LOCAL / f"{job_id}.now.json").is_file()
            or between_matches and (LOCAL / f"{job_id}.after-current.json").is_file())


def _require_owner(job_id):
    try:
        active = store.read(LOCAL / "active.json")
    except FileNotFoundError:
        active = {}
    p.require(active.get("job_id") == job_id, "JOB_CANCELLED", "This job no longer owns the scheduler.")
    fd = os.open(LOCAL / "scheduler.lock", os.O_RDONLY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        raise p.DecisionError("JOB_CANCELLED", "The scheduler process has exited.")
    finally:
        os.close(fd)
