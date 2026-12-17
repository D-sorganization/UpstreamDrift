"""Tie the sidecar's life to the rig's, so a GUI crash cannot orphan it (#16853).

* Windows: the sidecar joins a Job Object with ``KILL_ON_JOB_CLOSE``. The rig
  holds the only handle, so when the rig dies for any reason the OS closes
  the handle and kills the sidecar.
* POSIX: the sidecar runs under :mod:`.watchdog`, which polls its parent PID
  and stops the sidecar as soon as the rig is gone.

Unlike the launcher's optional ``win32job`` path, a guard that cannot be put in
place is an error: the caller stops the sidecar instead of running unguarded.
"""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .settings import HackmotionSettings

WATCHDOG_MODULE = "src.motion_capture.rig.hackmotion.watchdog"
REPO_ROOT = Path(__file__).resolve().parents[4]

# Win32 API constants (winnt.h); fixed by the OS ABI, not tunables.
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001


def guarded_command(
    command: Sequence[str],
    settings: HackmotionSettings,
    *,
    platform: str = os.name,
    parent_pid: int | None = None,
) -> list[str]:
    """Return the argv that runs ``command`` under the platform's guard.

    On Windows the command is unchanged (the job is attached after spawn);
    elsewhere it is wrapped in the parent-PID watchdog.
    """
    if not command:
        raise ValueError("command must not be empty")
    if platform == "nt":
        return list(command)
    return [
        sys.executable,
        "-m",
        WATCHDOG_MODULE,
        "--parent-pid",
        str(os.getpid() if parent_pid is None else parent_pid),
        "--poll-s",
        repr(settings.watchdog_poll_s),
        "--grace-s",
        repr(settings.shutdown_grace_s),
        "--child-cwd",
        os.getcwd(),
        "--",
        *command,
    ]


def guard_cwd(platform: str = os.name) -> Path | None:
    """Working directory for the guarded process (the watchdog runs from the repo)."""
    return None if platform == "nt" else REPO_ROOT


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _IoCounters(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint64)
        for name in (
            "ReadOperationCount",
            "WriteOperationCount",
            "OtherOperationCount",
            "ReadTransferCount",
            "WriteTransferCount",
            "OtherTransferCount",
        )
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _kernel32() -> Any:
    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        raise OSError("Job Objects need Windows")
    k32 = win_dll("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = ctypes.c_void_p
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    k32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    return k32


def _check(ok: object, what: str) -> None:
    if not ok:
        raise OSError(getattr(ctypes, "get_last_error", lambda: 0)(), f"{what} failed")


def assign_kill_on_close_job(pid: int) -> int:
    """Put ``pid`` in a new kill-on-close Job Object; return the job handle.

    The caller keeps the handle open for as long as the sidecar may live.

    Raises:
        OSError: The job could not be created or the process not assigned.
    """
    k32 = _kernel32()
    job = k32.CreateJobObjectW(None, None)
    _check(job, "CreateJobObjectW")
    limits = _ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    _check(
        k32.SetInformationJobObject(
            job,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
        ),
        "SetInformationJobObject",
    )
    process = k32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, 0, pid)
    _check(process, "OpenProcess")
    try:
        _check(k32.AssignProcessToJobObject(job, process), "AssignProcessToJobObject")
    finally:
        k32.CloseHandle(process)
    return int(job)


def close_job(job: int) -> None:
    """Close a job handle from :func:`assign_kill_on_close_job` (kills members)."""
    _kernel32().CloseHandle(job)
