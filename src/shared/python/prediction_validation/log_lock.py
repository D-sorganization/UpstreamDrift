"""One writer at a time for the logs of held-out readings (epic #17175, MPL-12).

A log entry is added by reading the log, appending to it and replacing the file. Two
scorings at once would each read the old log, and the later replacement would drop
the entry of the other. :func:`exclusive_log` lets one process do that at a time.

The lock is a file beside the log that is created only if it does not exist, which
every supported system does in one step. A lock that stays behind after a crash is
never taken over: nothing here can know whether its owner still runs, so a person
decides, and the error says how.
"""

from __future__ import annotations

import os
import socket
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from src.shared.python.prediction_validation.errors import ScoringRefusedError

__all__ = ["LOCK_SUFFIX", "LOCK_WAIT_SECONDS", "exclusive_log"]

#: Added to the name of the log.
LOCK_SUFFIX: Final = ".lock"
#: How long to wait for another writer, which needs milliseconds.
LOCK_WAIT_SECONDS: Final = 10.0
_POLL_SECONDS: Final = 0.02
_WINDOWS: Final = "nt"


@contextmanager
def exclusive_log(log: Path, wait_seconds: float = LOCK_WAIT_SECONDS) -> Iterator[None]:
    """Hold the only right to change ``log`` for the length of the block.

    Args:
        log: Log file; it need not exist yet, its directory must.
        wait_seconds: How long to wait for another holder.

    Raises:
        ScoringRefusedError: If another holder does not finish in time, or somebody
            removed the lock while it was held.
        OSError: If the lock file cannot be created.
    """
    lock = log.with_name(log.name + LOCK_SUFFIX)
    owner = _owner()
    deadline = time.monotonic() + wait_seconds
    while not _create(lock, owner):
        if time.monotonic() >= deadline:
            raise ScoringRefusedError(_held_message(lock))
        time.sleep(_POLL_SECONDS)
    try:
        yield
    finally:
        _release(lock, owner)


def _owner() -> str:
    """Return one line that names this process and is unlike any other lock."""
    now = datetime.now(UTC).isoformat(timespec="seconds")
    host = socket.gethostname()
    return f"process {os.getpid()} on {host} since {now}, lock {uuid.uuid4().hex}"


def _create(lock: Path, owner: str) -> bool:
    """Create the lock file and return whether this call did it."""
    try:
        handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    except PermissionError:
        # Windows says this for a lock that its holder is just deleting.
        if os.name == _WINDOWS:
            return False
        raise
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        stream.write(owner + "\n")
    return True


def _holder(lock: Path) -> str:
    """Return what the lock file says about its owner."""
    try:
        return lock.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _held_message(lock: Path) -> str:
    holder = _holder(lock) or "an owner that left no name"
    return (
        f"another scoring is changing the log: {lock} is held by {holder}. If no "
        "scoring of this study runs on any machine, a crash left the lock behind: "
        "delete that one file, keep the log beside it, and run the command again"
    )


def _release(lock: Path, owner: str) -> None:
    """Remove the lock, but only the one this process created."""
    if _holder(lock) != owner:
        raise ScoringRefusedError(
            f"the lock {lock} was removed or replaced while the log was changed; "
            "check that the log holds every reading before it is used"
        )
    lock.unlink()
