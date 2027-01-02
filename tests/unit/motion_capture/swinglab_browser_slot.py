"""Cross-process turn-taking for the SwingLab Chromium suites (#18530)."""

import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO


def _try_lock(handle: IO[str]) -> bool:
    """Take an exclusive lock on *handle* without blocking; report success."""
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


@contextmanager
def browser_slot(path: Path, wait_s: float = 900.0) -> Iterator[None]:
    """Hold the single browser slot named by *path* for the ``with`` body.

    Preconditions: ``wait_s > 0`` and the parent of *path* exists.
    Postcondition: the slot is free again once the body exits.

    Raises:
        ValueError: if *wait_s* is not positive.
        TimeoutError: if the slot stays held for *wait_s* seconds.
    """
    if wait_s <= 0:
        raise ValueError(f"wait_s must be positive, got {wait_s}")
    deadline = time.monotonic() + wait_s
    # Closing the handle releases the lock on every platform.
    with path.open("a+", encoding="utf-8") as handle:
        while not _try_lock(handle):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"browser slot {path} still held after {wait_s}s")
            time.sleep(0.1)
        yield
