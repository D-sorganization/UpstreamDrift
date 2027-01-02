"""A cross-process lock that serializes the SwingLab browser suites (#18529)."""

import hashlib
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_POLL_S = 0.1


def browser_lock_path() -> Path:
    """One lock per checkout, shared by every xdist worker running in it."""
    checkout = hashlib.sha256(str(Path(__file__).resolve()).encode()).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / f"swinglab-browser-{checkout}.lock"


def _try_lock(handle: int) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


@contextmanager
def exclusive_lock(path: Path, *, wait_s: float) -> Iterator[None]:
    """Hold ``path`` exclusively; the operating system releases it on exit.

    Raises ``ValueError`` for a negative wait and ``TimeoutError`` if another
    holder keeps the lock for longer than ``wait_s`` seconds.
    """
    if wait_s < 0:
        raise ValueError(f"wait_s must be non-negative, got {wait_s}")
    deadline = time.monotonic() + wait_s
    with path.open("a+b") as stream:
        while not _try_lock(stream.fileno()):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{path} stayed locked for {wait_s} s")
            time.sleep(_POLL_S)
        yield
