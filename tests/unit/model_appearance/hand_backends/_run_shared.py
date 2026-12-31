"""What one test process has solved, for the others of the same test run.

Each pytest-xdist worker has its own module caches, so a pair of hands that
several tests judge would be solved again in every worker, and a test that
needs two pairs could have to solve both within the per-test timeout.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.hand_backends.joint_angles import (
    HandJointAngles,
)
from src.shared.python.model_appearance.hand_backends.skinning import SkinnedHandAsset
from src.shared.python.model_appearance.hand_backends.tapered_grip import (
    TaperedGripProfile,
)
from src.shared.python.model_appearance.hand_backends.types import HandVisualResult

T = TypeVar("T")

#: The only classes that are written and read back.
_CLASSES = {
    cls.__name__: cls
    for cls in (
        HandVisualResult,
        Mesh,
        HandJointAngles,
        SkinnedHandAsset,
        TaperedGripProfile,
    )
}

#: The run's own directory, set by this folder's ``conftest.py``.
_DIRECTORY: list[Path] = []


def share_in(directory: Path) -> None:
    """Keep what is solved from now on in ``directory``, new for each run."""
    directory.mkdir(parents=True, exist_ok=True)
    _DIRECTORY[:] = [directory]


def _plain(value: Any, arrays: dict[str, np.ndarray]) -> Any:
    """``value`` as JSON, its arrays put in ``arrays`` and named there."""
    if isinstance(value, np.ndarray):
        name = f"a{len(arrays)}"
        arrays[name] = value
        return {"array": name}
    if isinstance(value, dict):
        return {"dict": {key: _plain(part, arrays) for key, part in value.items()}}
    if isinstance(value, tuple):
        return {"tuple": [_plain(part, arrays) for part in value]}
    if type(value).__name__ in _CLASSES:
        parts = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
        return {"class": type(value).__name__, "parts": _plain(parts, arrays)}
    if value is None or isinstance(value, (str, int, float)):
        return value
    raise TypeError(f"cannot share a {type(value).__name__}")


def _read(plain: Any, arrays: Any) -> Any:
    """What :func:`_plain` was given."""
    if not isinstance(plain, dict):
        return plain
    if "array" in plain:
        return arrays[plain["array"]]
    if "dict" in plain:
        return {key: _read(part, arrays) for key, part in plain["dict"].items()}
    if "tuple" in plain:
        return tuple(_read(part, arrays) for part in plain["tuple"])
    return _CLASSES[plain["class"]](**_read(plain["parts"], arrays))


def run_shared(name: str, solve: Callable[[], T]) -> T:
    """``solve()``, or what another process of this run got from it.

    ``name`` must stand for exactly one ``solve``. Nobody waits for anybody:
    two processes that need it at the same moment both solve it, so a worker
    that dies cannot hold up the others.
    """
    if not _DIRECTORY:
        return solve()
    path = _DIRECTORY[0] / f"{name}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as kept:
            return _read(json.loads(str(kept["plain"])), kept)
    solved = solve()
    part = path.with_suffix(f".{os.getpid()}")
    arrays: dict[str, np.ndarray] = {}
    text = json.dumps(_plain(solved, arrays))
    with part.open("wb") as file:
        np.savez(file, plain=np.array(text), **arrays)
    part.replace(path)  # whole or not there, for whoever looks
    return solved
