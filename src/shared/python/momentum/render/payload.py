"""Load a ``MomentumVisuals`` v1 payload written with ``dataclasses.asdict``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..core import Angular, Frame, Group, Interface, MomentumVisuals


def _group(data: dict[str, Any]) -> Group:
    angular = {mode: Angular(**value) for mode, value in data["angular"].items()}
    return Group(**{**data, "angular": angular})


def _frame(data: dict[str, Any]) -> Frame:
    return Frame(
        **{
            **data,
            "groups": {k: _group(v) for k, v in data["groups"].items()},
            "whole": _group(data["whole"]),
            "interfaces": {k: Interface(**v) for k, v in data["interfaces"].items()},
        }
    )


def load_payload(path: Path) -> MomentumVisuals:
    """Read ``path``; raises ``ValueError`` for any version other than 1."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != 1:
        raise ValueError(f"unsupported payload version: {data.get('version')!r}")
    del data["version"]
    data["frames"] = tuple(_frame(frame) for frame in data["frames"])
    return MomentumVisuals(**data)
