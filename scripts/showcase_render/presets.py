"""Data-only render presets with one default pointer (``presets.json``)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PRESET_FILE = Path(__file__).with_name("presets.json")
_KINDS = {"renderer": str, "body": str, "grid": bool, "joint_axes": bool}
_POINTERS = {"lighting": "lighting", "material": "materials"}
# A preset must name its renderer and body; the other fields may be left out.
_DEFAULTS = {"lighting": None, "material": None, "grid": False, "joint_axes": False}


@dataclass(frozen=True)
class Preset:
    """One resolved preset; ``grid`` and ``joint_axes`` are independent toggles."""

    name: str
    renderer: str
    body: str
    lighting: dict[str, Any] | None
    material: dict[str, Any] | None
    grid: bool
    joint_axes: bool


def validate(data: dict[str, Any]) -> dict[str, Any]:
    """Return ``data`` if well formed and finite, else raise ``ValueError``."""
    tables = ("presets", "lighting", "materials")
    found = [data.get(table) if isinstance(data, dict) else None for table in tables]
    found += [entry for t in found if isinstance(t, dict) for entry in t.values()]
    if not all(isinstance(item, dict) for item in found):
        raise ValueError(f"preset data needs the tables {tables}, holding objects")
    try:
        json.dumps(data, allow_nan=False)  # ValueError for NaN or infinity
    except TypeError as error:
        raise ValueError("preset data must be plain JSON") from error
    if data.get("default") not in [*data["presets"]]:
        raise ValueError(f"default preset {data.get('default')!r} does not exist")
    for name, given in data["presets"].items():
        preset = _DEFAULTS | given
        if {*preset} != {*_KINDS, *_POINTERS}:
            raise ValueError(f"preset {name!r} has missing or unknown fields")
        if not all(isinstance(preset[key], kind) for key, kind in _KINDS.items()):
            raise ValueError(f"preset {name!r} has a value of the wrong type")
        for key, table in _POINTERS.items():
            if preset[key] not in [None, *data[table]]:
                raise ValueError(f"preset {name!r} names unknown {key} {preset[key]!r}")
    return data


def load(path: Path = PRESET_FILE) -> dict[str, Any]:
    """Read and validate a preset file."""
    return validate(json.loads(Path(path).read_text(encoding="utf-8")))


def resolve(
    data: dict[str, Any],
    name: str | None = None,
    *,
    grid: bool | None = None,
    joint_axes: bool | None = None,
) -> Preset:
    """Resolve ``name`` (or the default), with optional toggle overrides."""
    validate(data)
    toggles = {"grid": grid, "joint_axes": joint_axes}
    if not all(isinstance(toggle, bool | None) for toggle in toggles.values()):
        raise ValueError("grid and joint_axes must each be a bool or None")
    name = data["default"] if name is None else name
    if name not in [*data["presets"]]:
        raise ValueError(f"unknown preset {name!r}")
    fields = _DEFAULTS | data["presets"][name]
    fields |= {key: data[t].get(fields[key]) for key, t in _POINTERS.items()}
    fields |= {key: value for key, value in toggles.items() if value is not None}
    return Preset(name=name, **fields)
