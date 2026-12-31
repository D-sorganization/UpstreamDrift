"""Data-only render presets with one default pointer (``presets.json``)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PRESET_FILE = Path(__file__).with_name("presets.json")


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
    """Return ``data`` if every pointer in it resolves, else raise ``ValueError``."""
    if data.get("default") not in data.get("presets", {}):
        raise ValueError(f"default preset {data.get('default')!r} does not exist")
    for name, preset in data["presets"].items():
        for key, table in (("lighting", "lighting"), ("material", "materials")):
            if preset[key] is not None and preset[key] not in data[table]:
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
    name = name or data["default"]
    if name not in data["presets"]:
        raise ValueError(f"unknown preset {name!r}")
    preset = data["presets"][name]
    return Preset(
        name=name,
        renderer=preset["renderer"],
        body=preset["body"],
        lighting=data["lighting"].get(preset["lighting"]),
        material=data["materials"].get(preset["material"]),
        grid=preset["grid"] if grid is None else grid,
        joint_axes=preset["joint_axes"] if joint_axes is None else joint_axes,
    )
