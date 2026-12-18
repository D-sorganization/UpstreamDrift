"""Exported AffineDrift fixture -> ``AffineDriftCompareViewer`` data (#15800).

The exporter (:mod:`.fixture_exporter`) publishes ``affinedrift-compare/v1``;
the merged React viewer reads ``affinedrift_compare.v1``. This adapter derives
the viewer data from a validated export, so every time, angle, joint and event
the viewer draws is an exported value and none is hand-authored. Labels and the
trunk-angle channel come from ``viewer_fixture_settings.json``.

Contract: the input passes :func:`.validate_affinedrift_fixture`, and the
output passes :func:`validate_viewer_fixture`, which refuses everything the
viewer's TypeScript parser throws on. Every check is an explicit ``raise``, so
it also holds under ``python -O``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .fixture_exporter import (
    MAX_FIXTURE_BYTES,
    FixtureSchemaError,
    FixtureSizeExceededError,
    validate_affinedrift_fixture,
)

VIEWER_SCHEMA_VERSION = "affinedrift_compare.v1"
SETTINGS_PATH = Path(__file__).with_name("viewer_fixture_settings.json")
RUN_IDS = ("coupled_trunk", "free_trunk")
MARKER_EVENTS = {"top_of_swing": "tos_index", "impact": "impact_index"}


def _non_empty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class ViewerFixtureSettings:
    """Validated ``viewer_fixture_settings.json`` (``ValueError`` when invalid)."""

    title: str
    trunk_channel: str
    position_unit: str
    time_unit: str
    run_labels: Mapping[str, str]
    marker_labels: Mapping[str, str]

    def __post_init__(self) -> None:
        for name in ("title", "trunk_channel", "position_unit", "time_unit"):
            if not _non_empty_str(getattr(self, name)):
                raise ValueError(f"{name} must be a non-empty string")
        for name, keys in (("run_labels", RUN_IDS), ("marker_labels", MARKER_EVENTS)):
            labels = getattr(self, name)
            if (
                not isinstance(labels, Mapping)
                or set(labels) != set(keys)
                or not all(_non_empty_str(v) for v in labels.values())
            ):
                raise ValueError(
                    f"{name} must map exactly {sorted(keys)} to non-empty strings"
                )


def load_viewer_fixture_settings(path: Path | None = None) -> ViewerFixtureSettings:
    """Read the settings file (``ValueError`` when it is not a valid settings object)."""
    raw = json.loads((path or SETTINGS_PATH).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("viewer fixture settings must be a JSON object")
    try:
        return ViewerFixtureSettings(
            title=raw["title"],
            trunk_channel=raw["trunk_channel"],
            position_unit=raw["position_unit"],
            time_unit=raw["time_unit"],
            run_labels=raw["run_labels"],
            marker_labels=raw["marker_labels"],
        )
    except KeyError as exc:
        raise ValueError(
            f"viewer fixture settings missing required key {exc.args[0]!r}"
        ) from exc


@lru_cache(maxsize=1)
def _default_settings() -> ViewerFixtureSettings:
    return load_viewer_fixture_settings()


def _run(
    exported: Mapping[str, Any], run_id: str, settings: ViewerFixtureSettings
) -> dict[str, Any]:
    source = exported["runs"][run_id]
    angles = source["angles_deg"]
    if settings.trunk_channel not in angles:
        raise FixtureSchemaError(
            f"export carries no angles_deg channel {settings.trunk_channel!r}"
        )
    joints = exported["skeleton_topology"]["joints"]
    frames = [
        {joint: list(source["joints_2d"][joint][i]) for joint in joints}
        for i in range(len(exported["time_s"]))
    ]
    return {
        "id": run_id,
        "label": settings.run_labels[run_id],
        "trunk_angle_deg": list(angles[settings.trunk_channel]),
        "frames": frames,
    }


def to_viewer_fixture(
    exported: Mapping[str, Any], settings: ViewerFixtureSettings | None = None
) -> dict[str, Any]:
    """The ``affinedrift_compare.v1`` viewer data of a validated export.

    Raises:
        TypeError: ``exported`` is not a mapping.
        FixtureSchemaError: the export fails its own validator, lacks the
            configured trunk channel, or the result fails
            :func:`validate_viewer_fixture`.
    """
    if not isinstance(exported, Mapping):
        raise TypeError(f"exported must be a mapping, got {type(exported).__name__}")
    validate_affinedrift_fixture(exported)
    active = settings or _default_settings()
    time_s = list(exported["time_s"])
    joints = exported["skeleton_topology"]["joints"]
    markers = {
        name: {
            "label": active.marker_labels[name],
            "frame_index": exported["events"][event],
            "time_s": time_s[exported["events"][event]],
        }
        for name, event in MARKER_EVENTS.items()
    }
    viewer = {
        "schema_version": VIEWER_SCHEMA_VERSION,
        "title": active.title,
        "units": {
            "angle": exported["provenance"]["angle_unit"],
            "time": active.time_unit,
            "position": active.position_unit,
        },
        "markers": markers,
        "skeleton_bones": [
            [joints[a], joints[b]] for a, b in exported["skeleton_topology"]["bones"]
        ],
        "time_s": time_s,
        "runs": [_run(exported, run_id, active) for run_id in RUN_IDS],
    }
    return validate_viewer_fixture(viewer)


def _finite_series(values: object, where: str, length: int) -> None:
    if (
        not isinstance(values, Sequence)
        or isinstance(values, str)
        or len(values) != length
    ):
        raise FixtureSchemaError(f"{where} must hold exactly {length} values")
    for value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise FixtureSchemaError(f"{where} values must be finite numbers")


def _check_marker(name: str, marker: object, time_s: Sequence[float]) -> None:
    if not isinstance(marker, Mapping) or not _non_empty_str(marker.get("label")):
        raise FixtureSchemaError(f"markers.{name} needs a non-empty label")
    index = marker.get("frame_index")
    if (
        isinstance(index, bool)
        or not isinstance(index, int)
        or not 0 <= index < len(time_s)
    ):
        raise FixtureSchemaError(f"markers.{name}.frame_index names no frame")
    if marker.get("time_s") != time_s[index]:
        raise FixtureSchemaError(f"markers.{name}.time_s is not time_s[frame_index]")


def _check_run(run: object, where: str, n: int, bones: list[list[str]]) -> str:
    if not isinstance(run, Mapping):
        raise FixtureSchemaError(f"{where} must be an object")
    for key in ("id", "label"):
        if not _non_empty_str(run.get(key)):
            raise FixtureSchemaError(f"{where}.{key} must be a non-empty string")
    _finite_series(run.get("trunk_angle_deg"), f"{where}.trunk_angle_deg", n)
    frames = run.get("frames")
    if not isinstance(frames, list) or len(frames) != n:
        raise FixtureSchemaError(f"{where}.frames must hold exactly {n} frames")
    for f, frame in enumerate(frames):
        if not isinstance(frame, Mapping):
            raise FixtureSchemaError(f"{where}.frames[{f}] must be an object")
        for joint, xy in frame.items():
            _finite_series(xy, f"{where}.frames[{f}].{joint}", 2)
        missing = {joint for bone in bones for joint in bone} - set(frame)
        if missing:
            raise FixtureSchemaError(
                f"{where}.frames[{f}] lacks bone joint {min(missing)}"
            )
    return str(run["id"])


def _check_bones(bones: object) -> list[list[str]]:
    if not isinstance(bones, list):
        raise FixtureSchemaError("skeleton_bones must be a list")
    seen: set[frozenset[str]] = set()
    for bone in bones:
        if (
            not isinstance(bone, list)
            or len(bone) != 2
            or not all(_non_empty_str(joint) for joint in bone)
        ):
            raise FixtureSchemaError("skeleton_bones entries must be joint-name pairs")
        key = frozenset(bone)
        if key in seen:
            raise FixtureSchemaError(f"skeleton_bones states {bone} more than once")
        seen.add(key)
    return bones


def validate_viewer_fixture(viewer: Mapping[str, Any]) -> dict[str, Any]:
    """Refuse what ``AffineDriftCompareViewer``'s parser throws on; return a copy.

    Raises:
        FixtureSchemaError: any rule of ``parseAffineDriftCompareData`` broken.
    """
    if viewer.get("schema_version") != VIEWER_SCHEMA_VERSION:
        raise FixtureSchemaError(f"schema_version must be {VIEWER_SCHEMA_VERSION!r}")
    if not _non_empty_str(viewer.get("title")):
        raise FixtureSchemaError("title must be a non-empty string")
    units = viewer.get("units")
    if not isinstance(units, Mapping) or not all(
        _non_empty_str(units.get(k)) for k in ("angle", "time", "position")
    ):
        raise FixtureSchemaError("units must name angle, time and position")
    time_s = viewer.get("time_s")
    if not isinstance(time_s, list) or not time_s:
        raise FixtureSchemaError("time_s must be a non-empty list")
    _finite_series(time_s, "time_s", len(time_s))
    if any(b <= a for a, b in zip(time_s, time_s[1:], strict=False)):
        raise FixtureSchemaError("time_s must strictly increase")
    bones = _check_bones(viewer.get("skeleton_bones"))
    markers = viewer.get("markers")
    if not isinstance(markers, Mapping) or set(markers) != set(MARKER_EVENTS):
        raise FixtureSchemaError(f"markers must be exactly {sorted(MARKER_EVENTS)}")
    for name in MARKER_EVENTS:
        _check_marker(name, markers[name], time_s)
    runs = viewer.get("runs")
    if not isinstance(runs, list) or len(runs) != len(RUN_IDS):
        raise FixtureSchemaError("expected exactly 2 runs")
    ids = [
        _check_run(run, f"runs[{i}]", len(time_s), bones) for i, run in enumerate(runs)
    ]
    if ids[0] == ids[1]:
        raise FixtureSchemaError(f"runs[1].id {ids[1]!r} duplicates runs[0].id")
    return dict(viewer)


def write_viewer_fixture(
    exported_path: Path,
    output_path: Path,
    settings: ViewerFixtureSettings | None = None,
) -> int:
    """Convert the export at ``exported_path`` and write it; return its byte size.

    Raises:
        TypeError: a path is not a :class:`pathlib.Path`.
        FixtureSizeExceededError: the viewer data would reach the 300 KB ceiling.
    """
    for name, path in (("exported_path", exported_path), ("output_path", output_path)):
        if not isinstance(path, Path):
            raise TypeError(f"{name} must be a pathlib.Path, got {type(path).__name__}")
    exported = json.loads(exported_path.read_text(encoding="utf-8"))
    viewer = to_viewer_fixture(exported, settings)
    raw = json.dumps(viewer, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(raw) >= MAX_FIXTURE_BYTES:
        raise FixtureSizeExceededError("viewer fixture meets or exceeds 300 KB ceiling")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(raw)
    return len(raw)
