"""Two-swing comparison preset contract, registry and layout (#18130)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.fleet_render import comparison_layout as layout
from src.shared.python.showcase import comparison_preset as cp
from src.shared.python.showcase import preset_07_registry as reg

pytestmark = pytest.mark.unit


def _swing(swing_id: str, club: str, shift: float) -> dict[str, Any]:
    names = ("address", "top", "transition", "delta", "impact", "finish")
    times = (0.0, 0.7, 0.75, 0.9, 0.95, 1.6)
    return {
        "swing_id": swing_id,
        "bundle_sha256": "ab" * 32,
        "caption": f"Synthetic {swing_id} - {club}",
        "club": club,
        "height_m": 1.8,
        "club_length_m": None,
        "camera_id": "parkland_static",
        "loads_plausible": False,
        "events": {n: t + shift for n, t in zip(names, times, strict=True)},
        "channels": [
            {"name": "plane", "kind": "angle", "provenance": "measured"},
            {"name": "torque", "kind": "load", "provenance": "fitted"},
            {"name": "carry", "kind": "ball_flight", "provenance": "assumed"},
        ],
    }


def _payload() -> dict[str, Any]:
    return {
        "schema_version": reg.COMPARISON_SCHEMA_VERSION,
        "preset_id": "compare_planes",
        "output_relpath": "comparisons/planes.mp4",
        "plate_id": "parkland_fairway",
        "width": 1920,
        "height": 1080,
        "fps": 30.0,
        "alignment": "phase_events",
        "length_normalization": "none",
        "views": ["FO", "DTL"],
        "reference": _swing("a", "6-iron", 0.0),
        "other": _swing("b", "7-iron", 0.3),
    }


def test_existing_registry_loads_and_resolves_the_preset(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    path.write_text(json.dumps(_payload()), encoding="utf-8")
    spec = reg.resolve_preset_file(path)
    registry = reg.PresetRegistry()
    registry.register(spec)
    assert registry.get("compare_planes") is spec
    with pytest.raises(reg.PresetRegistryError) as err:
        registry.register(replace(spec, manifest_id="0" * 64))
    assert err.value.code == "FORGED_RECORD"


def test_rules_follow_club_and_plausibility() -> None:
    spec = cp.parse_comparison_spec(_payload())
    assert spec.channel_rules() == {
        "plane": "difference",
        "torque": "not_comparable",
        "carry": "not_comparable",
    }
    assert spec.mismatch_label() == "6-iron vs 7-iron, club mismatch"
    assert spec.clock().sync_error_s() <= 1e-3


def _set(payload: dict[str, Any], path: str, value: Any) -> None:
    *parents, last = path.split(".")
    node: Any = payload
    for key in parents:
        node = node[int(key)] if isinstance(node, list) else node[key]
    node[last] = value


@pytest.mark.parametrize(
    ("path", "value", "code"),
    [
        ("alignment", "eyeball", "INVALID_ALIGNMENT"),
        ("length_normalization", "club_length", "MISSING_SCALE_METADATA"),
        ("views", ["DTL", "FO"], "INVALID_VIEWS"),
        ("other.swing_id", "a", "DUPLICATE_SWING"),
        ("other.camera_id", "elsewhere", "CAMERA_MISMATCH"),
        ("other.events.top", 9.0, "INVALID_EVENTS"),
        ("other.bundle_sha256", "nope", "INVALID_BUNDLE"),
        ("other.channels.0.provenance", "guess", "INVALID_CHANNEL"),
        ("other.channels.0.name", "lie", "CHANNEL_MISMATCH"),
        ("output_relpath", "C:/private/x.mp4", "INVALID_PATH"),
        ("surprise", 1, "INVALID_SCHEMA"),
        ("other.height_m", 180.0, "INVALID_LENGTH"),
        ("other.height_m", 10**400, "INVALID_LENGTH"),
        ("other.club_length_m", float("nan"), "INVALID_LENGTH"),
    ],
)
def test_bad_presets_fail_closed(path: str, value: Any, code: str) -> None:
    payload = _payload()
    _set(payload, path, value)
    with pytest.raises(reg.PresetRegistryError) as err:
        cp.parse_comparison_spec(payload)
    assert err.value.code == code


def test_height_scale_uses_metadata_only() -> None:
    payload = _payload() | {"length_normalization": "height"}
    payload["other"]["height_m"] = 2.0
    assert cp.parse_comparison_spec(payload).length_scale() == pytest.approx(0.9)


def test_split_panels_match_and_do_not_overlap() -> None:
    spec = cp.parse_comparison_spec(_payload())
    left, right = layout.split_panes(spec)
    assert (left.width, left.height, left.y) == (right.width, right.height, right.y)
    assert left.x + left.width <= right.x
    assert right.x + right.width <= spec.width
    captions = ("Synthetic a - 6-iron", "Synthetic b - 7-iron")
    assert (left.caption, right.caption) == captions


def test_showcase_entry_keeps_face_on_first() -> None:
    entry = layout.comparison_entry(cp.parse_comparison_spec(_payload()), "c.json")
    assert (entry.preset_id, entry.views) == ("compare_planes", ("FO", "DTL"))


@pytest.mark.parametrize("scale", ["height", "club_length", "none"])
def test_only_length_channels_are_normalized(scale: str) -> None:
    payload = _payload() | {"length_normalization": scale}
    for key, length in (("reference", 1.0), ("other", 1.25)):
        swing = payload[key]
        swing["club_length_m"] = length
        swing["channels"].append(
            {"name": "reach", "kind": "length", "provenance": "measured"}
        )
    payload["other"]["height_m"] = 2.0
    spec = cp.parse_comparison_spec(payload)
    expected = {"height": 0.9, "club_length": 0.8, "none": 1.0}[scale]
    assert spec.normalize_other_value("reach", 2.0) == pytest.approx(2 * expected)
    assert spec.normalize_other_value("plane", -37.5) == -37.5
    assert spec.normalize_other_value("torque", 12.0) == 12.0
    with pytest.raises(reg.PresetRegistryError, match="undeclared"):
        spec.normalize_other_value("undeclared", 1.0)


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), "1.0"])
def test_angle_samples_require_finite_numbers(bad: Any) -> None:
    spec = cp.parse_comparison_spec(_payload())
    with pytest.raises(reg.PresetRegistryError):
        spec.normalize_other_value("plane", bad)
