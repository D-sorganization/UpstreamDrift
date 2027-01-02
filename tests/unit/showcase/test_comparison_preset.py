"""Two-swing comparison preset contract, registry and layout (#18130)."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.fleet_render import comparison_layout as layout
from src.shared.python.fleet_render import showcase_regenerator as regen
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
        "schema_version": cp.COMPARISON_SCHEMA_VERSION,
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
    ],
)
def test_bad_presets_fail_closed(path: str, value: Any, code: str) -> None:
    payload = copy.deepcopy(_payload())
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
    assert (left.caption, right.caption) == (
        "Synthetic a - 6-iron",
        "Synthetic b - 7-iron",
    )


def test_showcase_set_accepts_comparisons_but_keeps_the_nine() -> None:
    ids = [f"p{i}" for i in range(9)]
    nine = [regen.PresetEntry(i, f"{i}.json", ("r",), ("FO",)) for i in ids]
    spec = cp.parse_comparison_spec(_payload())
    extra = layout.comparison_entry(spec, "compare_planes.json")
    entries = regen.validate_preset_set(
        [*nine, extra], canonical_ids=ids, comparison_ids=["compare_planes"]
    )
    assert len(entries) == 10 and extra.views == ("FO", "DTL")
    for bad in ([*nine, extra], [*nine[1:], extra]):
        with pytest.raises(regen.PresetSetError):
            regen.validate_preset_set(bad, canonical_ids=ids)


CANONICAL = tuple(f"p{i}" for i in range(9))


def _render(preset: regen.PresetEntry, run_id: str, view: str, staging: Path) -> Path:
    path = staging / f"{preset.preset_id}-{run_id}-{view}.mp4"
    path.write_bytes(path.name.encode())
    return path


def _publish(root: Path, *comparisons: str) -> regen.ShowcaseManifest:
    nine = [regen.PresetEntry(i, f"{i}.json", ("r",), ("FO",)) for i in CANONICAL]
    spec = cp.parse_comparison_spec(_payload())
    extras = [
        replace(layout.comparison_entry(spec, f"{name}.json"), preset_id=name)
        for name in comparisons
    ]
    return regen.regenerate_showcase_package(
        [*nine, *extras],
        canonical_ids=CANONICAL,
        comparison_ids=comparisons,
        output_dir=root / "pkg",
        root_dir=root,
        commit_sha="a" * 40,
        runner=_render,
    )


def _verify(
    root: Path, canonical: tuple[str, ...], *comparisons: str
) -> regen.ShowcaseManifest:
    return regen.verify_showcase_manifest(
        root / "pkg/showcase_manifest.json",
        canonical_ids=canonical,
        comparison_ids=comparisons,
        output_dir=root / "pkg",
        root_dir=root,
    )


def test_package_with_a_comparison_publishes_verifies_and_refreshes(
    tmp_path: Path,
) -> None:
    _publish(tmp_path)
    published = _publish(tmp_path, "compare_planes")
    assert set(published.preset_ids) == {*CANONICAL, "compare_planes"}
    assert _verify(tmp_path, CANONICAL, "compare_planes") == published
    assert _publish(tmp_path, "compare_planes") == published


@pytest.mark.parametrize(
    ("canonical", "comparisons"),
    [
        (CANONICAL, ()),  # manifest holds an undeclared id
        (CANONICAL, ("compare_planes", "compare_absent")),  # declared id missing
        (CANONICAL, ("compare_other",)),  # a different id is declared
        ((*CANONICAL[1:], "p9"), ("compare_planes",)),  # canonical id missing
        (CANONICAL[1:], ("p0", "compare_planes")),  # fewer than nine canonical
    ],
)
def test_verifier_takes_the_declaration_from_the_caller(
    tmp_path: Path, canonical: tuple[str, ...], comparisons: tuple[str, ...]
) -> None:
    _publish(tmp_path, "compare_planes")
    with pytest.raises(regen.PresetSetError):
        _verify(tmp_path, canonical, *comparisons)


def test_refresh_refuses_to_drop_an_undeclared_comparison(tmp_path: Path) -> None:
    published = _publish(tmp_path, "compare_planes")
    with pytest.raises(regen.PresetSetError):
        _publish(tmp_path)
    assert _verify(tmp_path, CANONICAL, "compare_planes") == published


def test_bare_string_is_not_a_comparison_declaration() -> None:
    nine = [regen.PresetEntry(i, f"{i}.json", ("r",), ("FO",)) for i in CANONICAL]
    letter = regen.PresetEntry("z", "z.json", ("r",), ("FO",))
    with pytest.raises(regen.PresetSetError):
        regen.validate_preset_set(
            [*nine, letter], canonical_ids=CANONICAL, comparison_ids="z"
        )
