"""#15296: the upper arm and the forearm are separate subject settings.

One shared ``arm_scale`` cannot correct an upper arm that is too long together
with a forearm that is too short, which is what the driver receipt reports.
All marker data here are synthetic; no capture value is used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching import anthropometric_geometry as geometry
from src.shared.python.motion_matching import segment_fit_acceptance as fit
from src.shared.python.motion_matching.anthropometry import segment_parameters
from src.shared.python.motion_matching.execution import assets, spec_builder
from src.shared.python.motion_matching.execution import subject_preset as presets
from src.shared.python.motion_matching.marker_arm_sizing import (
    SIDES,
    ArmMarkerSettings,
    ArmSizing,
    arm_scale_from_markers,
)

pytestmark = pytest.mark.unit

NAME = "tour_average_driver"
SPLIT = {"upper_arm_scale": 0.92, "forearm_scale": 1.08}


def _preset_file(folder: Path, **settings: Any) -> Path:
    raw = json.loads(presets.subject_preset_path(NAME).read_text(encoding="utf-8"))
    raw["settings"].update(settings)
    raw["provenance"].update(dict.fromkeys(settings, "synthetic test value"))
    path = folder / "preset.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _length(group: str) -> float:
    preset = presets.load_subject_preset(NAME)
    return segment_parameters(preset.stature_m, preset.mass_kg, group).length_m


def _sizing(upper_scale: float, forearm_scale: float) -> ArmSizing:
    """Sizing of straight synthetic arms with the stated marker standoffs."""
    s = ArmMarkerSettings()
    upper = upper_scale * _length("upper_arm")
    forearm = forearm_scale * _length("forearm")
    labels, columns = [], []
    for side in SIDES:
        labels += [
            side + n for n in (s.shoulder_marker, s.elbow_marker, s.wrist_marker)
        ]
        columns += [
            [0.0, 0.0, s.shoulder_marker_above_joint_m],
            [0.0, s.elbow_marker_from_joint_m, -upper],
            [s.wrist_marker_from_joint_m, 0.0, -upper - forearm],
        ]
    points = np.repeat(np.array(columns)[None], 400, axis=0)
    preset = presets.load_subject_preset(NAME)
    valid = np.ones(points.shape[:2], dtype=bool)
    return arm_scale_from_markers(
        points, valid, labels, preset.stature_m, preset.mass_kg, s
    )


def _joint_z(document: dict[str, Any], child: str) -> float:
    joint = next(j for j in document["joints"] if j["child"].endswith("/" + child))
    return float(joint["parent_to_base"][2][3])


def _arm_lengths(document: dict[str, Any]) -> tuple[float, float]:
    return (
        -_joint_z(document, "Spherical Solid"),
        -2 * _joint_z(document, "LLowerForearm"),
    )


def test_marker_fitted_segment_scales_bring_the_arm_within_tolerance(
    tmp_path: Path,
) -> None:
    sizing = _sizing(0.92, 1.08)
    shared = _preset_file(tmp_path, arm_scale=sizing.arm_scale)
    before = fit.evaluate_arm_sizing_against_preset(sizing, shared)
    assert not fit.arm_segments_within_tolerance(before)

    settings = sizing.segment_scale_settings()
    assert settings == pytest.approx(SPLIT, abs=1e-9)
    after = fit.evaluate_arm_sizing_against_preset(
        sizing, _preset_file(tmp_path, **settings)
    )
    assert fit.arm_segments_within_tolerance(after)
    assert max(c.abs_length_error_m for c in after) < 1e-9


def test_the_builder_places_the_joints_at_the_preset_segment_scales(
    tmp_path: Path,
) -> None:
    preset = presets.load_subject_preset(_preset_file(tmp_path, **SPLIT))
    document = spec_builder.compose_anthropometric_document(
        **preset.builder_kwargs()
    ).document
    assert _arm_lengths(document) == pytest.approx(
        (0.92 * _length("upper_arm"), 1.08 * _length("forearm"))
    )
    assert {k: document["subject"][k] for k in SPLIT} == SPLIT


def test_an_unset_segment_scale_follows_the_shared_arm_scale() -> None:
    native = json.loads(assets.get_native_geometry_spec(None).read_text())
    subject = {"stature_m": 1.82, "mass_kg": 78.0, "arm_scale": 1.05}
    plain = geometry.build_upper_body(native, **subject)
    unset = geometry.build_upper_body(
        native, **subject, upper_arm_scale=None, forearm_scale=None
    )
    assert unset == plain
    assert not set(SPLIT) & set(plain["subject"])
    one = geometry.build_upper_body(native, **subject, forearm_scale=0.95)
    assert _arm_lengths(one) == pytest.approx(
        (1.05 * _length("upper_arm"), 0.95 * _length("forearm"))
    )
    assert "upper_arm_scale" not in one["subject"]


@pytest.mark.parametrize("key", sorted(SPLIT))
@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_a_segment_scale_outside_its_domain_is_refused(
    tmp_path: Path, key: str, bad: float
) -> None:
    with pytest.raises(ValueError, match=key):
        presets.load_subject_preset(_preset_file(tmp_path, **{key: bad}))
    with pytest.raises(ValueError, match=key):
        geometry.build_upper_body(stature_m=1.82, mass_kg=78.0, **{key: bad})


def test_an_explicit_arm_scale_flag_wins_over_the_preset_split(tmp_path: Path) -> None:
    argv = [
        *("--native", str(assets.get_native_geometry_spec(None))),
        *("--osim", str(assets.get_opensim_model(None))),
        *("--native-candidate", str(assets.get_candidate_geometry_spec(None))),
        *("--subject-preset", str(_preset_file(tmp_path, **SPLIT))),
        *("--output", str(tmp_path / "out"), "--arm-scale", "1.02"),
    ]
    assert spec_builder.main(argv) == 0
    document = json.loads(
        (tmp_path / "out/full_body_spec_anthro_driver.json").read_text()
    )
    assert _arm_lengths(document) == pytest.approx(
        (1.02 * _length("upper_arm"), 1.02 * _length("forearm"))
    )
