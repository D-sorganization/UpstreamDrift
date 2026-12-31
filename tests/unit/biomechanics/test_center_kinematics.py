"""Signed center motion and address geometry for both stances (#17940)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from src.shared.python import biomechanics as bm

pytestmark = pytest.mark.unit

PELVIS = np.array([[0.6, 1.9, 1.2], [1, 2, 1], [1.2, 2.3, 0.9]])
CHEST = np.array([[0.7, 2.3, 1.5], [0.8, 2.1, 1.6], [1.5, 2, 1.8]])


def _measure(**overrides: Any) -> bm.CenterKinematics:
    frame = bm.CenterFrame(
        target=overrides.pop("target", [1, 0, 0]),
        toward_ball=overrides.pop("toward_ball", [0, 1, 0]),
        up=overrides.pop("up", [0, 0, 1]),
        confirmed=overrides.pop("frame_confirmed", True),
    )
    args: dict[str, Any] = {
        "pelvis_m": PELVIS,
        "chest_m": CHEST,
        "address_frame": 1,
        "frame": frame,
        "ground_point_m": [1, 2, 0.25],
    }
    return bm.compute_center_kinematics(**(args | overrides))


@pytest.mark.parametrize("side", [1, -1], ids=["right", "left"])
def test_signed_displacements_and_absolute_gap(side: int) -> None:
    report = _measure(toward_ball=[0, side, 0])
    assert isinstance(report, bm.CenterKinematics)
    assert report.unit == "m"
    assert_allclose(report.pelvis.sway, [-0.4, 0, 0.2])
    assert_allclose(report.pelvis.thrust, [-0.1 * side, 0, 0.3 * side])
    assert_allclose(report.pelvis.lift, [0.2, 0, -0.1])
    assert_allclose(report.chest.sway, [-0.1, 0, 0.7])
    assert_allclose(report.chest.thrust, [0.2 * side, 0, -0.1 * side])
    assert_allclose(report.chest.lift, [-0.1, 0, 0.2])
    assert_allclose(report.sway_gap, [0.1, -0.2, 0.3])
    assert_allclose(report.sway_gap_delta, [0.3, 0, 0.5])


@pytest.mark.parametrize(("unit", "scale"), [("cm", 100), ("in", 1 / 0.0254)])
def test_units_cover_metrics_and_projected_endpoints(unit: str, scale: float) -> None:
    report = _measure(unit=unit)
    assert report.unit == unit
    assert_allclose(report.sway_gap, np.array([0.1, -0.2, 0.3]) * scale)
    assert_allclose(report.pelvis.lift, np.array([0.2, 0, -0.1]) * scale)
    expected = np.stack([PELVIS, CHEST], axis=1)
    expected[:, :, 2] = 0.25
    assert_allclose(report.project("ground"), expected * scale)


def test_arbitrary_world_rotation_and_translation_preserve_every_plane() -> None:
    # Rotate about world Y so the physical ground is tilted in lab coordinates.
    axes = np.array([[0.6, 0, -0.8], [0, 1, 0], [0.8, 0, 0.6]])
    shift = [8, -3, 1]
    report = _measure(
        pelvis_m=PELVIS @ axes + shift,
        chest_m=CHEST @ axes + shift,
        ground_point_m=np.array([1, 2, 0.25]) @ axes + shift,
        target=axes[0],
        toward_ball=axes[1],
        up=axes[2],
    )
    assert_allclose(report.chest.lift, [-0.1, 0, 0.2], atol=1e-14)
    assert_allclose(report.sway_gap, [0.1, -0.2, 0.3])
    endpoints = np.stack([PELVIS, CHEST], axis=1)
    planes = {"ground": (2, 0.25)}
    for i, center in enumerate(("pelvis", "chest")):
        for j, metric in enumerate(("sway", "thrust", "lift")):
            planes[f"{center}_{metric}"] = j, endpoints[1, i, j]
    assert set(report.planes) == set(planes)
    for name, (axis, value) in planes.items():
        projected = report.project(name)
        expected = endpoints.copy()
        expected[:, :, axis] = value
        assert_allclose(projected, expected @ axes + shift, atol=1e-14)
        normal = report.planes[name].normal
        assert_allclose(normal, axes[axis])
        assert_allclose((projected - report.planes[name].point) @ normal, 0, atol=1e-14)


@pytest.mark.parametrize(
    "invalid",
    [
        {"frame": None},
        {"frame_confirmed": False},
        {"frame_confirmed": 1},
        {"frame_confirmed": "yes"},
        {"target": [True, 0, 0]},
        {"target": [2, 0, 0]},
        {"target": [0, 0, 0]},
        {"toward_ball": [1, 0, 0]},
        {"up": [0, 1, 0]},
        {"up": [0, 0, np.nan]},
        {"up": [0, 0, 1.000001]},
        {"up": [0, 0]},
        {"target": [[1, 0, 0]]},
        {"pelvis_m": [[0, 1, 2], [3, False, 4], [3, 4, 5]]},
        {"chest_m": np.full((3, 3), np.inf)},
        {"pelvis_m": PELVIS[:1]},
        {"pelvis_m": PELVIS[0]},
        {"chest_m": CHEST[:, :2]},
        {"ground_point_m": [0, 0, np.inf]},
        {"ground_point_m": [0, 0, False]},
        {"address_frame": True},
        {"address_frame": np.bool_(False)},
        {"address_frame": -1},
        {"address_frame": 3},
        {"address_frame": 1.0},
        {"unit": "ft"},
        {"chest_m": np.full((3, 3), 1e308), "unit": "cm"},
    ],
)
def test_invalid_measurement_is_refused(invalid: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _measure(**invalid)


def test_single_frame_snapshot_survives_input_reuse() -> None:
    pelvis = PELVIS[1:2].copy()
    report = _measure(pelvis_m=pelvis, chest_m=CHEST[1:2], address_frame=0)
    pelvis[:] = 0
    assert_allclose(report.project("ground")[0, 0], [1, 2, 0.25])
    assert_allclose(report.sway_gap_delta, [0])


@pytest.mark.parametrize("side", [1, -1])
def test_accepted_axis_roundoff_does_not_scale_lengths_or_shift_planes(
    side: int,
) -> None:
    report = _measure(
        target=[1 + 4e-9, 0, 0],
        toward_ball=[0, side * (1 - 4e-9), 0],
        up=[0, 0, 1 + 4e-9],
    )
    for name, plane in report.planes.items():
        residual = (report.project(name) - plane.point) @ plane.normal
        assert_allclose(residual, 0, atol=1e-14)
    assert_allclose(report.pelvis.thrust[-1], side * 0.3, atol=1e-14, rtol=0)
    assert_allclose(report.sway_gap[-1], 0.3, atol=1e-14, rtol=0)
    assert_allclose(report.chest.lift[-1], 0.2, atol=1e-14, rtol=0)
