"""Analytic gates for the kinematic sequence conventions (#17822, #17824).

Every trajectory is a synthetic rigid body whose angular velocity is known in
closed form. No capture data is used.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.conventions import (
    CONVENTION_CAVEATS,
    CONVENTION_LABELS,
    DEFAULT_CONVENTION,
    FunctionalSwingPlane,
    SegmentRotation,
    SequenceConvention,
    analyze_sequence,
    find_shaft_horizontal,
    find_top,
    fit_functional_swing_plane,
    project_segment,
)

pytestmark = [pytest.mark.unit, pytest.mark.scientific]

NORM = SequenceConvention.NORM
GLOBAL_Z = SequenceConvention.GLOBAL_Z
AXIAL = SequenceConvention.AXIAL_ROLL
FSP = SequenceConvention.FSP_NORMAL

DT = 0.004
TIMES = np.arange(101) * DT
LONG_AXIS = np.array([0.0, 0.0, 1.0])
MOUNT = Rotation.from_euler("XYZ", [0.4, -0.7, 1.1])


def _unit(vector: object) -> np.ndarray:
    array = np.asarray(vector, dtype=float)
    return array / np.linalg.norm(array)


NORMAL = _unit([0.2, -0.6, 0.8])


def _plane(normal: np.ndarray = NORMAL) -> FunctionalSwingPlane:
    return FunctionalSwingPlane(normal=normal, window_s=(0.0, 0.4), rms_m=0.0)


def _spin(axis: np.ndarray, angle: np.ndarray, mount: Rotation = MOUNT) -> np.ndarray:
    """Rotate a body mounted at ``mount`` about a fixed world axis."""
    return (Rotation.from_rotvec(angle[:, None] * axis) * mount).as_matrix()


def _pulse(peak_time: float, height: float, width: float = 0.06) -> np.ndarray:
    """Return the integral of a Gaussian rate peaking at ``peak_time``."""
    fine = np.linspace(TIMES[0], TIMES[-1], (len(TIMES) - 1) * 50 + 1)
    rate = height * np.exp(-(((fine - peak_time) / width) ** 2))
    steps = (rate[1:] + rate[:-1]) / 2 * np.diff(fine)
    return np.concatenate([[0.0], np.cumsum(steps)])[::50]


def _segment(axis: np.ndarray, angle: np.ndarray) -> SegmentRotation:
    return SegmentRotation(_spin(axis, angle), LONG_AXIS)


# --- Mandatory gate: tilted rigid body recovers all four projections -------


@pytest.mark.parametrize("rate", [7.5, -7.5])
def test_tilted_axis_recovers_all_four_projections(rate: float) -> None:
    axis = _unit([0.5, -0.3, 0.7])
    result = project_segment(TIMES, _segment(axis, rate * TIMES), _plane())

    long_axis_world = MOUNT.as_matrix() @ LONG_AXIS
    expected = {
        NORM: abs(rate),
        GLOBAL_Z: rate * axis[2],
        AXIAL: rate * axis @ long_axis_world,
        FSP: rate * axis @ NORMAL,
    }
    # The four numbers must differ, or a swapped projection could pass.
    assert np.min(np.diff(sorted(expected.values()))) > 0.1
    np.testing.assert_allclose(
        result.omega_world, np.tile(rate * axis, (len(TIMES), 1)), atol=1e-9
    )
    for convention, value in expected.items():
        np.testing.assert_allclose(result.series(convention), value, atol=1e-9)


def test_precessing_body_recovers_all_four_projections() -> None:
    """R = Rz(a t) Rx(tilt) Rz(b t) has omega = a Z + b e_long."""
    precession, spin, tilt = 6.0, -11.0, 0.9
    times = np.arange(2001) * 2e-4
    angles = np.column_stack(
        [precession * times, np.full_like(times, tilt), spin * times]
    )
    body = SegmentRotation(Rotation.from_euler("ZXZ", angles).as_matrix(), LONG_AXIS)
    result = project_segment(times, body, _plane())

    phase = precession * times
    e_long = np.column_stack(
        [
            np.sin(tilt) * np.sin(phase),
            -np.sin(tilt) * np.cos(phase),
            np.full_like(times, np.cos(tilt)),
        ]
    )
    omega = precession * np.array([0.0, 0.0, 1.0]) + spin * e_long
    inner = slice(1, -1)
    for convention, value in (
        (NORM, np.linalg.norm(omega, axis=1)),
        (GLOBAL_Z, omega[:, 2]),
        (AXIAL, np.full_like(times, spin + precession * np.cos(tilt))),
        (FSP, omega @ NORMAL),
    ):
        np.testing.assert_allclose(
            result.series(convention)[inner], value[inner], atol=2e-5
        )


def test_omega_matches_the_rotation_matrix_derivative_identity() -> None:
    """omega_hat = R_dot R^T, evaluated independently by finite differences."""
    segment = _segment(_unit([0.5, -0.3, 0.7]), _pulse(0.2, 20.0))
    omega = project_segment(TIMES, segment, _plane()).omega_world
    r_dot = np.gradient(segment.rotations, TIMES, axis=0)
    skew = r_dot @ segment.rotations.transpose(0, 2, 1)
    reference = np.column_stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]])
    np.testing.assert_allclose(omega[1:-1], reference[1:-1], atol=0.05)


def test_omega_is_smooth_through_euler_gimbal_lock() -> None:
    """A pitch through 90 degrees is singular for ZYX Euler rates, not for omega."""
    axis = np.array([0.0, 1.0, 0.0])
    segment = SegmentRotation(
        _spin(axis, 8.0 * TIMES, Rotation.identity()), np.array([1.0, 0.0, 0.0])
    )
    result = project_segment(TIMES, segment, _plane())
    np.testing.assert_allclose(result.series(NORM), 8.0, atol=1e-9)


def test_norm_cannot_show_a_reversal_but_the_plane_projection_can() -> None:
    angle = 5.0 * np.abs(TIMES - 0.2)
    result = project_segment(TIMES, _segment(NORMAL, angle), _plane())
    assert np.all(result.series(NORM) >= 0)
    assert result.series(FSP)[10] == pytest.approx(-5.0)
    assert result.series(FSP)[-10] == pytest.approx(5.0)


def test_labels_default_and_caveats() -> None:
    assert DEFAULT_CONVENTION is FSP
    assert [c.value for c in SequenceConvention] == [
        "norm",
        "global_z",
        "axial_roll",
        "fsp_normal",
    ]
    assert CONVENTION_LABELS[AXIAL] == "Axial Roll"
    assert "reversal" in CONVENTION_CAVEATS[NORM]
    assert "tilted" in CONVENTION_CAVEATS[GLOBAL_Z]
    assert "not a sequence" in CONVENTION_CAVEATS[AXIAL]


def test_missing_frames_stay_missing() -> None:
    rotations = _spin(NORMAL, 5.0 * TIMES)
    rotations[50] = np.nan
    result = project_segment(TIMES, SegmentRotation(rotations, LONG_AXIS), _plane())
    for convention in SequenceConvention:
        series = result.series(convention)
        assert np.isnan(series[50])
        assert np.isfinite(np.delete(series, 50)).all()


# --- Functional swing plane ------------------------------------------------


def _arc(sense: float, noise: float = 0.0) -> np.ndarray:
    basis_u = _unit(np.cross(NORMAL, [0.0, 0.0, 1.0]))
    basis_v = np.cross(NORMAL, basis_u)
    angle = sense * 6.0 * TIMES
    points = 1.6 * (np.outer(np.cos(angle), basis_u) + np.outer(np.sin(angle), basis_v))
    offset = noise * np.where(np.arange(len(TIMES)) % 2, 1.0, -1.0)
    return points + [0.1, 0.4, 1.0] + np.outer(offset, NORMAL)


@pytest.mark.parametrize("sense", [1.0, -1.0])
def test_plane_normal_points_along_the_club_rotation(sense: float) -> None:
    plane = fit_functional_swing_plane(TIMES, _arc(sense), (0.1, 0.3))
    np.testing.assert_allclose(plane.normal, sense * NORMAL, atol=1e-9)
    assert plane.rms_m == pytest.approx(0.0, abs=1e-12)
    assert plane.window_s == (0.1, 0.3)


def test_plane_reports_its_rms_residual() -> None:
    plane = fit_functional_swing_plane(TIMES, _arc(1.0, noise=0.003), (0.1, 0.3))
    assert plane.rms_m == pytest.approx(0.003, rel=0.01)


def test_plane_ignores_points_outside_the_window() -> None:
    points = _arc(1.0)
    points[:20] += 5.0
    points[90:] = np.nan
    plane = fit_functional_swing_plane(TIMES, points, (0.1, 0.3))
    np.testing.assert_allclose(plane.normal, NORMAL, atol=1e-9)


def test_plane_rejects_unusable_input() -> None:
    line = np.outer(TIMES, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="collinear"):
        fit_functional_swing_plane(TIMES, line, (0.1, 0.3))
    with pytest.raises(ValueError, match="three"):
        fit_functional_swing_plane(TIMES, _arc(1.0), (0.1, 0.104))
    with pytest.raises(ValueError, match="window"):
        fit_functional_swing_plane(TIMES, _arc(1.0), (0.3, 0.1))
    gap = _arc(1.0)
    gap[50, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit_functional_swing_plane(TIMES, gap, (0.1, 0.3))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"normal": np.array([0.0, 0.0, 2.0])}, "unit"),
        ({"normal": np.array([0.0, np.nan, 1.0])}, "unit"),
        ({"window_s": (0.4, 0.0)}, "window"),
        ({"window_s": (0.0, np.inf)}, "window"),
        ({"rms_m": -1.0}, "rms_m"),
        ({"rms_m": np.nan}, "rms_m"),
    ],
)
def test_plane_contract(change: dict, message: str) -> None:
    fields = {"normal": NORMAL, "window_s": (0.0, 0.4), "rms_m": 0.0} | change
    with pytest.raises(ValueError, match=message):
        FunctionalSwingPlane(**fields)


# --- Sequence --------------------------------------------------------------

PEAKS = {"pelvis": 0.20, "thorax": 0.24, "lead_arm": 0.28, "club": 0.32}
SPEEDS = {"pelvis": 8.0, "thorax": 12.0, "lead_arm": 18.0, "club": 40.0}


def _swing(
    peaks: dict[str, float] = PEAKS, axis: np.ndarray = NORMAL
) -> dict[str, SegmentRotation]:
    return {
        name: _segment(axis, _pulse(time, SPEEDS[name])) for name, time in peaks.items()
    }


def test_sequence_reports_order_timing_gain_and_deceleration() -> None:
    report = analyze_sequence(TIMES, _swing(), _plane(), top_s=0.08, impact_s=0.38)

    assert report.peak_order[FSP] == ("pelvis", "thorax", "lead_arm", "club")
    assert report.order_check == "consistent"
    assert AXIAL not in report.peaks
    peaks = report.peaks[FSP]
    for name, time in PEAKS.items():
        assert peaks[name].time_s == pytest.approx(time)
        assert peaks[name].before_impact_ms == pytest.approx((0.38 - time) * 1e3)
        assert peaks[name].resolution_ms == pytest.approx(4.0)
        assert peaks[name].speed_rad_s == pytest.approx(SPEEDS[name], rel=0.01)
        assert peaks[name].timing == "resolved"
        deceleration = peaks[name].deceleration_rad_s2
        assert deceleration is not None and deceleration > 0
    assert peaks["pelvis"].speed_gain is None
    assert peaks["club"].speed_gain == pytest.approx(40 / 18, rel=0.01)


def test_left_handed_swing_reads_the_same_sequence() -> None:
    """Mirrored rotation is negative about +Z but still the downswing sense."""
    mirrored = NORMAL * [1.0, 1.0, -1.0]
    report = analyze_sequence(
        TIMES, _swing(axis=mirrored), _plane(mirrored), top_s=0.08, impact_s=0.38
    )
    assert report.order_check == "consistent"
    assert report.projections["club"].series(GLOBAL_Z).min() < -20
    assert report.peaks[GLOBAL_Z]["club"].speed_rad_s > 20


def test_backswing_speed_is_not_a_downswing_peak() -> None:
    """A fast reverse rotation inside the window must not win an absolute peak."""
    swing = _swing()
    swing["club"] = _segment(NORMAL, _pulse(0.32, 40.0) - _pulse(0.10, 60.0, 0.02))
    report = analyze_sequence(TIMES, swing, _plane(), top_s=0.08, impact_s=0.38)
    assert report.peaks[FSP]["club"].time_s == pytest.approx(0.32)
    assert report.peaks[NORM]["club"].time_s == pytest.approx(0.10)
    assert report.order_check == "differs"


def test_peaks_one_frame_apart_are_unresolved() -> None:
    swing = _swing(PEAKS | {"thorax": 0.204})
    report = analyze_sequence(TIMES, swing, _plane(), top_s=0.08, impact_s=0.38)
    assert report.order_check == "unresolved"

    swing = _swing(PEAKS | {"thorax": 0.208})
    report = analyze_sequence(TIMES, swing, _plane(), top_s=0.08, impact_s=0.38)
    assert report.order_check == "consistent"


def test_peak_within_a_frame_of_impact_is_unresolved() -> None:
    report = analyze_sequence(TIMES, _swing(), _plane(), top_s=0.08, impact_s=0.324)
    assert report.peaks[FSP]["club"].timing == "unresolved"
    assert report.peaks[FSP]["lead_arm"].timing == "resolved"


def test_segment_without_downswing_rotation_has_no_resolved_peak() -> None:
    swing = _swing()
    swing["pelvis"] = _segment(NORMAL, -3.0 * TIMES)
    report = analyze_sequence(TIMES, swing, _plane(), top_s=0.08, impact_s=0.38)
    peak = report.peaks[FSP]["pelvis"]
    assert (peak.speed_rad_s, peak.timing) == (0.0, "unresolved")
    assert report.peaks[FSP]["thorax"].speed_gain is None


def test_global_z_is_unresolved_for_a_vertical_plane() -> None:
    normal = np.array([0.0, 1.0, 0.0])
    report = analyze_sequence(
        TIMES, _swing(axis=normal), _plane(normal), top_s=0.08, impact_s=0.38
    )
    assert report.peaks[GLOBAL_Z]["club"].timing == "unresolved"
    assert report.order_check == "unresolved"


# --- Contracts -------------------------------------------------------------


def test_sequence_rejects_unusable_input() -> None:
    swing = _swing()
    with pytest.raises(ValueError, match="two segments"):
        analyze_sequence(
            TIMES, {"club": swing["club"]}, _plane(), top_s=0.08, impact_s=0.38
        )
    for top, impact in ((0.38, 0.08), (0.08, 0.5), (-0.1, 0.38), (np.nan, 0.38)):
        with pytest.raises(ValueError, match="Top"):
            analyze_sequence(TIMES, swing, _plane(), top_s=top, impact_s=impact)
    rotations = swing["club"].rotations.copy()
    rotations[60] = np.nan
    swing["club"] = SegmentRotation(rotations, LONG_AXIS)
    with pytest.raises(ValueError, match="club.*missing"):
        analyze_sequence(TIMES, swing, _plane(), top_s=0.08, impact_s=0.38)


def test_projection_rejects_unusable_input() -> None:
    rotations = _spin(NORMAL, 5.0 * TIMES)
    good = SegmentRotation(rotations, LONG_AXIS)
    with pytest.raises(ValueError, match="times"):
        project_segment(TIMES[::-1], good, _plane())
    with pytest.raises(ValueError, match="times"):
        project_segment(TIMES[:-1], good, _plane())
    with pytest.raises(ValueError, match="unit"):
        SegmentRotation(rotations, np.array([0.0, 0.0, 2.0]))
    with pytest.raises(ValueError, match="orthonormal"):
        SegmentRotation(rotations * 1.1, LONG_AXIS)
    with pytest.raises(ValueError, match="right-handed"):
        SegmentRotation(rotations * -1.0, LONG_AXIS)
    partial = rotations.copy()
    partial[3, 0, 0] = np.nan
    with pytest.raises(ValueError, match="entirely NaN"):
        SegmentRotation(partial, LONG_AXIS)


def test_results_do_not_alias_or_expose_mutable_arrays() -> None:
    rotations = _spin(NORMAL, 5.0 * TIMES)
    segment = SegmentRotation(rotations, LONG_AXIS)
    rotations[:] = 0.0
    result = project_segment(TIMES, segment, _plane())
    np.testing.assert_allclose(result.series(NORM), 5.0, atol=1e-9)
    with pytest.raises(ValueError, match="read-only"):
        result.series(NORM)[0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        segment.rotations[0] = 1.0


# --- Club events used by every metric --------------------------------------


def test_top_is_the_last_in_plane_reversal_before_impact() -> None:
    rate = -np.cos(2 * np.pi * TIMES / 0.32)  # reversals at 0.08, 0.24, 0.40
    rate[TIMES < 0.06] = 1.0
    rate[TIMES < 0.03] = -1.0  # an earlier waggle also reverses; it is ignored
    assert find_top(TIMES, rate, impact_s=0.23) == pytest.approx(0.08, abs=1e-4)


def test_top_needs_a_reversal_and_complete_frames() -> None:
    with pytest.raises(ValueError, match="reversal"):
        find_top(TIMES, np.ones(len(TIMES)), impact_s=0.3)
    rate = TIMES - 0.2
    rate[60] = np.nan
    with pytest.raises(ValueError, match="missing"):
        find_top(TIMES, rate, impact_s=0.3)


def test_p6_is_the_last_downward_pass_through_horizontal() -> None:
    height = np.interp(TIMES, [0.0, 0.1, 0.15, 0.3, 0.4], [-1.0, -0.1, 0.5, -1.0, -1.0])
    assert find_shaft_horizontal(
        TIMES, height, top_s=0.12, impact_s=0.3
    ) == pytest.approx(0.2, abs=1e-6)
    with pytest.raises(ValueError, match="horizontal"):
        find_shaft_horizontal(TIMES, height, top_s=0.22, impact_s=0.3)


@pytest.mark.parametrize(
    "normal,window,rms",
    [
        (np.array([True, False, False]), (0.0, 1.0), 0.0),
        (["1", "0", "0"], (0.0, 1.0), 0.0),
        (np.array([0.0, 0.0, 1.0]), (False, True), 0.0),
        (np.array([0.0, 0.0, 1.0]), ("0", "1"), 0.0),
        (np.array([0.0, 0.0, 1.0]), (0.0, 1.0), True),
        (np.array([0.0, 0.0, 1.0]), (0.0, 1.0), "0.1"),
        (np.array([0.0, 0.0, 1.0]), (0.0, 1.0), np.nan),
        (np.array([0.0, 0.0, 1.0]), (0.0, 1.0), np.inf),
        (np.array([0.0, 0.0, 1.0]), (0.0, 1.0), -1.0),
    ],
)
def test_plane_rejects_bool_string_and_nonfinite_numbers(normal, window, rms) -> None:
    with pytest.raises(ValueError):
        FunctionalSwingPlane(normal=normal, window_s=window, rms_m=rms)


@pytest.mark.parametrize(
    "rotations,long_axis",
    [
        (np.tile(np.eye(3, dtype=bool), (2, 1, 1)), LONG_AXIS),
        ([[["1", "0", "0"]] * 3] * 2, LONG_AXIS),
        (np.tile(np.eye(3), (2, 1, 1)), np.array([True, False, False])),
        (np.tile(np.eye(3), (2, 1, 1)), ["0", "1", "0"]),
        (np.tile(np.eye(3), (2, 1, 1)), np.array([np.nan, 0.0, 0.0])),
    ],
)
def test_segment_rotation_rejects_bool_string_and_nonfinite(
    rotations, long_axis
) -> None:
    with pytest.raises(ValueError):
        SegmentRotation(rotations=rotations, long_axis_local=long_axis)
