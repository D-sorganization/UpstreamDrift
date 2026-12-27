"""FC-024b regressions: masked work closure and swing-plane direction (#17396)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.biomechanics import fsp_integration as fsp
from src.shared.python.biomechanics.cf_cp_uncertainty_ledger import (
    InverseDynamicsWorkAudit,
    audit_inverse_dynamics_work_ledger,
)
from src.shared.python.biomechanics.isp_force_metrics import compute_isp_plane_motion

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.mark.parametrize("hub_power_w", [0.0, 0.5])
def test_200_j_closure_failure_is_not_masked_by_the_work_floor(
    hub_power_w: float,
) -> None:
    """200 J of kinetic energy with almost no work is a violated ledger."""
    t = np.array([0.0, 0.5, 1.0])
    rep = audit_inverse_dynamics_work_ledger(
        t, np.full(3, hub_power_w), np.zeros(3), 200.0 * t
    )
    assert rep.power_balance_residual_j == pytest.approx(200.0 - hub_power_w)
    assert rep.status == "closure_violation"
    assert rep.qualifies is False
    # Hub share is the hub fraction of logged |work| (0.0 when none was logged).
    assert rep.work_share_hub == pytest.approx(1.0 if hub_power_w else 0.0)


def test_hand_built_audit_cannot_mask_200_j_as_below_floor() -> None:
    """The record guard refuses the masked status, not only the builder."""
    with pytest.raises(ValueError, match="closure_violation"):
        InverseDynamicsWorkAudit(
            w_hub_j=0.0,
            w_wrist_j=0.0,
            delta_kinetic_energy_j=200.0,
            power_balance_residual_j=200.0,
            denominator_j=0.0,
            work_share_hub=None,
            status="below_resolution_floor",
        )


def _plane(slope_deg: float, trace_deg: float) -> fsp._NumpyPlane:
    """Plane with the given slope whose ground trace has azimuth trace_deg."""
    s, a = math.radians(slope_deg), math.radians(trace_deg)
    normal = np.array(
        [math.sin(s) * math.sin(a), -math.sin(s) * math.cos(a), math.cos(s)]
    )
    return fsp._NumpyPlane(normal=normal, centroid=np.zeros(3))


@pytest.fixture
def numpy_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the NumPy dispatch path; Rust has twin tests in ``fsp.rs``."""
    monkeypatch.setattr(fsp, "_RUST_AVAILABLE", False)


@pytest.mark.parametrize("slope_deg", [30.0, 60.0, 90.0])
@pytest.mark.parametrize("trace_deg", [-75.0, -10.0, 0.0, 25.0, 90.0])
@pytest.mark.usefixtures("numpy_path")
def test_fsp_direction_follows_the_plane_normal(
    slope_deg: float, trace_deg: float
) -> None:
    """Direction against +X is the ground-trace azimuth, for either normal sign."""
    plane = _plane(slope_deg, trace_deg)
    flipped = fsp._NumpyPlane(normal=-plane.normal, centroid=plane.centroid)
    target = np.array([1.0, 0.0, 0.0])
    assert fsp._direction_deg(plane, target) == pytest.approx(trace_deg)
    assert fsp._direction_deg(flipped, target) == pytest.approx(trace_deg)


@pytest.mark.usefixtures("numpy_path")
def test_fsp_direction_is_relative_to_the_target_line() -> None:
    """Turning the target line turns the reported direction the other way."""
    target = np.array([math.cos(math.radians(10)), math.sin(math.radians(10)), 0.4])
    assert fsp._direction_deg(_plane(60.0, 25.0), target) == pytest.approx(15.0)


@pytest.mark.usefixtures("numpy_path")
def test_fsp_direction_is_undefined_for_a_vertical_target() -> None:
    """No horizontal target component: NaN, never a plausible 0.0."""
    target = np.array([0.0, 0.0, 1.0])
    assert math.isnan(fsp._direction_deg(_plane(60.0, 25.0), target))


def _arc_frames(**names: float) -> list[dict[str, np.ndarray]]:
    """Frames carrying one circular-arc position per name, scaled by its value."""
    angles = np.linspace(0.0, math.pi, 20)
    return [
        {
            name: scale * np.array([math.cos(a), math.sin(a), math.sin(a)])
            for name, scale in names.items()
        }
        for a in angles
    ]


@pytest.mark.parametrize("hand_key", ["lead_hand", "grip_end"])
def test_hand_position_is_never_reported_as_the_clubhead(hand_key: str) -> None:
    """Frames without a clubhead must fail rather than fit the hand path."""
    with pytest.raises(ValueError, match="clubhead"):
        fsp.compute_swing_fsp(_arc_frames(**{hand_key: 0.5}))


@pytest.mark.usefixtures("numpy_path")
def test_missing_hand_is_not_filled_from_the_clubhead() -> None:
    """Absent hands leave the plane usable but the hand deviations undefined."""
    result = fsp.compute_swing_fsp(_arc_frames(clubhead=1.0))
    assert np.all(np.isfinite(result.clubhead_deviations))
    assert np.all(np.isnan(result.hand_deviations))


def test_normal_sign_flip_is_not_an_18000_deg_s_plane_rotation() -> None:
    """``n`` and ``-n`` are one plane, so a sign flip is not motion."""
    n = np.array([0.6, 0.0, 0.8])
    normals = np.array([n, n, -n, -n, n])
    for row in compute_isp_plane_motion(0.01 * np.arange(5), normals, [True] * 5):
        assert row.valid
        assert row.direction_rate_deg_s == pytest.approx(0.0, abs=1e-9)
        assert row.inclination_rate_deg_s == pytest.approx(0.0, abs=1e-9)
        assert row.plane_rotation_speed_rad_s == pytest.approx(0.0, abs=1e-12)
