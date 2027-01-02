"""HRG-HX1 (#13757) selected grip and neutral prior regressions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.motion_matching import grip_fit
from src.shared.python.motion_matching.grip_contract import (
    HandAngles,
    hand_to_euler,
    neutral_euler_deg,
    trail_grip_euler,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "docs" / "development" / "full_body_models"
BASE = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
RANGES = [(-90.0, 90.0), (-40.0, 25.0), (-70.0, 70.0)]
NEUTRAL_ENVELOPE_TOL_DEG = 3.0


def _geodesic_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    """Return the shortest angular distance between rotations."""
    rel = rot_a.T @ rot_b
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(rel).as_rotvec())))


@pytest.mark.parametrize("side", ["L", "R"])
@pytest.mark.parametrize(
    "spec_name",
    ["full_body_spec_anthro_driver.json", "full_body_spec_anthro_iron7.json"],
)
def test_committed_grip_matches_owner_selection(spec_name: str, side: str) -> None:
    """Both hands must be within three degrees of the selected grip."""
    lead = hand_to_euler(HandAngles(alpha_deg=15.0, psi_deg=40.0, gamma_deg=0.0))
    target = lead if side == "L" else trail_grip_euler(lead, trail_alpha_deg=15.0)
    doc = json.loads((MODELS / spec_name).read_text(encoding="utf-8"))
    actual = grip_fit.grip_rotation(doc["subject"]["grip_rotation_deg"][side])
    error = _geodesic_angle_deg(actual, grip_fit.grip_rotation(target))
    assert error <= NEUTRAL_ENVELOPE_TOL_DEG


@pytest.mark.parametrize("side", ["L", "R"])
def test_regularized_fit_stays_within_three_degree_neutral_envelope_for_both_hands(
    side: str,
) -> None:
    """Positive neutral_prior_weight_deg2 keeps fitted grip within 3 deg of neutral."""
    rng = np.random.default_rng(13758)
    wrist_rad = rng.uniform(-0.25, 0.25, size=(24, 3))
    target_euler = neutral_euler_deg(side)
    target_rot = grip_fit.grip_rotation(target_euler)
    relative = grip_fit.wrist_rotation(wrist_rad, BASE) @ target_rot.T

    fit = grip_fit.fit_grip_rotation(
        relative,
        BASE,
        RANGES,
        grid_step_deg=30.0,
        neutral_prior_weight_deg2=1e-3,
        side=side,
    )
    assert fit.neutral_deviation_after_deg <= NEUTRAL_ENVELOPE_TOL_DEG
    fitted_rot = grip_fit.grip_rotation(fit.rotation_deg)
    assert _geodesic_angle_deg(fitted_rot, target_rot) <= NEUTRAL_ENVELOPE_TOL_DEG


@pytest.mark.parametrize("side", ["L", "R"])
def test_synthetic_wrist_receipt(side: str) -> None:
    """Reproduce the fixed-hand ROM audit without loading a capture."""
    from src.shared.python.motion_matching.execution.grip_rotation import (
        apply_grip_rotation,
    )

    evidence = MODELS / "evidence" / "grip_roll"
    receipt = json.loads((evidence / "iron7_synthetic_rom.json").read_text("utf-8"))
    expected = receipt["sides"][side]
    doc = json.loads((MODELS / "full_body_spec_anthro_iron7.json").read_text("utf-8"))
    old, changed = apply_grip_rotation(doc, {side: expected["previous_grip_deg"]})
    assert changed

    def joint(spec: dict) -> dict:
        """Find the wrist by coordinate, independent of body labels."""
        return next(
            j
            for j in spec["joints"]
            if any(p.get("coordinate") == side + "WInputX" for p in j["primitives"])
        )

    base = np.array(joint(old)["parent_to_base"])[:3, :3]
    followers = [np.array(joint(d)["child_to_follower"])[:3, :3] for d in (old, doc)]
    t = np.linspace(0, 2 * np.pi, 101)
    angles = np.column_stack((45 * np.sin(t), 20 * np.sin(2 * t), 35 * np.sin(3 * t)))
    refit = grip_fit.refit_wrist_zero(np.deg2rad(angles), base, *followers)
    limits = [
        doc["coordinate_ranges_deg"][side + name]
        for name in ("FInput", "WInputX", "WInputY")
    ]
    assert limits == expected["ranges_deg"]
    for label, values in (("before", angles), ("after", np.degrees(refit))):
        excess = grip_fit.excess_deg(values, limits)
        assert (
            int((excess > 0).any(axis=1).sum()) == expected[label]["violating_frames"]
        )
        assert excess.max(axis=0).round(4).tolist() == expected[label]["max_excess_deg"]
