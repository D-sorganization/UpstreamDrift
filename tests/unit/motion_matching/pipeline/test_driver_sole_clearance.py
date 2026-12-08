"""#16386: a driver address sole clears the ground by 5-15 mm.

The driver sole was pulled flat onto the ground like an iron's (#12969). A
driver head sits above the ground at address -- the ball is teed -- so the
solve targets a clearance and the receipt enforces the band. Irons keep the
ground-contact target.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.grip_contact import load_coordinate_swing
from src.shared.python.motion_matching.contact_law import GroundPlane
from src.shared.python.motion_matching.pipeline.address_club import (
    assert_driver_sole_clearance,
    club_sole_height_m,
    driver_sole_clearance_band_m,
    driver_sole_clearance_target_m,
)
from src.shared.python.motion_matching.pipeline.constants import (
    ADDRESS_CLUB_SOLE_WEIGHT,
    CLUB_SOLE_GROUND_TOLERANCE_M,
    DRIVER_SOLE_CLEARANCE_MAX_M,
    DRIVER_SOLE_CLEARANCE_MIN_M,
    DRIVER_SOLE_CLEARANCE_TARGET_M,
)

pytestmark = [pytest.mark.unit, pytest.mark.requires_mujoco]

ROOT = Path(__file__).resolve().parents[4]
MODELS = ROOT / "docs/development/full_body_models"
FIXTURES = ROOT / "tests/fixtures/club_face"
EVIDENCE = MODELS / "evidence/ground_support"


def _anthro_kin(club: str):
    pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.full_body_ik import (
        FullBodyMarkerKinematics,
    )
    from src.engines.physics_engines.mujoco.python.overlay_source import (
        MujocoOverlaySource,
    )

    folder = "anthro_driver" if club == "driver" else "anthro_iron"
    receipt = json.loads((EVIDENCE / folder / "receipt.json").read_text())
    spec_path = EVIDENCE / folder / "full_body_spec_hipcal_scaled.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    attachments = {
        label: (entry["body"], tuple(entry["offset_m"]))
        for label, entry in receipt["ik"]["attachments_m"].items()
    }
    adapter = MujocoOverlaySource(spec_path.read_bytes())
    kin = FullBodyMarkerKinematics(adapter, attachments)
    ground_h = float(spec["contact"]["ground"].get("height_m") or 0.0)
    ground = GroundPlane(normal=(0.0, 0.0, 1.0), height_m=ground_h)
    swing = load_coordinate_swing(
        FIXTURES / f"swing_q_{club}.npz",
        FIXTURES / "address_poses.json",
        club,
        spec["coordinate_order"],
    )
    return kin, spec, ground, swing.q[0]


def _solve(kin, q0, ground, clearance_m: float):
    kin._set(q0)
    targets = kin.marker_positions(q0)
    valid: np.ndarray = np.ones(len(targets), dtype=bool)
    return kin.solve_pose(
        targets,
        valid,
        q0,
        ground=ground,
        iterations=80,
        club_sole_weight=ADDRESS_CLUB_SOLE_WEIGHT,
        club_sole_clearance_m=clearance_m,
    )


def test_the_driver_band_is_five_to_fifteen_millimetres() -> None:
    _, spec, _, _ = _anthro_kin("driver")
    assert driver_sole_clearance_band_m(spec) == (
        DRIVER_SOLE_CLEARANCE_MIN_M,
        DRIVER_SOLE_CLEARANCE_MAX_M,
    )
    assert (
        pytest.approx(0.005),
        pytest.approx(0.015),
    ) == (DRIVER_SOLE_CLEARANCE_MIN_M, DRIVER_SOLE_CLEARANCE_MAX_M)
    assert pytest.approx(0.010) == DRIVER_SOLE_CLEARANCE_TARGET_M


def test_the_band_is_the_drivers_only() -> None:
    _, spec, _, _ = _anthro_kin("iron7")
    assert driver_sole_clearance_band_m(spec) is None
    assert driver_sole_clearance_target_m(spec) == 0.0


def test_the_driver_target_is_ten_millimetres() -> None:
    _, spec, _, _ = _anthro_kin("driver")
    assert driver_sole_clearance_target_m(spec) == pytest.approx(0.010)


def test_the_driver_solve_lands_inside_the_clearance_band() -> None:
    kin, spec, ground, q0 = _anthro_kin("driver")
    fit = _solve(kin, q0, ground, DRIVER_SOLE_CLEARANCE_TARGET_M)
    height_m = club_sole_height_m(kin, fit.q, spec, ground)
    assert height_m is not None
    assert DRIVER_SOLE_CLEARANCE_MIN_M <= height_m <= DRIVER_SOLE_CLEARANCE_MAX_M


def test_the_iron_solve_still_rests_on_the_ground() -> None:
    kin, spec, ground, q0 = _anthro_kin("iron7")
    fit = _solve(kin, q0, ground, 0.0)
    height_m = club_sole_height_m(kin, fit.q, spec, ground)
    assert height_m is not None
    assert height_m <= CLUB_SOLE_GROUND_TOLERANCE_M


def test_the_receipt_guard_accepts_an_in_band_driver_pose() -> None:
    kin, spec, ground, q0 = _anthro_kin("driver")
    fit = _solve(kin, q0, ground, DRIVER_SOLE_CLEARANCE_TARGET_M)
    assert_driver_sole_clearance(kin, fit.q, spec, ground)


def test_the_receipt_guard_rejects_a_driver_pose_below_the_band() -> None:
    kin, spec, ground, q0 = _anthro_kin("driver")
    fit = _solve(kin, q0, ground, DRIVER_SOLE_CLEARANCE_TARGET_M)
    raised = GroundPlane(normal=(0.0, 0.0, 1.0), height_m=ground.height_m + 0.02)
    with pytest.raises(ValueError, match=r"5\.0-15\.0 mm"):
        assert_driver_sole_clearance(kin, fit.q, spec, raised)


def test_the_receipt_guard_rejects_a_driver_pose_above_the_band() -> None:
    kin, spec, ground, q0 = _anthro_kin("driver")
    fit = _solve(kin, q0, ground, DRIVER_SOLE_CLEARANCE_TARGET_M)
    dropped = GroundPlane(normal=(0.0, 0.0, 1.0), height_m=ground.height_m - 0.02)
    with pytest.raises(ValueError, match=r"5\.0-15\.0 mm"):
        assert_driver_sole_clearance(kin, fit.q, spec, dropped)


def test_the_receipt_guard_ignores_irons() -> None:
    kin, spec, ground, q0 = _anthro_kin("iron7")
    assert_driver_sole_clearance(kin, q0, spec, ground)


@pytest.mark.parametrize("clearance_m", [-1e-3, float("nan"), float("inf")])
def test_the_solve_rejects_a_bad_clearance(clearance_m: float) -> None:
    from src.shared.python.motion_matching.full_body_ik import SolvePoseOptions

    assert SolvePoseOptions().club_sole_clearance_m == 0.0
    kin, _, ground, q0 = _anthro_kin("driver")
    kin._set(q0)
    targets = kin.marker_positions(q0)
    with pytest.raises(ValueError, match="clearance"):
        kin.solve_pose(
            targets,
            np.ones(len(targets), dtype=bool),
            q0,
            ground=ground,
            club_sole_weight=ADDRESS_CLUB_SOLE_WEIGHT,
            club_sole_clearance_m=clearance_m,
        )
