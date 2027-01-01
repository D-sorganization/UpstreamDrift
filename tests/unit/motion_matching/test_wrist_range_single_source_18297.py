"""One wrist range table: the matcher's box comes from the audit's limits (#18297).

Synthetic poses only. Each test poses the model in its own wrist coordinates and
reads anatomical angles back through the existing read-outs, so a sign, sequence
or zero error shows up as a wrong angle and is never absorbed by a limit.
"""

from __future__ import annotations

import itertools
import json
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.anatomical_angles import full_body_v1 as fb
from src.shared.python.anatomical_angles import wrist_rom
from src.shared.python.motion_matching.execution import hand_anatomy_zero as haz
from src.shared.python.motion_matching.execution import skinned_hand_wrists as shw
from src.shared.python.motion_matching.range_of_motion import HUMAN_RANGES_DEG

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
SIDES = ("L", "R")
ROLES = {"L": "lead", "R": "trail"}  # the spec is right-handed


@cache
def _model() -> tuple[Any, dict[str, np.ndarray]]:
    """The compiled committed spec and its body rotations at zero."""
    pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.full_body_ik import (
        FullBodyMarkerKinematics,
    )
    from src.engines.physics_engines.mujoco.python.full_body_model import (
        NativeMujocoFullBodyModel,
    )

    raw = SPEC.read_bytes()
    markers = {
        label: (a["body"], a["offset_m"])
        for label, a in json.loads(raw)["marker_attachments"].items()
        if a.get("offset_m") is not None and np.isfinite(a["offset_m"]).all()
    }
    kinematics = FullBodyMarkerKinematics(NativeMujocoFullBodyModel(raw), markers)
    return kinematics, _rotations(kinematics, {})


def _rotations(kinematics: Any, q_deg: dict[str, float]) -> dict[str, np.ndarray]:
    """World rotation of every body, by short name, at ``q_deg``."""
    adapter = kinematics.adapter
    q = np.radians([q_deg.get(name, 0.0) for name in adapter.coordinate_order])
    poses = kinematics.body_poses(q, list(adapter.body_frames))
    return {name.rsplit("/", 1)[-1]: r for name, (r, _) in poses.items()}


def _read_deg(side: str, x_deg: float, y_deg: float) -> np.ndarray:
    """Flexion, radial deviation and axial turn of the posed model, degrees."""
    kinematics, neutral = _model()
    calibration = fb.calibrate_neutral(
        side, neutral, pelvis_rotation=neutral["LowerTorso"]
    )
    posed = _rotations(kinematics, {f"{side}WInputX": x_deg, f"{side}WInputY": y_deg})
    wrist = fb.full_body_v1_wrist_forearm(
        calibration, {k: v[None] for k, v in posed.items()}, receipt_path="synthetic"
    ).wrist
    return np.array(
        [
            wrist.flexion_deg[0],
            -wrist.ulnar_deviation_deg[0],
            np.degrees(wrist.axial_rotation_rad[0]),
        ]
    )


def _box(side: str) -> tuple[tuple[float, float], tuple[float, float]]:
    return HUMAN_RANGES_DEG[f"{side}WInputX"], HUMAN_RANGES_DEG[f"{side}WInputY"]


def _rom(reads: np.ndarray) -> wrist_rom.WristRom:
    """``evaluate_rom`` of read-outs, with a neutral forearm."""
    angles = np.radians(np.atleast_2d(reads))
    return wrist_rom.evaluate_rom(np.column_stack([angles[:, :2], 0 * angles[:, 0]]))


# --- step 1: signs and coupling ----------------------------------------------


@pytest.mark.parametrize("side", SIDES)
def test_ten_degrees_of_one_coordinate_is_one_anatomical_bend(side: str) -> None:
    """Both hands: +X is radial deviation, +Y is extension; neither leaks."""
    np.testing.assert_allclose(_read_deg(side, 10.0, 0.0), [0, 10, 0], atol=1e-6)
    np.testing.assert_allclose(_read_deg(side, 0.0, 10.0), [-10, 0, 0], atol=1e-6)


def _seated_deg(document: dict[str, Any]) -> dict[str, np.ndarray]:
    """Per side: the drawn hand's angles at zero, +10 deg X and +10 deg Y."""
    order = list(document["coordinate_order"])
    q = np.zeros((3, len(order)))
    for side in SIDES:
        q[1, order.index(f"{side}WInputX")] = np.radians(10.0)
        q[2, order.index(f"{side}WInputY")] = np.radians(10.0)
    read = haz.seated_wrist_angles_rad(document, q)
    return {
        side: np.degrees(read[role]) * [1.0, -1.0, 1.0] for side, role in ROLES.items()
    }


def test_the_mapping_holds_on_the_hand_anatomy_zero_and_not_on_the_cuff_zero() -> None:
    """The bounds belong to the #18437 zero; another zero is an error to see."""
    skinned = shw.apply_skinned_hand_wrists(json.loads(SPEC.read_text("utf-8")))
    anatomical = _seated_deg(haz.zero_wrists_on_hand_anatomy(skinned))
    cuffed = _seated_deg(shw.align_wrist_zero_to_forearm_cuffs(skinned))
    for side in SIDES:
        expected = [[0, 0, 0], [0, 10, 0], [-10, 0, 0]]
        np.testing.assert_allclose(anatomical[side], expected, atol=1e-6)
        assert np.abs(cuffed[side][0]).max() > 30.0


# --- step 2: the box against the audit ----------------------------------------


@pytest.mark.parametrize("side", SIDES)
def test_no_corner_of_the_matcher_box_leaves_an_audited_axis(side: str) -> None:
    reads = np.array([_read_deg(side, x, y) for x, y in itertools.product(*_box(side))])
    np.testing.assert_array_equal(_rom(reads).axis_excess_deg, 0.0)


@pytest.mark.parametrize("side", SIDES)
def test_the_box_is_as_wide_as_its_corners_allow(side: str) -> None:
    """Deviation reaches the audit's own bounds; flexion to 0.02 deg at the corner."""
    (ulnar, radial), (flexed, extended) = _box(side)
    (flex_lo, flex_hi), deviation = wrist_rom.HARD_LIMITS_DEG[:2]
    assert (ulnar, radial) == deviation
    assert _read_deg(side, ulnar, flexed)[0] == pytest.approx(flex_hi, abs=0.02)
    assert _read_deg(side, ulnar, extended)[0] == pytest.approx(flex_lo, abs=0.02)


# --- step 3: one source --------------------------------------------------------


def test_a_changed_limit_moves_the_box_through_the_mapping() -> None:
    box = wrist_rom.matcher_box_deg(((-50.0, 60.0), (-1e-6, 1e-6)))
    assert box.flexion_extension == pytest.approx((-60.0, 50.0), abs=0.011)
    assert box.deviation == (-1e-6, 1e-6)


@pytest.mark.parametrize(
    "limits",
    [
        ((-70.0, 80.0),),
        ((70.0, 80.0), (-35.0, 20.0)),
        ((-70.0, 90.0), (-35.0, 20.0)),
        ((-70.0, 80.0), (-35.0, np.nan)),
    ],
)
def test_bad_limits_are_refused(limits: Any) -> None:
    with pytest.raises(ValueError, match="flexion and deviation"):
        wrist_rom.matcher_box_deg(limits)


# --- step 4: what a box cannot say --------------------------------------------


@pytest.mark.parametrize("side", SIDES)
def test_the_coupled_envelope_still_flags_what_the_box_admits(side: str) -> None:
    """Ulnar with extension and radial with flexion pass the box, not the ellipse."""
    reads = np.array([_read_deg(side, x, y) for x, y in itertools.product(*_box(side))])
    result = _rom(reads)
    flagged = [False, True, True, False]  # (ulnar, flexed) ... (radial, extended)
    np.testing.assert_array_equal(result.q > 1.0, flagged)
    np.testing.assert_array_equal(result.violated, flagged)
