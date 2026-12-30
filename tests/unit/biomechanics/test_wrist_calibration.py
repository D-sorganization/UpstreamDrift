"""Synthetic calibration fixtures in Z-up world coordinates."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics import wrist_calibration as wc

pytestmark = pytest.mark.unit
X, Y, Z = np.eye(3)
ORIGIN = np.zeros(3)


def frame() -> wc.ForearmWristFrame:
    return wc.build_forearm_wrist_frame(ORIGIN, 0.28 * Y, Z + 0.05 * Y, side="lead")


@pytest.mark.parametrize("side,left", [("lead", "RH"), ("trail", "LH")])
def test_mirror_and_signed_neutral(side: str, left: str) -> None:
    sx = np.diag([-1, 1, 1])
    e, w, t = np.array([[0.15, 0.1, 0.95], [0.18, 0.36, 0.88], [0.04, 0.02, 0.99]])
    rh = wc.build_forearm_wrist_frame(e, w, t, side=side)
    lh = wc.build_forearm_wrist_frame(
        sx @ e, sx @ w, sx @ t, side=side, handedness="LH"
    )
    np.testing.assert_allclose(
        lh.rotation_matrix, sx @ rh.rotation_matrix @ sx, atol=1e-12
    )
    for f in (rh, lh):
        assert f.anatomical_side == ("left" if f.handedness == left else "right")
        r = f.rotation_matrix
        assert not r.flags.writeable and not f.pro_sup_axis.flags.writeable
        assert np.linalg.det(r) == pytest.approx(1, abs=1e-9)
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-9)
        for expected in [(0, 0, 0), (0.45, 0, 0), (0.1, -0.3, 0.2), (-0.2, 0.3, -0.4)]:
            a = wc.decompose_wrist_angles(
                f, r @ Rotation.from_euler("YZX", expected).as_matrix()
            )
            assert (a.pro_sup_rad, a.flex_ext_rad, a.rad_uln_rad) == pytest.approx(
                expected, abs=1e-9
            )
            assert a.gimbal_flagged is False


def test_wrap_and_gimbal() -> None:
    f = frame()
    assert f.forearm_length_m == pytest.approx(0.28)
    np.testing.assert_allclose(f.pro_sup_axis, Y)
    for sign in (-1, 1):
        assert wc.wrap_angle_pi(sign * (math.pi + 0.25)) == pytest.approx(
            sign * (0.25 - math.pi)
        )
    for axis, deg in [("X", 88), ("Z", 90)]:
        a = wc.decompose_wrist_angles(
            f, Rotation.from_euler(axis, deg, degrees=True).as_matrix()
        )
        assert a.gimbal_flagged is True
        assert all(
            abs(v) <= math.pi for v in (a.pro_sup_rad, a.flex_ext_rad, a.rad_uln_rad)
        )


def test_address_projection_and_provenance() -> None:
    f = frame()
    grip = (Y - Z) / math.sqrt(2)
    a = wc.audit_address_grip_clocking(grip, f)
    assert a.inferred_clocking_rad == pytest.approx(math.pi / 2)
    assert a.source == "marker_free_inferred" and not a.is_ground_truth
    assert 0 < a.uncertainty_rad <= math.pi
    assert grip.flags.writeable and not a.observable_grip_axis.flags.writeable
    np.testing.assert_allclose(a.observable_grip_axis, grip)
    with pytest.raises(wc.WristCalibrationError):
        wc.audit_address_grip_clocking(X, f, promote_to_ground_truth=True)
    with pytest.raises(wc.WristCalibrationError):
        wc.audit_address_grip_clocking(X, f, uncertainty_rad=0)
    for bad in (3 * X, Y):
        with pytest.raises(wc.InvalidAxisError):
            wc.audit_address_grip_clocking(bad, f)
    assert wc.audit_address_grip_clocking(
        X, f, source="calibrated_mocap", uncertainty_rad=0, promote_to_ground_truth=True
    ).is_ground_truth


@pytest.mark.parametrize(
    "bad", [True, False, np.bool_(True), math.nan, math.inf, -math.inf, 10**400, 1e200]
)
def test_bad_numbers(bad: object) -> None:
    with pytest.raises(wc.WristCalibrationError):
        wc.wrap_angle_pi(bad)
    with pytest.raises(wc.WristCalibrationError):
        wc.build_forearm_wrist_frame([bad, 0, 0], Y, Z, side="lead")


def test_invalid_geometry() -> None:
    with pytest.raises(wc.DegenerateForearmError):
        wc.build_forearm_wrist_frame(ORIGIN, Y * 1e-6, Z, side="lead")
    with pytest.raises(wc.InvalidAxisError):
        wc.build_forearm_wrist_frame(ORIGIN, Y, 2 * Y, side="lead")
    for hand in ("RIGHT", "left", "", True, None):
        with pytest.raises(wc.InvalidHandednessError):
            wc.build_forearm_wrist_frame(ORIGIN, Y, Z, side="lead", handedness=hand)
    for matrix in (np.diag([-1, 1, 1]), np.full((3, 3), 2)):
        with pytest.raises(wc.WristCalibrationError):
            wc.decompose_wrist_angles(frame(), matrix)
    q: object
    for q in ([0] * 4, [2, 0, 0, 0], [True, 0, 0, 0], np.ones(4, dtype=bool)):
        with pytest.raises(wc.WristCalibrationError):
            wc.quat_to_rotation_matrix(q)
    r = wc.quat_to_rotation_matrix([1, 0, 0, 0])
    assert not r.flags.writeable
    np.testing.assert_allclose(r, np.eye(3))


def test_metadata_ancestor_tracking() -> None:
    d: dict[str, object] = {}
    assert wc.validate_calibration_metadata([d, d]) == 2
    d["self"] = d
    with pytest.raises(wc.CyclicCalibrationError):
        wc.audit_address_grip_clocking(X, frame(), metadata=d)
    deep: object = {}
    for _ in range(20):
        deep = {"k": deep}
    with pytest.raises(wc.CyclicCalibrationError):
        wc.validate_calibration_metadata(deep)
