"""Measured v2 ROM acceptance, independent of XML stops."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.motion_matching.measured_rom import verify_measured_rom

pytestmark = pytest.mark.unit

BUNDLE = Path(__file__).resolve().parents[3] / Path(
    "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)


@pytest.fixture
def trace():
    with np.load(BUNDLE) as data:
        names = json.loads(str(data["manifest"]))["coordinate_order"]
    return names, np.zeros((3, len(names)))


def shoulders(side, names, q):
    # Synthetic calibrated ISB FK with a forward-raised arm.
    angles = np.zeros((len(q), 3))
    angles[:, 1] = -1.0
    angles[:, 2] = q[:, names.index(side + "SInputZ")]
    return Rotation.from_euler("YXY", angles).as_matrix()


def check(names, q, fk=shoulders):
    verify_measured_rom(names, q, mirrored=True, shoulder_fk=fk)


@pytest.mark.parametrize(
    ("name", "limit"),
    [
        ("LWInputX", 45),
        ("RWInputY", -80),
        ("LEInput", -150),
        ("RScapInputX", -35),
        ("hip_flexion_l", 120),
        ("hip_rotation_r", -40),
    ],
)
def test_inclusive_rom_and_single_frame_excess(trace, name, limit):
    names, q = trace
    q[1, names.index(name)] = np.deg2rad(limit)
    check(names, q)
    q[1, names.index(name)] *= 1.000001
    with pytest.raises(ValueError, match=f"{name}.*frame 1"):
        check(names, q)


def test_regional_split_and_model_sign(trace):
    names, q = trace
    q[2, names.index("lumbar_flexion")] = np.deg2rad(20)
    q[2, names.index("thoracic_flexion")] = np.deg2rad(20 * 49 / 51)
    check(names, q)
    q[2, names.index("thoracic_flexion")] += 1e-4
    with pytest.raises(ValueError, match="thoracic_flexion.*frame 2"):
        check(names, q)
    with pytest.raises(ValueError, match="lumbar_flexion"):
        check(names, -q)


@pytest.mark.parametrize("side", ["L", "R"])
def test_coupled_shoulder(trace, side):
    names, q = trace
    q[1, names.index(side + "SInputZ")] = 1.2
    with pytest.raises(ValueError, match=f"{side}.*frame 1"):
        check(names, q)


def test_fail_closed(trace):
    names, q = trace
    for order, values in [
        (names, q[:0]),
        (names[:-1], q),
        (names, q + np.nan),
        (names + names, np.hstack([q, q])),
        (names[7:], q[:, 7:]),
    ]:
        with pytest.raises(ValueError):
            check(order, values)
    with pytest.raises(ValueError):
        check(names, q, lambda *_: np.zeros((3, 3, 3)))


def test_rejects_bool_wrong_types_and_inf(trace):
    names, q = trace
    with pytest.raises(ValueError):
        verify_measured_rom(names, q, mirrored=1, shoulder_fk=shoulders)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        verify_measured_rom(names, q.astype(bool), mirrored=True, shoulder_fk=shoulders)
    with pytest.raises(ValueError):
        verify_measured_rom(names, q + np.inf, mirrored=True, shoulder_fk=shoulders)
    bad_names = list(names)
    bad_names[0] = 7  # type: ignore[list-item]
    with pytest.raises(ValueError):
        verify_measured_rom(bad_names, q, mirrored=True, shoulder_fk=shoulders)
    with pytest.raises(ValueError):
        verify_measured_rom(names, q, mirrored=True, shoulder_fk=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check(names, q, lambda *_: np.full((3, 3, 3), True))
    with pytest.raises(ValueError):
        check(names, q, lambda *_: np.full((3, 3, 3), np.inf))


def test_never_discard_imaginary_measurements(trace):
    names, q = trace
    with pytest.raises(ValueError):
        check(names, q + 1j)
    with pytest.raises(ValueError):
        check(names, q, lambda *args: shoulders(*args) + 1j)
