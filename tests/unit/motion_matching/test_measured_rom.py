"""Measured v2 ROM acceptance, independent of XML stops."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.motion_matching.measured_rom import (
    TRUNK_COUPLING_REL_TOL,
    shoulder_axial_rotation_rad,
    verify_measured_rom,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / Path(
    "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)
V2_SPEC = ROOT / Path(
    "docs/development/full_body_models/full_body_spec_anthro_driver_v2.json"
)


@pytest.fixture
def trace():
    with np.load(BUNDLE) as data:
        names = json.loads(str(data["manifest"]))["coordinate_order"]
    return names, np.zeros((3, len(names)))


def _swing_twist_shoulder(
    side: str, plane_deg: float, elev_deg: float, internal_rot_deg: float
) -> np.ndarray:
    """ISB humerus-in-thorax rotation: plane 0=abd, 90=flex; +rot=internal both sides."""
    s = -1.0 if side == "L" else 1.0
    p, e, r = np.deg2rad([plane_deg, elev_deg, internal_rot_deg])
    swing = (
        Rotation.from_euler("Y", s * p)
        * Rotation.from_euler("X", -s * e)
        * Rotation.from_euler("Y", -s * p)
    )
    return (swing * Rotation.from_euler("Y", s * r)).as_matrix()


def shoulders(side, names, q):
    # Synthetic calibrated ISB FK with a forward-raised arm (plane = 90 deg).
    col = q[:, names.index(side + "SInputZ")]
    return np.stack(
        [
            _swing_twist_shoulder(side, 90.0, np.rad2deg(1.0), np.rad2deg(float(v)))
            for v in col
        ]
    )


def check(names, q, fk=shoulders):
    verify_measured_rom(names, q, mirrored=True, shoulder_fk=fk)


@pytest.mark.parametrize(
    ("name", "limit"),
    [
        ("LWInputX", 20),
        ("RWInputY", -77.85),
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
    # Soft solver residual inside default tolerance passes.
    q[2, names.index("thoracic_flexion")] += 2.5e-4
    check(names, q)
    # Excess beyond TRUNK_COUPLING_REL_TOL fails on the offending frame.
    q[2, names.index("thoracic_flexion")] = (
        np.deg2rad(20 * 49 / 51) + 1.5 * TRUNK_COUPLING_REL_TOL
    )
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


@pytest.mark.parametrize("side", ["L", "R"])
@pytest.mark.parametrize("plane_deg", [0.0, 60.0, 90.0])
@pytest.mark.parametrize("elev_deg", [30.0, 90.0, 143.0])
def test_shoulder_plane_and_side_sign_convention(trace, side, plane_deg, elev_deg):
    names, q = trace
    elev_rad = np.deg2rad(elev_deg)
    max_rot_deg = np.rad2deg(max(0.30, 1.50 - 0.46 * elev_rad))

    def fk_for(rot_deg: float):
        def _fk(query_side, _names, rows):
            twist = rot_deg if query_side == side else 0.0
            mat = _swing_twist_shoulder(query_side, plane_deg, elev_deg, twist)
            return np.repeat(mat[None, :, :], len(rows), axis=0)

        return _fk

    # Untwisted arm and within-limit internal/external rotation pass in every plane.
    check(names, q, fk_for(0.0))
    check(names, q, fk_for(max_rot_deg * 0.8))
    check(names, q, fk_for(-max_rot_deg * 0.8))

    # Left and right internal rotation share the positive sign convention.
    pos_rot = _swing_twist_shoulder(side, plane_deg, elev_deg, 15.0)
    neg_rot = _swing_twist_shoulder(side, plane_deg, elev_deg, -15.0)
    assert shoulder_axial_rotation_rad(side, pos_rot[None])[0] == pytest.approx(
        np.deg2rad(15.0), abs=1e-9
    )
    assert shoulder_axial_rotation_rad(side, neg_rot[None])[0] == pytest.approx(
        np.deg2rad(-15.0), abs=1e-9
    )

    # Excess internal or external rotation rejects on the targeted side.
    with pytest.raises(ValueError, match=f"{side} shoulder.*frame 0"):
        check(names, q, fk_for(max_rot_deg + 5.0))
    with pytest.raises(ValueError, match=f"{side} shoulder.*frame 0"):
        check(names, q, fk_for(-(max_rot_deg + 5.0)))


def test_real_mujoco_coupled_rollout_passes_and_uncoupled_fails():
    mujoco = pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )
    from src.shared.python.motion_matching.full_body_migration import RegionalPrior
    from src.shared.python.motion_matching.full_body_v2_coupling import (
        trunk_coupling_ratios,
    )

    spec = json.loads(V2_SPEC.read_text(encoding="utf-8"))
    names = spec["coordinate_order"]
    ratios = trunk_coupling_ratios(RegionalPrior.from_coupling_law())

    def rollout(doc: dict, steps: int = 80) -> np.ndarray:
        xml, _ = export_full_body_mjcf(json.dumps(doc).encode())
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        for i in range(model.neq):
            if model.eq_type[i] == mujoco.mjtEq.mjEQ_WELD:
                data.eq_active[i] = 0
        for stem, ratio in ratios.items():
            data.qpos[model.joint(f"lumbar_{stem}").qposadr[0]] = 0.05
            data.qpos[model.joint(f"thoracic_{stem}").qposadr[0]] = ratio * 0.05
        mujoco.mj_forward(model, data)
        qadr = [
            int(
                model.jnt_qposadr[
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, c)
                ]
            )
            for c in names
        ]
        dofs = (
            int(model.joint("lumbar_flexion").dofadr[0]),
            int(model.joint("lumbar_lateral_bending").dofadr[0]),
        )
        traj = np.zeros((steps, len(names)))
        for idx in range(steps):
            data.qfrc_applied[dofs[0]], data.qfrc_applied[dofs[1]] = 2.0, 1.0
            mujoco.mj_step(model, data)
            traj[idx] = data.qpos[qadr]
        return traj

    check(names, rollout(spec))
    uncoupled = json.loads(V2_SPEC.read_text(encoding="utf-8"))
    uncoupled["trunk_coupling"]["enabled"] = False
    with pytest.raises(ValueError, match="thoracic_"):
        check(names, rollout(uncoupled))


def test_trunk_coupling_rtol_validation(trace):
    names, q = trace
    for bad in (True, False, np.bool_(True), 0.0, -1e-3, np.nan, np.inf, "1e-3", None):
        with pytest.raises(ValueError):
            verify_measured_rom(
                names, q, mirrored=True, shoulder_fk=shoulders, trunk_coupling_rtol=bad
            )  # type: ignore[arg-type]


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
