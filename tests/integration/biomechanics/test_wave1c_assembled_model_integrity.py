"""Wave 1C (Items 9a/9b/9c) Parameterized Assembled-Model CI Integrity Suite.

Traceability: th_de13fbba393c / th_c2302e12ade2 | panel_ref th_c36e4573bb7a
Issue: #16539 (Parent Epic: #16527)
Failing-first, zero-mock CI gate covering:
  - (9a) 77.6 kg total golfer mass, de Leva (1996) bare-hand inertia tensors,
         and exact 1-club spatial inertia delta.
  - (9b) Right-handed orthonormal world basis (det(R) == +1, R^T R == I),
         upright z_up_rh neutral pose, and upward bilateral scapula elevation.
  - (9c) Clubhead unit/axis manifest normalization (meters, z_up_rh, provenance)
         and canonical driver-head-460cc.xml hold preservation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
    export_full_body_mjcf,
)
from src.shared.python.biomechanics.assembled_model import (
    assemble_golfer_model,
    compute_composite_spatial_inertia_at_origin,
    compute_standalone_club_spatial_inertia_at_origin,
    forward_kinematics_body_pos,
    forward_kinematics_body_rot,
)
from src.shared.python.biomechanics.club_manifest import (
    load_and_normalize_clubhead_manifest,
    normalize_clubhead_manifest,
)
from src.shared.python.body_segment_parameters.de_leva_1996 import table4_row
from src.shared.python.showcase.mjcf_guard import (
    CANONICAL_DRIVER_HEAD_RELPATH,
    HeldAssetMutationError,
    assert_canonical_driver_head_untouched,
)

pytestmark = [pytest.mark.integration, pytest.mark.headless_safe]

REPO_ROOT = Path(__file__).resolve().parents[3]
CANONICAL_DRIVER_PATH = REPO_ROOT / CANONICAL_DRIVER_HEAD_RELPATH
FULL_BODY_MODELS_DIR = REPO_ROOT / "docs" / "development" / "full_body_models"

TARGET_GOLFER_MASS_KG = 77.6
MASS_CLOSURE_TOL_KG = 1e-3
INERTIA_SYM_TOL = 1e-12
HAND_BILATERAL_SYM_TOL = 1e-9
DE_LEVA_HAND_REL_TOL = 1e-2
SPATIAL_DELTA_TOL = 1e-6
ORTHO_TOL = 1e-12
SCAPULA_DELTA_Q = 0.05  # rad (positive = superior elevation)
SCAPULA_MIN_UPWARD_DISP_M = 1e-4
SCAPULA_SYMMETRY_REL_TOL = 1e-4
CANONICAL_GRAVITY_M_S2 = np.array([0.0, 0.0, -9.80665], dtype=np.float64)

# Parameterized across staging/assembled club configurations (never mutating canonical driver)
CLUB_CONFIGS = [
    pytest.param("7iron_staging", id="7iron-staging"),
    pytest.param("3wood_staging", id="3wood-staging"),
    pytest.param("driver_460cc_readonly", id="driver-460cc-readonly"),
]

ANTHRO_SPEC_FILES = [
    pytest.param("full_body_spec_anthro_driver.json", id="anthro-driver"),
    pytest.param("full_body_spec_anthro_iron7.json", id="anthro-iron7"),
]


def _assert_finite_float64(arr: np.ndarray, label: str) -> np.ndarray:
    assert arr.dtype != np.bool_, f"{label}: boolean dtype forbidden"
    arr_f64 = np.asarray(arr, dtype=np.float64)
    assert np.all(np.isfinite(arr_f64)), f"{label}: non-finite values detected"
    return arr_f64


@pytest.mark.parametrize("club_id", CLUB_CONFIGS)
def test_wave1c_assembled_model_integrity_9a_9b_9c(club_id: str) -> None:
    """Single parameterized assembled-model CI gate for Wave 1C Items 9a, 9b, 9c."""
    # ------------------------------------------------------------------
    # Pre-check (9c Hold): Snapshot canonical driver-head-460cc.xml hash
    # ------------------------------------------------------------------
    assert CANONICAL_DRIVER_PATH.is_file(), (
        f"Canonical driver asset missing: {CANONICAL_DRIVER_PATH}"
    )
    driver_sha_before = hashlib.sha256(CANONICAL_DRIVER_PATH.read_bytes()).hexdigest()
    assert_canonical_driver_head_untouched(CANONICAL_DRIVER_PATH)

    # ------------------------------------------------------------------
    # Assemble bare-hand golfer and club-attached golfer (zero-mock)
    # ------------------------------------------------------------------
    bare_model = assemble_golfer_model(club_id=None)
    attached_model = assemble_golfer_model(club_id=club_id)
    q0_bare = bare_model.neutral_qpos()
    q0_attached = attached_model.neutral_qpos()

    # ==================================================================
    # (9a) Mass & Inertia Integrity
    # ==================================================================
    # 1. Total assembled golfer mass == 77.6 kg (INV-9A-01)
    total_golfer_mass = float(bare_model.total_mass_kg())
    assert total_golfer_mass == pytest.approx(
        TARGET_GOLFER_MASS_KG, abs=MASS_CLOSURE_TOL_KG
    ), f"Golfer mass {total_golfer_mass:.6f} kg != {TARGET_GOLFER_MASS_KG} kg"

    # 2. Bare-hand de Leva (1996) inertia tensors: symmetric, SPD, triangle inequality,
    #    de Leva Table 4 male hand parity, and bilateral symmetry (INV-9A-02)
    hand_row = table4_row("hand_wjc_met3", "male")
    expected_hand_mass = TARGET_GOLFER_MASS_KG * hand_row.mass_fraction
    expected_hand_eigs = np.sort(
        np.array(
            [
                expected_hand_mass * (rg * hand_row.length_m) ** 2
                for rg in hand_row.radii
            ],
            dtype=np.float64,
        )
    )
    hand_tensors: dict[str, np.ndarray] = {}
    for side in ("left_hand", "right_hand"):
        hand_mass = float(bare_model.body_mass_kg(side))
        assert hand_mass == pytest.approx(
            expected_hand_mass, rel=DE_LEVA_HAND_REL_TOL
        ), f"{side}: mass {hand_mass:.6f} kg != de Leva {expected_hand_mass:.6f} kg"

        inertia_hand = _assert_finite_float64(
            bare_model.body_local_inertia_tensor(side), f"{side}_inertia"
        )
        assert inertia_hand.shape == (3, 3)
        assert (
            np.linalg.norm(inertia_hand - inertia_hand.T, ord="fro") <= INERTIA_SYM_TOL
        )

        eigvals = np.sort(
            np.linalg.eigvalsh(inertia_hand)
        )  # lambda_3 <= lambda_2 <= lambda_1
        assert eigvals[0] > 0.0, f"{side}: inertia not positive-definite ({eigvals})"
        assert (eigvals[0] + eigvals[1]) > eigvals[2], (
            f"{side}: triangle inequality violated ({eigvals})"
        )
        np.testing.assert_allclose(
            eigvals,
            expected_hand_eigs,
            rtol=DE_LEVA_HAND_REL_TOL,
            atol=0.0,
            err_msg=f"{side}: principal moments diverge from de Leva (1996) Table 4",
        )
        hand_tensors[side] = inertia_hand

    # Bilateral bare-hand inertia symmetry
    assert (
        np.linalg.norm(
            hand_tensors["left_hand"] - hand_tensors["right_hand"], ord="fro"
        )
        <= HAND_BILATERAL_SYM_TOL
    ), "Left/right bare-hand inertia tensors are asymmetric"

    # 3. Club spatial inertia delta == exactly 1 club (INV-9A-03)
    origin_world = np.zeros(3, dtype=np.float64)
    i6_bare = _assert_finite_float64(
        compute_composite_spatial_inertia_at_origin(bare_model, q0_bare, origin_world),
        "I6_bare",
    )
    i6_attached = _assert_finite_float64(
        compute_composite_spatial_inertia_at_origin(
            attached_model, q0_attached, origin_world
        ),
        "I6_attached",
    )
    i6_club_ref = _assert_finite_float64(
        compute_standalone_club_spatial_inertia_at_origin(
            attached_model, club_id, q0_attached, origin_world
        ),
        "I6_club_ref",
    )

    i6_delta = i6_attached - i6_bare
    assert i6_delta.shape == (6, 6)
    mass_delta = float(i6_delta[3, 3])
    club_mass = float(i6_club_ref[3, 3])
    assert club_mass > 0.0, f"{club_id}: club mass must be positive"
    assert mass_delta == pytest.approx(club_mass, abs=SPATIAL_DELTA_TOL), (
        f"Club mass delta {mass_delta:.6f} kg != 1x club mass {club_mass:.6f} kg"
    )
    max_spatial_err = float(np.max(np.abs(i6_delta - i6_club_ref)))
    assert max_spatial_err <= SPATIAL_DELTA_TOL, (
        f"6x6 spatial inertia delta mismatch (max err={max_spatial_err:.3e}); "
        "check double-counting/missing club"
    )

    # ==================================================================
    # (9b) Right-Handed World Basis & Upward Bilateral Scapula Elevation
    # ==================================================================
    # 0. Canonical gravity & upright z_up_rh neutral pose
    gravity = _assert_finite_float64(attached_model.gravity_m_s2(), "gravity")
    np.testing.assert_allclose(gravity, CANONICAL_GRAVITY_M_S2, atol=1e-12, rtol=0.0)

    z_head = float(forward_kinematics_body_pos(bare_model, q0_bare, "head")[2])
    z_thorax = float(forward_kinematics_body_pos(bare_model, q0_bare, "thorax")[2])
    z_pelvis = float(forward_kinematics_body_pos(bare_model, q0_bare, "pelvis")[2])
    z_left_foot = float(
        forward_kinematics_body_pos(bare_model, q0_bare, "left_foot")[2]
    )
    z_right_foot = float(
        forward_kinematics_body_pos(bare_model, q0_bare, "right_foot")[2]
    )
    assert z_head > z_thorax > z_pelvis > max(z_left_foot, z_right_foot) >= 0.0, (
        "Golfer neutral pose must be upright in z_up_rh: "
        f"head={z_head}, thorax={z_thorax}, pelvis={z_pelvis}, "
        f"feet=({z_left_foot}, {z_right_foot})"
    )

    # 1. Right-handed orthonormal world & body frames: R^T R == I, det(R) == +1 (INV-9B-01)
    for body_name in attached_model.all_body_names():
        rot = _assert_finite_float64(
            forward_kinematics_body_rot(attached_model, q0_attached, body_name),
            f"R_{body_name}",
        )
        assert rot.shape == (3, 3)
        ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
        det_val = float(np.linalg.det(rot))
        assert ortho_err <= ORTHO_TOL, (
            f"{body_name}: non-orthonormal R (err={ortho_err})"
        )
        assert abs(det_val - 1.0) <= ORTHO_TOL, (
            f"{body_name}: left-handed or scaled basis (det={det_val})"
        )

    # 2. Upward bilateral scapula elevation (+q => +Z superior displacement, INV-9B-02)
    dz_by_side: dict[str, float] = {}
    for side in ("left", "right"):
        dof_name = f"{side}_scapula_elevation"
        body_name = f"{side}_scapula"
        p0 = _assert_finite_float64(
            forward_kinematics_body_pos(bare_model, q0_bare, body_name),
            f"{body_name}_pos_0",
        )
        q_elev = bare_model.with_dof_delta(q0_bare, dof_name, +SCAPULA_DELTA_Q)
        p1 = _assert_finite_float64(
            forward_kinematics_body_pos(bare_model, q_elev, body_name),
            f"{body_name}_pos_1",
        )
        dz = float(p1[2] - p0[2])
        assert dz >= SCAPULA_MIN_UPWARD_DISP_M, (
            f"{dof_name}: positive elevation must move superiorly (+Z), got dz={dz:.6f} m"
        )
        dz_by_side[side] = dz

    rel_sym_err = abs(dz_by_side["left"] - dz_by_side["right"]) / max(
        abs(dz_by_side["left"]), abs(dz_by_side["right"])
    )
    assert rel_sym_err <= SCAPULA_SYMMETRY_REL_TOL, (
        f"Bilateral scapula elevation asymmetry: L={dz_by_side['left']:.6f} m, "
        f"R={dz_by_side['right']:.6f} m (rel err={rel_sym_err:.3e})"
    )

    # ==================================================================
    # (9c) Clubhead Unit/Axis Manifest Normalization & Driver Hold Guard
    # ==================================================================
    manifest: dict[str, Any] = load_and_normalize_clubhead_manifest(club_id)
    assert manifest["length_unit"] == "m"
    assert manifest["frame_id"] == "z_up_rh"
    assert manifest["up_axis"] == "+Z"
    assert manifest["target_axis"] in {"+X", "+Y"}
    assert "provenance" in manifest and manifest["provenance"]["source_unit"] in {
        "m",
        "cm",
        "mm",
        "in",
    }
    scale_to_m = float(manifest["provenance"]["scale_to_meters"])
    assert np.isfinite(scale_to_m) and scale_to_m > 0.0

    r_axis = _assert_finite_float64(
        np.asarray(manifest["axis_transform_R"], dtype=np.float64),
        f"{club_id}_axis_transform_R",
    )
    assert r_axis.shape == (3, 3)
    assert np.max(np.abs(r_axis.T @ r_axis - np.eye(3))) <= ORTHO_TOL
    assert abs(float(np.linalg.det(r_axis)) - 1.0) <= ORTHO_TOL

    # Physical SI bounding-box plausibility (catches unscaled mm/cm/in)
    bbox_max_extent_m = float(manifest["normalized_bbox_max_extent_m"])
    assert 0.050 <= bbox_max_extent_m <= 0.160, (
        f"{club_id}: normalized clubhead extent {bbox_max_extent_m:.4f} m "
        "outside [0.05, 0.16] m"
    )

    # Post-check (9c Hold): Canonical driver-head-460cc.xml byte-identical & untouched
    driver_sha_after = hashlib.sha256(CANONICAL_DRIVER_PATH.read_bytes()).hexdigest()
    assert driver_sha_after == driver_sha_before, (
        "HOLD VIOLATION: canonical driver-head-460cc.xml was mutated during test execution"
    )
    assert_canonical_driver_head_untouched(CANONICAL_DRIVER_PATH)


def test_hold_guard_fails_closed_on_driver_head_mutation(tmp_path: Path) -> None:
    """INV-9C-03: Any byte drift or missing canonical driver XML fails closed."""
    mutated = tmp_path / "driver-head-460cc.xml"
    mutated.write_bytes(CANONICAL_DRIVER_PATH.read_bytes() + b"\n<!-- mutated -->\n")
    with pytest.raises(HeldAssetMutationError, match="HELD_DRIVER_HEAD"):
        assert_canonical_driver_head_untouched(mutated)

    missing = tmp_path / "missing-driver.xml"
    with pytest.raises(HeldAssetMutationError, match="HELD_DRIVER_HEAD"):
        assert_canonical_driver_head_untouched(missing)


@pytest.mark.parametrize(
    "missing_field",
    [
        "length_unit",
        "frame_id",
        "up_axis",
        "target_axis",
        "scale_to_meters",
        "axis_transform_R",
    ],
)
def test_manifest_normalizer_fails_closed_on_missing_field(missing_field: str) -> None:
    """INV-9C-01/02: Missing manifest fields fail closed; never infer units."""
    raw: dict[str, Any] = {
        "length_unit": "mm",
        "frame_id": "y_up_rh",
        "up_axis": "+Y",
        "target_axis": "+X",
        "scale_to_meters": 1e-3,
        "axis_transform_R": [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ],
    }
    raw.pop(missing_field)
    with pytest.raises(ValueError, match=missing_field):
        normalize_clubhead_manifest(raw)


def test_manifest_normalizer_rejects_reflection_and_bad_scalars() -> None:
    """INV-9C-01/02: Reject det(R)==-1 reflections, bool/NaN/Inf scales, unknown units."""
    base: dict[str, Any] = {
        "length_unit": "m",
        "frame_id": "z_up_rh",
        "up_axis": "+Z",
        "target_axis": "+X",
        "scale_to_meters": 1.0,
        "axis_transform_R": np.eye(3).tolist(),
    }

    reflected = {**base, "axis_transform_R": np.diag([1.0, -1.0, 1.0]).tolist()}
    with pytest.raises(ValueError, match="det"):
        normalize_clubhead_manifest(reflected)

    bool_scale = {**base, "scale_to_meters": True}
    with pytest.raises(ValueError, match="bool|scale"):
        normalize_clubhead_manifest(bool_scale)

    nan_scale = {**base, "scale_to_meters": float("nan")}
    with pytest.raises(ValueError, match="finite|scale"):
        normalize_clubhead_manifest(nan_scale)

    bad_unit = {**base, "length_unit": "furlongs"}
    with pytest.raises(ValueError, match="length_unit"):
        normalize_clubhead_manifest(bad_unit)


def test_assembled_model_rejects_bool_and_non_finite_inputs() -> None:
    """DbC precondition: reject bool, NaN, and Inf inputs with zero silent coercion."""
    bare = assemble_golfer_model(club_id=None)
    q0 = bare.neutral_qpos()
    origin = np.zeros(3, dtype=np.float64)

    q_bool: Any = np.zeros(q0.shape, dtype=np.bool_)
    with pytest.raises((TypeError, ValueError)):
        compute_composite_spatial_inertia_at_origin(bare, q_bool, origin)

    q_nan = q0.copy()
    q_nan[0] = np.nan
    with pytest.raises(ValueError):
        forward_kinematics_body_pos(bare, q_nan, "left_scapula")

    with pytest.raises(ValueError):
        compute_composite_spatial_inertia_at_origin(
            bare, q0, np.array([0.0, np.inf, 0.0], dtype=np.float64)
        )


@pytest.mark.parametrize("club_id", CLUB_CONFIGS)
def test_club_spatial_inertia_delta_holds_at_articulated_pose_and_offset_origin(
    club_id: str,
) -> None:
    """INV-9A-03: 1-club 6x6 Featherstone delta holds off-origin at non-zero pose."""
    bare = assemble_golfer_model(club_id=None)
    attached = assemble_golfer_model(club_id=club_id)
    q_bare = bare.neutral_qpos()
    q_att = attached.neutral_qpos()
    for dof_name, angle in (
        ("left_scapula_elevation", 0.12),
        ("left_shoulder_flexion", 0.45),
        ("left_elbow_flexion", -0.35),
        ("left_wrist_flexion", 0.20),
        ("thorax_twist", -0.30),
    ):
        q_bare = bare.with_dof_delta(q_bare, dof_name, angle)
        q_att = attached.with_dof_delta(q_att, dof_name, angle)

    offset_origin = np.array([0.35, -0.25, 0.50], dtype=np.float64)
    i6_bare = compute_composite_spatial_inertia_at_origin(bare, q_bare, offset_origin)
    i6_att = compute_composite_spatial_inertia_at_origin(attached, q_att, offset_origin)
    i6_club = compute_standalone_club_spatial_inertia_at_origin(
        attached, club_id, q_att, offset_origin
    )
    assert np.max(np.abs((i6_att - i6_bare) - i6_club)) <= SPATIAL_DELTA_TOL
    assert np.max(np.abs(i6_club - i6_club.T)) <= INERTIA_SYM_TOL


@pytest.mark.parametrize("spec_filename", ANTHRO_SPEC_FILES)
def test_full_body_anthro_specs_preserve_so3_basis_and_upward_scapula(
    spec_filename: str,
) -> None:
    """Cross-check committed anthropometric full-body specs in live MuJoCo (9b)."""
    mj = pytest.importorskip("mujoco")
    spec_path = FULL_BODY_MODELS_DIR / spec_filename
    assert spec_path.is_file(), f"Missing anthropometric spec: {spec_path}"
    raw_bytes = spec_path.read_bytes()
    spec = json.loads(raw_bytes)
    xml, _ = export_full_body_mjcf(
        raw_bytes, club_hand_partition=bool(spec.get("club"))
    )
    mj_model = mj.MjModel.from_xml_string(xml)
    mj_data = mj.MjData(mj_model)
    mj.mj_kinematics(mj_model, mj_data)

    for bid in range(mj_model.nbody):
        rot = np.asarray(mj_data.xmat[bid], dtype=np.float64).reshape(3, 3)
        assert float(np.max(np.abs(rot.T @ rot - np.eye(3)))) <= ORTHO_TOL
        assert abs(float(np.linalg.det(rot)) - 1.0) <= ORTHO_TOL

    dz_by_side: dict[str, float] = {}
    for side, coord in (("left", "LScapInputX"), ("right", "RScapInputX")):
        jid = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_JOINT, coord)
        assert jid >= 0, f"Missing scapula joint {coord} in {spec_filename}"
        bid = int(mj_model.jnt_bodyid[jid])
        mj_data.qpos[:] = 0.0
        mj.mj_kinematics(mj_model, mj_data)
        c0 = mj_data.xipos[bid].copy()
        mj_data.qpos[int(mj_model.jnt_qposadr[jid])] = SCAPULA_DELTA_Q
        mj.mj_kinematics(mj_model, mj_data)
        c1 = mj_data.xipos[bid].copy()
        dz = float(c1[2] - c0[2])
        assert dz >= SCAPULA_MIN_UPWARD_DISP_M, (
            f"{spec_filename}/{coord}: expected +Z scapula elevation, got dz={dz:.6f} m"
        )
        dz_by_side[side] = dz

    rel_sym = abs(dz_by_side["left"] - dz_by_side["right"]) / max(
        abs(dz_by_side["left"]), abs(dz_by_side["right"])
    )
    assert rel_sym <= SCAPULA_SYMMETRY_REL_TOL
