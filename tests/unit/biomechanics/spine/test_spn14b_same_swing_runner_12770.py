from __future__ import annotations

import math

import numpy as np
import pytest

import src.biomechanics.spine.spn14b_same_swing_runner as r

pytestmark = pytest.mark.unit


def _check(cond: bool) -> None:
    if not cond:
        raise AssertionError


def _arm(
    aid: str,
    dof: int,
    sha: str = "a1" * 32,
    tr: float = 0.0,
    yaw: float = 0.0,
    res: float = 0.02,
) -> r.SameSwingArmTrace:
    t, ax = np.linspace(0.0, 0.5, 6), np.broadcast_to(np.eye(3), (5, 3, 3)).copy()
    if yaw != 0.0:
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        ax[4] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    u, wr = np.zeros((6, 5, 3)), np.zeros((6, 5, 6))
    if tr != 0.0:
        u[:, 4, 0] = tr
    wr[:, :, 2] = -1200.0
    return r.SameSwingArmTrace(aid, dof, sha, t, ax, u, wr, res)


def test_tv01_osim_to_ud_bushing_frame_and_power_invariance() -> None:
    ko = np.diag([1000.0, 2000.0, 3000.0, 100.0, 200.0, 300.0])
    ko[0, 5] = ko[5, 0] = 50.0
    do = np.array([0.002, 0.001, -0.003, 0.01, -0.02, 0.1])
    vo = np.array([0.05, -0.02, 0.04, 0.2, -0.1, 0.3])
    wo = ko @ do
    ku = r.transform_osim_bushing_stiffness_to_z_up(ko)
    du, vu = r.transform_osim_disp6_to_z_up(do), r.transform_osim_disp6_to_z_up(vo)
    wu = r.transform_osim_spatial_vec_to_z_up_wrench(np.concatenate([wo[3:], wo[:3]]))
    _check(np.allclose(np.diag(ku), [1000, 3000, 2000, 100, 300, 200], atol=1e-12))
    _check(
        math.isclose(ku[0, 4], -50.0, abs_tol=1e-12)
        and math.isclose(ku[4, 0], -50.0, abs_tol=1e-12)
    )
    _check(float(np.max(np.abs(wu - (ku @ du)))) <= 1e-11)
    _check(abs(float(vu @ wu) - float(vo @ wo)) <= 1e-11)
    _check(abs(0.5 * float(du @ (ku @ du)) - 0.5 * float(do @ wo)) <= 1e-11)


def test_tv02_passive_bushing_vs_stop_wrench_separation() -> None:
    ku = np.diag([1.2e5, 1.2e5, 8.5e5, 180.0, 220.0, 160.0])
    cu = np.diag([120.0, 120.0, 400.0, 1.5, 1.5, 1.5])
    du = np.array([1.5e-3, 0.0, -0.8e-3, 0.0, -0.12, 0.0])
    wp = np.array([180.0, 0.0, -680.0, 0.0, -35.0, 0.0])
    res = r.decompose_passive_level_wrench(ku, cu, du, np.zeros(6), wp)
    _check(
        res.stop_contaminated
        and np.allclose(res.bushing_wrench_6, [180, 0, -680, 0, -26.4, 0], atol=1e-11)
    )
    _check(
        np.allclose(res.stop_wrench_6, [0, 0, 0, 0, -8.6, 0], atol=1e-11)
        and abs(res.stop_torque_share - (8.6 / 35.0)) <= 1e-12
    )


def test_tv03_same_swing_cohort_admission_and_structural_gates() -> None:
    a, b = _arm("bruno_2015_3dof", 3), _arm("senteler_2016_3dof", 3)
    c = _arm("senteler_2016_30dof", 6, tr=2.1e-3)
    v = r.validate_same_swing_arm_cohort(a, b, c, owner_assets_verified=True)
    _check(v.cohort_qualified and v.disqualification_reasons == ())
    _check(abs(v.max_axis_misalignment_deg) <= 1e-12 and len(r.LUMBAR_LEVELS) == 5)
    with pytest.raises(r.SameSwingSyncError):
        r.validate_same_swing_arm_cohort(
            a, _arm("senteler_2016_3dof", 3, sha="b2" * 32), c
        )
    with pytest.raises(r.TranslationalLockError):
        r.validate_same_swing_arm_cohort(a, _arm("senteler_2016_3dof", 3, tr=1e-5), c)
    with pytest.raises(r.AxisAlignmentContractError):
        r.validate_same_swing_arm_cohort(a, b, _arm("senteler_2016_30dof", 6, yaw=1.25))


def test_tv04_reserve_share_unqualified_and_headless_guard() -> None:
    a, b = _arm("bruno_2015_3dof", 3, res=0.08), _arm("senteler_2016_3dof", 3)
    v = r.validate_same_swing_arm_cohort(
        a, b, _arm("senteler_2016_30dof", 6, tr=1.5e-3), owner_assets_verified=False
    )
    _check(
        not v.cohort_qualified
        and "RESERVE_SHARE_EXCEEDED" in v.disqualification_reasons
        and "OWNER_ASSETS_UNVERIFIED" in v.disqualification_reasons
    )
    env_ok: dict[str, str] = {}
    r.enforce_headless_runtime_env(env_ok)
    _check(env_ok["QT_QPA_PLATFORM"] == "offscreen" and env_ok["MPLBACKEND"] == "Agg")
    with pytest.raises(r.HeadlessContractError):
        r.enforce_headless_runtime_env({"QT_QPA_PLATFORM": "xcb", "MPLBACKEND": "Agg"})


def test_tv05_precoercion_rejects_bool_nan_and_inf() -> None:
    bad_bool, bad_nan = np.eye(6, dtype=object), np.zeros(6, dtype=np.float64)
    bad_bool[0, 0], bad_nan[2] = True, np.nan
    with pytest.raises(r.Spn14bRunnerContractError):
        r.transform_osim_bushing_stiffness_to_z_up(bad_bool)  # type: ignore[arg-type]
    with pytest.raises(r.Spn14bRunnerContractError):
        r.transform_osim_disp6_to_z_up(bad_nan)


@pytest.mark.requires_opensim
def test_tv06_opensim46_headless_pin_vs_6dof_bushing_adapter() -> None:
    pytest.importorskip("opensim")
    p = r.OpenSim46LumbarSwingAdapter().probe_pin_vs_bushing_axial_compliance(
        axial_load_n=850.0, axial_stiffness_n_per_m=8.5e5
    )
    _check(
        abs(p.pin_translation_z_m) <= 1e-12
        and abs(p.bushing_translation_z_m - (-1.0e-3)) <= 1e-6
        and p.equilibrium_accel_residual_m_s2 <= 1e-8
    )
