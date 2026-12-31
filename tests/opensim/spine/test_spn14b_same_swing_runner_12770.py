from __future__ import annotations

import dataclasses
import math
import sys
from types import MappingProxyType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

import src.engines.physics_engines.opensim.python.spine.spn14b_same_swing_runner as r
from src.engines.physics_engines.opensim.python.spine.assets import (
    SpineAssetReceipt,
    SpineAssetStatus,
)
from tests.helpers.opensim_support import require_opensim

pytestmark = pytest.mark.unit


def _check(cond: bool) -> None:
    if not cond:
        raise AssertionError


def _receipts(
    status: SpineAssetStatus = SpineAssetStatus.QUALIFIED,
) -> dict[str, SpineAssetReceipt]:
    return {
        aid: SpineAssetReceipt(
            asset_id=aid,
            status=status,
            model_basename=f"{aid}.osim",
            model_sha256="c3" * 32 if status is SpineAssetStatus.QUALIFIED else None,
            resources=(),
            licence_id="simtk-mit-use-agreement-unverified",
            message=f"{status.value}: test receipt",
        )
        for aid in (
            "bruno2015_fullbody_os4_v2",
            "senteler2016_lumbspine_3dof",
            "senteler2016_lumbspine_30dof",
        )
    }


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
    v = r.validate_same_swing_arm_cohort(a, b, c, asset_receipts=_receipts())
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
        a, b, _arm("senteler_2016_30dof", 6, tr=1.5e-3), asset_receipts=None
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
        r.transform_osim_bushing_stiffness_to_z_up(cast(Any, bad_bool))
    with pytest.raises(r.Spn14bRunnerContractError):
        r.transform_osim_disp6_to_z_up(bad_nan)


def test_tv07_reserve_share_is_bounded_to_the_unit_interval() -> None:
    _check(_arm("bruno_2015_3dof", 3, res=1.0).max_reserve_share == 1.0)
    with pytest.raises(r.Spn14bRunnerContractError):
        _arm("bruno_2015_3dof", 3, res=7.0)
    with pytest.raises(r.Spn14bRunnerContractError):
        _arm("bruno_2015_3dof", 3, res=-1e-9)


def test_tv08_30dof_translation_bound_disqualifies_the_cohort() -> None:
    a, b = _arm("bruno_2015_3dof", 3), _arm("senteler_2016_3dof", 3)
    v = r.validate_same_swing_arm_cohort(
        a, b, _arm("senteler_2016_30dof", 6, tr=5.0), asset_receipts=_receipts()
    )
    _check(
        not v.cohort_qualified
        and "TRANSLATION_OUT_OF_BOUNDS" in v.disqualification_reasons
    )
    _check(abs(v.max_30dof_translation_m - 5.0) <= 1e-12)
    ok = r.validate_same_swing_arm_cohort(
        a, b, _arm("senteler_2016_30dof", 6, tr=5e-3), asset_receipts=_receipts()
    )
    _check(ok.cohort_qualified and ok.disqualification_reasons == ())
    with pytest.raises(r.Spn14bRunnerContractError):
        r.validate_same_swing_arm_cohort(
            a,
            b,
            _arm("senteler_2016_30dof", 6),
            asset_receipts=_receipts(),
            max_translation_m=5.0,
        )


def test_tv09_precoercion_rejects_complex_and_numeric_strings() -> None:
    bad = np.array([1 + 2j, 0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(r.Spn14bRunnerContractError):
        r.transform_osim_disp6_to_z_up(bad)
    with pytest.raises(r.Spn14bRunnerContractError):
        r.transform_osim_disp6_to_z_up(bad.astype(object))
    with pytest.raises(r.Spn14bRunnerContractError):
        r.transform_osim_disp6_to_z_up(np.array(["1", "0", "0", "0", "0", "0"]))
    k = np.eye(6)
    with pytest.raises(r.Spn14bRunnerContractError):
        r.decompose_passive_level_wrench(
            k,
            k,
            np.zeros(6),
            np.zeros(6),
            np.zeros(6),
            stop_torque_tol_nm=cast(Any, "0.5"),
        )
    with pytest.raises(r.Spn14bRunnerContractError):
        r.decompose_passive_level_wrench(
            k,
            k,
            np.zeros(6),
            np.zeros(6),
            np.zeros(6),
            stop_torque_tol_nm=cast(Any, 0.1 + 0j),
        )


def test_tv10_overflow_and_ragged_inputs_raise_contract_error() -> None:
    huge = 10**400
    k = np.eye(6)
    with pytest.raises(r.Spn14bRunnerContractError):
        r.decompose_passive_level_wrench(
            k,
            k,
            np.zeros(6),
            np.zeros(6),
            np.zeros(6),
            stop_torque_tol_nm=cast(Any, huge),
        )
    with pytest.raises(r.Spn14bRunnerContractError):
        dataclasses.replace(
            _arm("bruno_2015_3dof", 3), max_reserve_share=cast(Any, huge)
        )
    a, b, c = (
        _arm("bruno_2015_3dof", 3),
        _arm("senteler_2016_3dof", 3),
        _arm("senteler_2016_30dof", 6),
    )
    with pytest.raises(r.Spn14bRunnerContractError):
        r.validate_same_swing_arm_cohort(a, b, c, max_axis_tol_deg=cast(Any, huge))
    with pytest.raises(r.Spn14bRunnerContractError):
        r.transform_osim_disp6_to_z_up(cast(Any, [[1], [1, 2]]))
    with pytest.raises(r.Spn14bRunnerContractError):
        r.transform_osim_disp6_to_z_up(cast(Any, [huge, 0, 0, 0, 0, 0]))


def test_tv11_cohort_type_checks_arms_and_sha_strings() -> None:
    a, b, c = (
        _arm("bruno_2015_3dof", 3),
        _arm("senteler_2016_3dof", 3),
        _arm("senteler_2016_30dof", 6),
    )
    with pytest.raises(r.Spn14bRunnerContractError):
        r.validate_same_swing_arm_cohort(cast(Any, None), b, c)
    with pytest.raises(r.Spn14bRunnerContractError):
        bad_sha_arm = dataclasses.replace(a, swing_input_sha256=cast(Any, 7))
        r.validate_same_swing_arm_cohort(bad_sha_arm, b, c)


def test_tv12_owner_gate_requires_qualified_spine_asset_receipts() -> None:
    a, b, c = (
        _arm("bruno_2015_3dof", 3),
        _arm("senteler_2016_3dof", 3),
        _arm("senteler_2016_30dof", 6),
    )
    unpinned = _receipts(SpineAssetStatus.UNPINNED)
    v_unpinned = r.validate_same_swing_arm_cohort(a, b, c, asset_receipts=unpinned)
    _check(
        not v_unpinned.cohort_qualified
        and "OWNER_ASSETS_UNVERIFIED" in v_unpinned.disqualification_reasons
    )
    with pytest.raises(r.Spn14bRunnerContractError):
        r.validate_same_swing_arm_cohort(a, b, c, asset_receipts=cast(Any, True))
    with pytest.raises(TypeError):
        cast(Any, r.validate_same_swing_arm_cohort)(a, b, c, owner_assets_verified=True)


@pytest.mark.requires_opensim
def test_tv06_opensim46_headless_pin_vs_6dof_bushing_adapter() -> None:
    require_opensim()
    p = r.OpenSim46LumbarSwingAdapter().probe_pin_vs_bushing_axial_compliance(
        axial_load_n=850.0, axial_stiffness_n_per_m=8.5e5
    )
    _check(
        abs(p.pin_translation_z_m) <= 1e-12
        and abs(p.bushing_translation_z_m - (-1.0e-3)) <= 1e-6
        and p.equilibrium_accel_residual_m_s2 <= 1e-8
    )


def test_tv13_bushing_force_passes_damping_in_trans_damping_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[Any, ...]] = []

    class _Vec3:
        def __init__(
            self, x: float = 0.0, y: float | None = None, z: float | None = None
        ) -> None:
            if y is None and z is None:
                self.vals = (float(x), float(x), float(x))
            else:
                self.vals = (float(x), float(y or 0.0), float(z or 0.0))

        def get(self, idx: int) -> float:
            return self.vals[idx]

    class _Coord:
        def setValue(self, _s: Any, _v: float) -> None:
            pass

        def getAccelerationValue(self, _s: Any) -> float:
            return 0.0

    class _Joint:
        def getCoordinate(self, _idx: int) -> _Coord:
            return _Coord()

    class _Body:
        def __init__(self, *_args: Any) -> None:
            pass

        def getPositionInGround(self, _s: Any) -> _Vec3:
            return _Vec3(0.0, -1.0e-3, 0.0)

    class _Model:
        def setUseVisualizer(self, _flag: bool) -> None:
            pass

        def setGravity(self, _g: Any) -> None:
            pass

        def addBody(self, _b: Any) -> None:
            pass

        def getGround(self) -> str:
            return "ground"

        def addJoint(self, _j: Any) -> None:
            pass

        def addForce(self, _f: Any) -> None:
            pass

        def initSystem(self) -> object:
            return object()

        def realizePosition(self, _s: Any) -> None:
            pass

        def realizeAcceleration(self, _s: Any) -> None:
            pass

    def _bushing_force(*args: Any) -> object:
        captured.append(args)
        return object()

    fake_osim = SimpleNamespace(
        Vec3=_Vec3,
        Inertia=lambda *_a: object(),
        Body=_Body,
        Model=_Model,
        PinJoint=lambda *_a: _Joint(),
        FreeJoint=lambda *_a: _Joint(),
        BushingForce=_bushing_force,
    )
    monkeypatch.setitem(sys.modules, "opensim", fake_osim)
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    r.OpenSim46LumbarSwingAdapter().probe_pin_vs_bushing_axial_compliance(
        axial_load_n=850.0, axial_stiffness_n_per_m=8.5e5
    )
    _check(len(captured) == 1)
    _, _, _, trans_k, rot_k, trans_c, rot_c = captured[0]
    _check(trans_k.vals == (8.5e5, 8.5e5, 8.5e5))
    _check(rot_k.vals == (0.0, 0.0, 0.0))
    _check(trans_c.vals == (100.0, 100.0, 100.0))
    _check(rot_c.vals == (0.0, 0.0, 0.0))


def test_tv14_precoercion_rejects_datetime64_and_timedelta64() -> None:
    dt = np.array(["2024-01-01"] * 6, dtype="datetime64[D]")
    td = np.array([1, 2, 3, 4, 5, 6], dtype="timedelta64[s]")
    with pytest.raises(r.Spn14bRunnerContractError):
        r.transform_osim_disp6_to_z_up(cast(Any, dt))
    with pytest.raises(r.Spn14bRunnerContractError):
        r.transform_osim_disp6_to_z_up(cast(Any, td))
    dt_obj = np.array([np.datetime64("2024-01-01")] + [0.0] * 5, dtype=object)
    td_obj = np.array([np.timedelta64(1, "s")] + [0.0] * 5, dtype=object)
    with pytest.raises(r.Spn14bRunnerContractError):
        r.transform_osim_disp6_to_z_up(cast(Any, dt_obj))
    with pytest.raises(r.Spn14bRunnerContractError):
        r.transform_osim_disp6_to_z_up(cast(Any, td_obj))


def test_tv15_enforce_headless_runtime_env_rejects_non_mutable_mapping() -> None:
    bad_envs: tuple[Any, ...] = ("offscreen", 123, [], MappingProxyType({}))
    for bad in bad_envs:
        with pytest.raises(r.HeadlessContractError):
            r.enforce_headless_runtime_env(bad)


def test_tv16_result_dataclasses_validate_fields_on_construction() -> None:
    sha = "a1" * 32
    with pytest.raises(r.Spn14bRunnerContractError):
        r.SameSwingCohortVerdict(cast(Any, 1), sha, 0.0, 0.0, 0.0, ())
    with pytest.raises(r.SameSwingSyncError):
        r.SameSwingCohortVerdict(True, "bad-sha", 0.0, 0.0, 0.0, ())
    with pytest.raises(r.Spn14bRunnerContractError):
        r.SameSwingCohortVerdict(True, sha, math.nan, 0.0, 0.0, ())
    with pytest.raises(r.Spn14bRunnerContractError):
        r.SameSwingCohortVerdict(True, sha, 0.0, math.inf, 0.0, ())
    with pytest.raises(r.Spn14bRunnerContractError):
        r.SameSwingCohortVerdict(True, sha, 0.0, 0.0, -1.0, ())
    with pytest.raises(r.Spn14bRunnerContractError):
        r.SameSwingCohortVerdict(
            False, sha, 0.0, 0.0, 0.0, cast(Any, ["OWNER_ASSETS_UNVERIFIED"])
        )
    with pytest.raises(r.Spn14bRunnerContractError):
        r.SameSwingCohortVerdict(True, sha, 0.0, 0.0, 0.0, ("EXTRA",))
    with pytest.raises(r.Spn14bRunnerContractError):
        r.SameSwingCohortVerdict(False, sha, 0.0, 0.0, 0.0, ())

    z6 = np.zeros(6)
    nan6 = np.array([math.nan, 0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(r.Spn14bRunnerContractError):
        r.PassiveWrenchDecomposition(nan6, z6, 0.0, False)
    with pytest.raises(r.Spn14bRunnerContractError):
        r.PassiveWrenchDecomposition(z6, z6, math.nan, False)
    with pytest.raises(r.Spn14bRunnerContractError):
        r.PassiveWrenchDecomposition(z6, z6, -0.1, False)
    with pytest.raises(r.Spn14bRunnerContractError):
        r.PassiveWrenchDecomposition(z6, z6, 0.0, cast(Any, "yes"))

    with pytest.raises(r.Spn14bRunnerContractError):
        r.OpenSimComplianceProbeResult(math.nan, 0.0, 0.0)
    with pytest.raises(r.Spn14bRunnerContractError):
        r.OpenSimComplianceProbeResult(0.0, math.inf, 0.0)
    with pytest.raises(r.Spn14bRunnerContractError):
        r.OpenSimComplianceProbeResult(0.0, 0.0, -1e-6)
