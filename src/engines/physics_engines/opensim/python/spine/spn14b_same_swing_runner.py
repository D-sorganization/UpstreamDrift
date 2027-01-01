"""SPN-14b Slice C: Same-swing OpenSim 4.6 runner and y_up_rh -> z_up_rh bridge."""

from __future__ import annotations

import logging
import math
import os
import re
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.engines.physics_engines.opensim.python.spine.assets import (
    SpineAssetReceipt,
    SpineAssetStatus,
)
from src.shared.python.contracts import ContractViolationError, ensure, require
from src.shared.python.core.physics_constants import GRAVITY_M_S2 as _G
from src.shared.python.engine_core.opensim_runtime import import_opensim
from src.shared.python.motion_matching.loaders._marker_clusters import (
    y_up_to_z_up_rotation,
)

logger = logging.getLogger(__name__)
LUMBAR_LEVELS: tuple[str, ...] = ("L1_L2", "L2_L3", "L3_L4", "L4_L5", "L5_S1")
REQUIRED_ARMS = (
    ("bruno_2015_3dof", 3),
    ("senteler_2016_3dof", 3),
    ("senteler_2016_30dof", 6),
)
REQUIRED_ASSET_IDS: dict[str, str] = {
    "bruno_2015_3dof": "bruno2015_fullbody_os4_v2",
    "senteler_2016_3dof": "senteler2016_lumbspine_3dof",
    "senteler_2016_30dof": "senteler2016_lumbspine_30dof",
}
MAX_INTERVERTEBRAL_TRANSLATION_M = 2.0e-2
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_EMPTY = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_R = y_up_to_z_up_rotation()
_T6 = np.zeros((6, 6), dtype=np.float64)
_T6[:3, :3], _T6[3:, 3:] = _R, _R
_T6.setflags(write=False)


class Spn14bRunnerContractError(ContractViolationError):
    """Base contract error."""


class HeadlessContractError(Spn14bRunnerContractError):
    """Interactive GUI backend error."""


class SameSwingSyncError(Spn14bRunnerContractError):
    """Trajectory sync error."""


class AxisAlignmentContractError(Spn14bRunnerContractError):
    """Anatomical axis alignment error."""


class TranslationalLockError(Spn14bRunnerContractError):
    """3-DOF translation lock error."""


_Err = type[Spn14bRunnerContractError]


def _req(c: bool, m: str, exc: _Err = Spn14bRunnerContractError) -> None:
    # The shared contract carries the real condition; its violation is
    # re-raised as the module's typed error.  ``require`` is inert when
    # contracts are disabled, so the trailing guard keeps the check live
    # under ``python -O`` as AC-06 requires.
    try:
        require(c, m)
    except ContractViolationError as e:
        raise exc("pre-condition", m) from e
    if not c:
        raise exc("pre-condition", m)


def _ens(c: bool, m: str) -> None:
    try:
        ensure(c, m)
    except ContractViolationError as e:
        raise Spn14bRunnerContractError("post-condition", m) from e
    if not c:
        raise Spn14bRunnerContractError("post-condition", m)


def _arr(
    raw: Any,
    nm: str,
    shp: tuple[int, ...] | None = None,
    nd: int | None = None,
    exc: _Err = Spn14bRunnerContractError,
) -> np.ndarray:
    try:
        r = np.asarray(raw)
        _req(r.dtype.kind in ("f", "i", "u", "O"), nm, exc)
        if r.dtype == object:
            _req(
                all(
                    isinstance(x, (int, float, np.integer, np.floating))
                    and not isinstance(
                        x, (bool, np.bool_, np.timedelta64, np.datetime64)
                    )
                    for x in r.flat
                ),
                nm,
                exc,
            )
        out = np.array(r, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as e:
        raise exc("pre-condition", f"{nm}: {e}") from e
    _req(bool(np.all(np.isfinite(out))), nm, exc)
    _req((shp is None or out.shape == shp) and (nd is None or out.ndim == nd), nm, exc)
    out.setflags(write=False)
    return out


def _flt(raw: Any, nm: str, exc: _Err = Spn14bRunnerContractError) -> float:
    _req(not isinstance(raw, (bool, np.bool_, str, bytes, complex)), nm, exc)
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError) as e:
        raise exc("pre-condition", f"{nm}: {e}") from e
    _req(math.isfinite(val), nm, exc)
    return val


def _ro(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


@dataclass(frozen=True, slots=True)
class PassiveWrenchDecomposition:
    """Separated linearized bushing wrench and stop wrench."""

    bushing_wrench_6: np.ndarray
    stop_wrench_6: np.ndarray
    stop_torque_share: float
    stop_contaminated: bool

    def __post_init__(self) -> None:
        bw = _arr(self.bushing_wrench_6, "bushing_wrench_6", (6,))
        sw = _arr(self.stop_wrench_6, "stop_wrench_6", (6,))
        sh = _flt(self.stop_torque_share, "stop_torque_share")
        _req(sh >= 0.0, "stop_torque_share >= 0")
        _req(isinstance(self.stop_contaminated, bool), "stop_contaminated")
        for k, v in zip(
            ("bushing_wrench_6", "stop_wrench_6", "stop_torque_share"),
            (bw, sw, sh),
            strict=True,
        ):
            object.__setattr__(self, k, v)


@dataclass(frozen=True, slots=True)
class SameSwingArmTrace:
    """Normalized same-swing trace for one lumbar arm in z_up_rh."""

    arm_id: str
    dof_per_level: int
    swing_input_sha256: str
    timestamps_s: np.ndarray
    level_axes_z_up: np.ndarray
    translations_m: np.ndarray
    bushing_wrenches_z_up: np.ndarray
    max_reserve_share: float = 0.0

    def __post_init__(self) -> None:
        _req(isinstance(self.arm_id, str), "arm_id")
        _req(
            isinstance(self.dof_per_level, int)
            and not isinstance(self.dof_per_level, bool),
            "dof_per_level",
        )
        _req(
            isinstance(self.swing_input_sha256, str),
            "swing_input_sha256",
            SameSwingSyncError,
        )
        t = _arr(self.timestamps_s, "t", nd=1, exc=SameSwingSyncError)
        n = t.shape[0]
        ax = _arr(self.level_axes_z_up, "ax", (5, 3, 3), exc=AxisAlignmentContractError)
        tr = _arr(self.translations_m, "tr", (n, 5, 3))
        wr = _arr(self.bushing_wrenches_z_up, "wr", (n, 5, 6))
        res = _flt(self.max_reserve_share, "res")
        _req(0.0 <= res <= 1.0, "res in [0, 1]")
        ks = (
            "timestamps_s",
            "level_axes_z_up",
            "translations_m",
            "bushing_wrenches_z_up",
            "max_reserve_share",
        )
        for k, v in zip(ks, (t, ax, tr, wr, res), strict=True):
            object.__setattr__(self, k, v)


@dataclass(frozen=True, slots=True)
class SameSwingCohortVerdict:
    """Admission and qualification verdict across the three SPN-14b arms."""

    cohort_qualified: bool
    swing_input_sha256: str
    max_axis_misalignment_deg: float
    max_reserve_share: float
    max_30dof_translation_m: float
    disqualification_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        _req(isinstance(self.cohort_qualified, bool), "cohort_qualified")
        _req(
            isinstance(self.swing_input_sha256, str)
            and _SHA_RE.fullmatch(self.swing_input_sha256) is not None
            and self.swing_input_sha256 != _EMPTY,
            "swing_input_sha256",
            SameSwingSyncError,
        )
        ang = _flt(self.max_axis_misalignment_deg, "max_axis_misalignment_deg")
        _req(0.0 <= ang <= 180.0, "max_axis_misalignment_deg in [0, 180]")
        res = _flt(self.max_reserve_share, "max_reserve_share")
        _req(0.0 <= res <= 1.0, "max_reserve_share in [0, 1]")
        tr = _flt(self.max_30dof_translation_m, "max_30dof_translation_m")
        _req(tr >= 0.0, "max_30dof_translation_m >= 0")
        _req(
            isinstance(self.disqualification_reasons, tuple)
            and all(isinstance(r, str) for r in self.disqualification_reasons),
            "disqualification_reasons",
        )
        _req(
            bool(self.disqualification_reasons) != self.cohort_qualified,
            "cohort_qualified must match disqualification_reasons emptiness",
        )
        for k, v in zip(
            (
                "max_axis_misalignment_deg",
                "max_reserve_share",
                "max_30dof_translation_m",
            ),
            (ang, res, tr),
            strict=True,
        ):
            object.__setattr__(self, k, v)


@dataclass(frozen=True, slots=True)
class OpenSimComplianceProbeResult:
    """Equilibrium probe comparing 3-DOF PinJoint vs 6-DOF BushingForce."""

    pin_translation_z_m: float
    bushing_translation_z_m: float
    equilibrium_accel_residual_m_s2: float

    def __post_init__(self) -> None:
        pin_z = _flt(self.pin_translation_z_m, "pin_translation_z_m")
        bush_z = _flt(self.bushing_translation_z_m, "bushing_translation_z_m")
        resid = _flt(
            self.equilibrium_accel_residual_m_s2, "equilibrium_accel_residual_m_s2"
        )
        _req(resid >= 0.0, "equilibrium_accel_residual_m_s2 >= 0")
        for k, v in zip(
            (
                "pin_translation_z_m",
                "bushing_translation_z_m",
                "equilibrium_accel_residual_m_s2",
            ),
            (pin_z, bush_z, resid),
            strict=True,
        ):
            object.__setattr__(self, k, v)


def enforce_headless_runtime_env(
    env: MutableMapping[str, str] | None = None,
) -> None:
    """Enforce offscreen Qt and Agg Matplotlib backends."""
    if env is not None:
        _req(
            isinstance(env, MutableMapping),
            "env must be MutableMapping",
            HeadlessContractError,
        )
    tgt: MutableMapping[str, str] = os.environ if env is None else env
    for key, req_val in (("QT_QPA_PLATFORM", "offscreen"), ("MPLBACKEND", "Agg")):
        cur = tgt.get(key, "")
        if not cur:
            tgt[key] = req_val
        elif cur != req_val:
            raise HeadlessContractError("pre-condition", f"{key}={cur!r}")


def transform_osim_disp6_to_z_up(vec6: np.ndarray) -> np.ndarray:
    """Transform OpenSim [dx, dy, dz, rx, ry, rz] from y_up_rh to z_up_rh."""
    return _ro(_T6 @ _arr(vec6, "vec6", (6,)))


def transform_osim_spatial_vec_to_z_up_wrench(spatial_vec6: np.ndarray) -> np.ndarray:
    """Convert OpenSim moment-first SpatialVec to canonical z_up_rh [f; tau]."""
    sv = _arr(spatial_vec6, "spatial_vec6", (6,))
    return _ro(_T6 @ np.concatenate([sv[3:], sv[:3]]))


def transform_osim_bushing_stiffness_to_z_up(k_osim_6x6: np.ndarray) -> np.ndarray:
    """Transform 6x6 bushing stiffness K_UD = T_6 K_OSIM T_6^T."""
    k_in = _arr(k_osim_6x6, "k_osim_6x6", (6, 6))
    k_ud = _T6 @ k_in @ _T6.T
    a_u = float(np.max(np.abs(k_ud - k_ud.T)))
    a_i = float(np.max(np.abs(k_in - k_in.T)))
    _ens(abs(a_u - a_i) <= 1e-12, "Symmetry")
    return _ro(k_ud)


def decompose_passive_level_wrench(
    k_ud_6x6: np.ndarray,
    c_ud_6x6: np.ndarray,
    delta_ud_6: np.ndarray,
    delta_dot_ud_6: np.ndarray,
    total_passive_ud_6: np.ndarray,
    *,
    stop_torque_tol_nm: float = 0.5,
) -> PassiveWrenchDecomposition:
    """Separate linearized bushing wrench from coordinate-limit stop wrench."""
    k, c = _arr(k_ud_6x6, "k", (6, 6)), _arr(c_ud_6x6, "c", (6, 6))
    d, dd = _arr(delta_ud_6, "d", (6,)), _arr(delta_dot_ud_6, "dd", (6,))
    wp = _arr(total_passive_ud_6, "wp", (6,))
    tol = _flt(stop_torque_tol_nm, "tol")
    _req(0.0 < tol <= 0.5, "tol in (0, 0.5]")
    wb = k @ d + c @ dd
    ws = wp - wb
    _ens(float(np.max(np.abs((wb + ws) - wp))) <= 1e-11, "Closure")
    ts, tt = float(np.linalg.norm(ws[3:])), float(np.linalg.norm(wp[3:]))
    wb.setflags(write=False)
    ws.setflags(write=False)
    return PassiveWrenchDecomposition(wb, ws, ts / tt if tt > 0.0 else 0.0, ts > tol)


def _receipts_qualified(
    asset_receipts: Mapping[str, SpineAssetReceipt] | None,
) -> bool:
    if asset_receipts is None:
        return False
    _req(isinstance(asset_receipts, Mapping), "asset_receipts Mapping")
    for key, rec in asset_receipts.items():
        _req(
            isinstance(key, str) and isinstance(rec, SpineAssetReceipt),
            "asset_receipts entries must be (str, SpineAssetReceipt)",
        )
    for asset_id in REQUIRED_ASSET_IDS.values():
        found = asset_receipts.get(asset_id)
        if found is None or found.asset_id != asset_id:
            return False
        if found.status is not SpineAssetStatus.QUALIFIED:
            return False
        if (
            not isinstance(found.model_sha256, str)
            or _SHA_RE.fullmatch(found.model_sha256) is None
            or found.model_sha256 == _EMPTY
        ):
            return False
    return True


def validate_same_swing_arm_cohort(
    arm_bruno3: SameSwingArmTrace,
    arm_sent3: SameSwingArmTrace,
    arm_sent30: SameSwingArmTrace,
    *,
    asset_receipts: Mapping[str, SpineAssetReceipt] | None = None,
    max_axis_tol_deg: float = 1.0,
    max_reserve_tol: float = 0.05,
    max_translation_m: float = MAX_INTERVERTEBRAL_TRANSLATION_M,
) -> SameSwingCohortVerdict:
    """Validate same-swing synchronization, axis alignment, and 3-DOF locks.

    The 30-DOF arm may translate between levels, so its envelope is bounded by
    ``max_translation_m``; exceeding it disqualifies the cohort instead of
    raising, because a physically impossible trace is an admission outcome.
    """
    owner_assets_verified = _receipts_qualified(asset_receipts)
    ax_tol, res_tol = _flt(max_axis_tol_deg, "ax"), _flt(max_reserve_tol, "res")
    m_cap = _flt(max_translation_m, "max_translation_m")
    _req(
        0.0 < ax_tol <= 1.0
        and 0.0 < res_tol <= 0.05
        and 0.0 < m_cap <= MAX_INTERVERTEBRAL_TRANSLATION_M,
        "Invalid gate ceiling",
    )
    arms, eye3 = (arm_bruno3, arm_sent3, arm_sent30), np.eye(3, dtype=np.float64)
    for a, (eid, _) in zip(arms, REQUIRED_ARMS, strict=True):
        _req(isinstance(a, SameSwingArmTrace), f"{eid}: expected SameSwingArmTrace")
    sha, t0 = arm_bruno3.swing_input_sha256, arm_bruno3.timestamps_s
    _req(isinstance(sha, str), "SHA", SameSwingSyncError)
    for a, (eid, edof) in zip(arms, REQUIRED_ARMS, strict=True):
        _req(a.arm_id == eid and a.dof_per_level == edof, eid)
        s, t = a.swing_input_sha256, a.timestamps_s
        _req(isinstance(s, str), "SHA", SameSwingSyncError)
        _req(
            bool(_SHA_RE.match(s)) and s != _EMPTY and s == sha,
            "SHA",
            SameSwingSyncError,
        )
        dt_ok = len(t) >= 2 and bool(np.all(np.diff(t) > 0)) and t.shape == t0.shape
        _req(dt_ok and float(np.max(np.abs(t - t0))) <= 1e-12, "t", SameSwingSyncError)
        for m in a.level_axes_z_up:
            o = float(np.max(np.abs(m.T @ m - eye3))) <= 1e-9 and np.linalg.det(m) > 0
            _req(o, "Axes", AxisAlignmentContractError)
        if edof == 3:
            tr_ok = float(np.max(np.abs(a.translations_m))) <= 1e-12
            _req(tr_ok, eid, TranslationalLockError)
    ang, b_ax = 0.0, arm_bruno3.level_axes_z_up
    for a in (arm_sent3, arm_sent30):
        for i in range(5):
            for j in range(3):
                dot = np.dot(a.level_axes_z_up[i, :, j], b_ax[i, :, j])
                ang = max(ang, math.degrees(math.acos(float(np.clip(dot, -1, 1)))))
    _req(ang <= ax_tol, "Axis misalignment", AxisAlignmentContractError)
    m_res = max(a.max_reserve_share for a in arms)
    m_tr = float(np.max(np.abs(arm_sent30.translations_m)))
    r1, r2, r3 = (
        "RESERVE_SHARE_EXCEEDED",
        "OWNER_ASSETS_UNVERIFIED",
        "TRANSLATION_OUT_OF_BOUNDS",
    )
    rsn = tuple(
        r
        for r, c in (
            (r1, m_res > res_tol),
            (r2, not owner_assets_verified),
            (r3, m_tr > m_cap),
        )
        if c
    )
    q = not rsn
    expected = owner_assets_verified and m_res <= res_tol and m_tr <= m_cap
    _ens(q == expected, "Verdict")
    return SameSwingCohortVerdict(q, sha, ang, m_res, m_tr, rsn)


class OpenSim46LumbarSwingAdapter:
    """Single-hop headless OpenSim 4.6 wrapper (setUseVisualizer(False), <=2 hops)."""

    def probe_pin_vs_bushing_axial_compliance(
        self, *, axial_load_n: float, axial_stiffness_n_per_m: float
    ) -> OpenSimComplianceProbeResult:
        """Compare 3-DOF PinJoint vs 6-DOF BushingForce axial equilibrium."""
        enforce_headless_runtime_env()
        ld, st = _flt(axial_load_n, "load"), _flt(axial_stiffness_n_per_m, "stiff")
        _req(ld > 0.0 and st > 0.0, "Load and stiffness > 0")
        osim = import_opensim()

        m_kg, y_eq, g0, z0 = ld / _G, -ld / st, osim.Vec3(0, -_G, 0), osim.Vec3(0)
        pm, bm = osim.Model(), osim.Model()
        pb, bb = (
            osim.Body("lumbar", m_kg, z0, osim.Inertia(0.1)),
            osim.Body("lumbar", m_kg, z0, osim.Inertia(0.1)),
        )
        for mdl, bdy in ((pm, pb), (bm, bb)):
            mdl.setUseVisualizer(False)
            mdl.setGravity(g0)
            mdl.addBody(bdy)
        pm.addJoint(osim.PinJoint("pin", pm.getGround(), z0, z0, pb, z0, z0))
        fj = osim.FreeJoint("free", bm.getGround(), z0, z0, bb, z0, z0)
        bm.addJoint(fj)
        kv, cv = osim.Vec3(st, st, st), osim.Vec3(100.0, 100.0, 100.0)
        bm.addForce(osim.BushingForce("b", bm.getGround(), bb, kv, z0, cv, z0))
        ps, bs = pm.initSystem(), bm.initSystem()
        pm.realizePosition(ps)
        fj.getCoordinate(4).setValue(bs, y_eq)
        bm.realizeAcceleration(bs)
        pp, bp = pb.getPositionInGround(ps), bb.getPositionInGround(bs)
        pu = transform_osim_disp6_to_z_up(
            np.array([pp.get(0), pp.get(1), pp.get(2), 0, 0, 0])
        )
        bu = transform_osim_disp6_to_z_up(
            np.array([bp.get(0), bp.get(1), bp.get(2), 0, 0, 0])
        )
        return OpenSimComplianceProbeResult(
            float(pu[2]),
            float(bu[2]),
            abs(float(fj.getCoordinate(4).getAccelerationValue(bs))),
        )
