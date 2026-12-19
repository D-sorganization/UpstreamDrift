"""Two-hand club-loop ZTCF/ZVCF anchor split and headless 3D render payload (#15685)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from src.shared.python.contracts import ContractViolationError

SCHEMA_VERSION: str = "bilateral-ztcf-zvcf-render/1"
DECOMPOSITION_IDS: tuple[str, str] = ("ztcf/1", "zvcf/2")
REPLAY_MODE: str = "feedback_tracked_dynamics"
VALID_SHAFT_SOURCES: frozenset[str] = frozenset({"reference", "response", "rigid"})
NULL_SPACE_NOTE: str = "ADR-0054: 6-DoF grip null space; hand wrenches regularised, net club wrench invariant."
MAX_ARROW_GLYPH_LENGTH_M: float = 3.0
WRENCH_CLOSURE_ATOL: float = 1.0e-9
ZERO_TORQUE_ATOL: float = 1.0e-12
TIP_TO_TAIL_CLOSURE_ATOL_M: float = 1.0e-12
_SPLIT_FIELDS = (
    "anchor_pos_m",
    "f_ztcf_n",
    "f_zvcf_n",
    "f_total_n",
    "m_ztcf_nm",
    "m_zvcf_nm",
    "m_total_nm",
)


class BilateralRenderContractError(ContractViolationError, ValueError):
    """Base contract violation for the bilateral ZTCF/ZVCF render adapter."""

    def __init__(
        self, msg: str, value: Any = None, condition_type: str = "contract"
    ) -> None:
        super().__init__(condition_type, msg, value)


class BilateralRenderHygieneError(BilateralRenderContractError):
    """Raised when pre-coercion numeric, shape, frame, or unit hygiene fails."""


class BilateralWrenchClosureError(BilateralRenderContractError):
    """Raised when ZTCF/ZVCF superposition, club-loop reduction, or zero-torque fails."""


class GlyphLengthOverflowError(BilateralRenderContractError):
    """Raised when any 3D arrow glyph exceeds the swing-locked length ceiling."""


@dataclass(frozen=True, slots=True)
class HandWrenchSplit:
    """Per-anchor 3D position and ZTCF/ZVCF/total wrench series in SI units."""

    anchor_pos_m: np.ndarray
    f_ztcf_n: np.ndarray
    f_zvcf_n: np.ndarray
    f_total_n: np.ndarray
    m_ztcf_nm: np.ndarray
    m_zvcf_nm: np.ndarray
    m_total_nm: np.ndarray


@dataclass(frozen=True, slots=True)
class BilateralAnchorWrenchSeries:
    """Bilateral lead, trail, and club wrench trajectories for one swing."""

    timestamps_s: np.ndarray
    lead: HandWrenchSplit
    trail: HandWrenchSplit
    club: HandWrenchSplit
    zero_torque_mask: np.ndarray | None = None
    regularisation_grip: float = 0.0
    shaft_source: str = "response"
    frame_id: str = "z_up_rh"
    units: str = "SI"


@dataclass(frozen=True, slots=True)
class AnchorArrowSegments3D:
    """Headless 3D tip-to-tail force and moment arrow endpoints for one anchor."""

    origin_m: np.ndarray
    f_ztcf_tip_m: np.ndarray
    f_zvcf_tail_m: np.ndarray
    f_zvcf_tip_m: np.ndarray
    f_total_tip_m: np.ndarray
    m_ztcf_tip_m: np.ndarray
    m_zvcf_tail_m: np.ndarray
    m_zvcf_tip_m: np.ndarray
    m_total_tip_m: np.ndarray


@dataclass(frozen=True, slots=True)
class BilateralTipToTailRenderPayloadV1:
    """Swing-locked bilateral ZTCF/ZVCF 3D render payload with RFC-8259 receipt."""

    schema_version: str
    decomposition_ids: tuple[str, str]
    replay_mode: str
    shaft_source: str
    null_space_note: str
    n_frames: int
    force_scale_m_per_n: float
    moment_scale_m_per_nm: float
    max_glyph_length_m: float  # observed peak arrow length
    glyph_length_limit_m: float  # applied ceiling (<= MAX_ARROW_GLYPH_LENGTH_M)
    max_club_force_closure_residual_n: float
    max_club_moment_closure_residual_nm: float
    internal_grip_squeeze_max_n: float
    lead_arrows: AnchorArrowSegments3D
    trail_arrows: AnchorArrowSegments3D
    club_arrows: AnchorArrowSegments3D
    receipt_sha256: str


def _hygiene(cond: bool, msg: str, val: Any = None) -> None:
    if not cond:
        raise BilateralRenderHygieneError(msg, val)


def _closure(cond: bool, msg: str, val: Any = None) -> None:
    if not cond:
        raise BilateralWrenchClosureError(msg, val)


def _as_numeric_f64(raw: Any, name: str) -> np.ndarray:
    _hygiene(not isinstance(raw, (bool, np.bool_)), f"{name} bool", raw)
    try:
        arr = np.asarray(raw)
    except (ValueError, TypeError, OverflowError) as exc:
        raise BilateralRenderHygieneError(f"{name} dtype", raw) from exc
    _hygiene(
        arr.dtype != np.bool_ and arr.dtype != object and arr.dtype.kind in "iuf",
        f"{name} dtype",
        arr.dtype,
    )
    try:
        f64 = np.array(arr, dtype=np.float64, copy=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise BilateralRenderHygieneError(f"{name} dtype", arr.dtype) from exc
    _hygiene(bool(np.all(np.isfinite(f64))), f"{name} non-finite")
    return f64


def _req_f64_scalar(raw: Any, name: str, *, allow_zero: bool = False) -> float:
    f64 = _as_numeric_f64(raw, name)
    _hygiene(f64.ndim == 0, f"{name} not scalar", f64.shape)
    val = float(f64)
    _hygiene(val >= 0.0 if allow_zero else val > 0.0, f"{name} range", val)
    return val


def _req_f64_arr(
    raw: Any, name: str, shape: tuple[int, ...] | None = None
) -> np.ndarray:
    f64 = _as_numeric_f64(raw, name)
    _hygiene(shape is None or f64.shape == shape, f"{name} shape", f64.shape)
    f64.setflags(write=False)
    return f64


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)))


def _check_superposition(
    sp: HandWrenchSplit, lbl: str, mask: np.ndarray | None
) -> None:
    fe = _max_abs(sp.f_ztcf_n + sp.f_zvcf_n, sp.f_total_n)
    me = _max_abs(sp.m_ztcf_nm + sp.m_zvcf_nm, sp.m_total_nm)
    _closure(
        fe <= WRENCH_CLOSURE_ATOL and me <= WRENCH_CLOSURE_ATOL,
        f"{lbl} super",
        (fe, me),
    )
    if mask is not None and bool(np.any(mask)):
        fz = float(np.max(np.abs(sp.f_zvcf_n[mask])))
        mz = float(np.max(np.abs(sp.m_zvcf_nm[mask])))
        _closure(
            fz <= ZERO_TORQUE_ATOL and mz <= ZERO_TORQUE_ATOL,
            f"{lbl} zt leak",
            (fz, mz),
        )


def _check_club_loop(
    lead: HandWrenchSplit, trail: HandWrenchSplit, club: HandWrenchSplit
) -> tuple[float, float]:
    rl, rr = (
        lead.anchor_pos_m - club.anchor_pos_m,
        trail.anchor_pos_m - club.anchor_pos_m,
    )
    mf, mm = 0.0, 0.0
    for ch in ("ztcf", "zvcf", "total"):
        fl, fr, fc = (
            getattr(lead, f"f_{ch}_n"),
            getattr(trail, f"f_{ch}_n"),
            getattr(club, f"f_{ch}_n"),
        )
        ml, mr, mc = (
            getattr(lead, f"m_{ch}_nm"),
            getattr(trail, f"m_{ch}_nm"),
            getattr(club, f"m_{ch}_nm"),
        )
        f_res = _max_abs(fl + fr, fc)
        m_res = _max_abs(ml + mr + np.cross(rl, fl) + np.cross(rr, fr), mc)
        _closure(
            f_res <= WRENCH_CLOSURE_ATOL and m_res <= WRENCH_CLOSURE_ATOL,
            f"loop {ch}",
            (f_res, m_res),
        )
        mf, mm = max(mf, f_res), max(mm, m_res)
    return mf, mm


def _build_arrows(
    sp: HandWrenchSplit, sf: float, sm: float, lim: float
) -> tuple[AnchorArrowSegments3D, float]:
    o = np.array(sp.anchor_pos_m, dtype=np.float64, copy=True)
    fzt, ftot = o + sf * sp.f_ztcf_n, o + sf * sp.f_total_n
    fz_tail, fz_tip = fzt.copy(), fzt + sf * sp.f_zvcf_n
    mzt, mtot = o + sm * sp.m_ztcf_nm, o + sm * sp.m_total_nm
    mz_tail, mz_tip = mzt.copy(), mzt + sm * sp.m_zvcf_nm
    for tail, tip in ((fz_tail, fzt), (fz_tip, ftot), (mz_tail, mzt), (mz_tip, mtot)):
        _closure(_max_abs(tail, tip) <= TIP_TO_TAIL_CLOSURE_ATOL_M, "tip-to-tail")
    vecs = (fzt - o, fz_tip - fz_tail, ftot - o, mzt - o, mz_tip - mz_tail, mtot - o)
    peak = max(float(np.max(np.linalg.norm(v, axis=1))) for v in vecs)
    if peak > lim:
        raise GlyphLengthOverflowError(f"Arrow {peak:.6f} m > {lim} m", peak)
    arrays = (o, fzt, fz_tail, fz_tip, ftot, mzt, mz_tail, mz_tip, mtot)
    for arr in arrays:
        arr.setflags(write=False)
    return AnchorArrowSegments3D(*arrays), peak


def _internal_squeeze_max(lead: HandWrenchSplit, trail: HandWrenchSplit) -> float:
    axis = trail.anchor_pos_m - lead.anchor_pos_m
    norms, diff = np.linalg.norm(axis, axis=1), lead.f_total_n - trail.f_total_n
    sq = np.empty(axis.shape[0], dtype=np.float64)
    ok = norms > 1.0e-9
    if bool(np.any(ok)):
        sq[ok] = 0.5 * np.abs(np.sum(diff[ok] * (axis[ok] / norms[ok, None]), axis=1))
    if bool(np.any(~ok)):
        sq[~ok] = 0.5 * np.linalg.norm(diff[~ok], axis=1)
    return float(np.max(sq))


def _norm_json(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return [_norm_json(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [_norm_json(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _norm_json(val) for k, val in v.items()}
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        return 0.0 if fv == 0.0 else fv
    if isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)):
        return int(v)
    return v


def _canon(obj: Any) -> str:
    return json.dumps(
        _norm_json(obj), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def build_bilateral_tip_to_tail_payload(
    series: BilateralAnchorWrenchSeries,
    *,
    force_scale_m_per_n: float,
    moment_scale_m_per_nm: float,
    max_glyph_length_m: float = MAX_ARROW_GLYPH_LENGTH_M,
) -> BilateralTipToTailRenderPayloadV1:
    """Validate bilateral ZTCF/ZVCF wrenches and build swing-locked 3D tip-to-tail arrows."""
    sf = _req_f64_scalar(force_scale_m_per_n, "force_scale_m_per_n")
    sm = _req_f64_scalar(moment_scale_m_per_nm, "moment_scale_m_per_nm")
    lim = _req_f64_scalar(max_glyph_length_m, "max_glyph_length_m")
    _hygiene(
        lim <= MAX_ARROW_GLYPH_LENGTH_M,
        f"max_glyph_length_m may not widen the {MAX_ARROW_GLYPH_LENGTH_M} m ceiling",
        lim,
    )
    _req_f64_scalar(series.regularisation_grip, "regularisation_grip", allow_zero=True)
    _hygiene(
        series.frame_id == "z_up_rh" and series.units == "SI",
        "Invalid frame_id or units",
    )
    _hygiene(
        series.shaft_source in VALID_SHAFT_SOURCES,
        "Invalid shaft_source",
        series.shaft_source,
    )
    t_s = _req_f64_arr(series.timestamps_s, "timestamps_s")
    _hygiene(t_s.ndim == 1 and t_s.shape[0] >= 1, "timestamps_s shape", t_s.shape)
    n = int(t_s.shape[0])
    _hygiene(n < 2 or bool(np.all(np.diff(t_s) > 0.0)), "timestamps_s not increasing")
    mask: np.ndarray | None = None
    if series.zero_torque_mask is not None:
        try:
            rm = np.asarray(series.zero_torque_mask)
        except (ValueError, TypeError, OverflowError) as exc:
            raise BilateralRenderHygieneError(
                "zero_torque_mask", series.zero_torque_mask
            ) from exc
        _hygiene(
            rm.dtype == np.bool_ and rm.shape == (n,), "zero_torque_mask", rm.shape
        )
        mask = rm.copy()
    lead, trail, club = (
        HandWrenchSplit(
            *(_req_f64_arr(getattr(sp, f), f"{lbl}.{f}", (n, 3)) for f in _SPLIT_FIELDS)
        )
        for sp, lbl in (
            (series.lead, "lead"),
            (series.trail, "trail"),
            (series.club, "club"),
        )
    )
    for sp, lbl in ((lead, "lead"), (trail, "trail"), (club, "club")):
        _check_superposition(sp, lbl, mask)
    max_f_res, max_m_res = _check_club_loop(lead, trail, club)
    la, lpk = _build_arrows(lead, sf, sm, lim)
    ta, tpk = _build_arrows(trail, sf, sm, lim)
    ca, cpk = _build_arrows(club, sf, sm, lim)
    prelim = BilateralTipToTailRenderPayloadV1(
        SCHEMA_VERSION,
        DECOMPOSITION_IDS,
        REPLAY_MODE,
        series.shaft_source,
        NULL_SPACE_NOTE,
        n,
        sf,
        sm,
        max(lpk, tpk, cpk),
        lim,
        max_f_res,
        max_m_res,
        _internal_squeeze_max(lead, trail),
        la,
        ta,
        ca,
        "",
    )
    body = {k: v for k, v in asdict(prelim).items() if k != "receipt_sha256"}
    return replace(
        prelim, receipt_sha256=hashlib.sha256(_canon(body).encode("utf-8")).hexdigest()
    )


def serialize_bilateral_payload_receipt_json(
    payload: BilateralTipToTailRenderPayloadV1,
) -> str:
    """Serialize a bilateral ZTCF/ZVCF payload to canonical RFC-8259 JSON."""
    return _canon(asdict(payload))
