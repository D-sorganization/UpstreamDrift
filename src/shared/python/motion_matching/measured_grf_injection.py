"""Measured force-plate GRF injection and exclusive grf_source contract (WP6)."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)
_ROLES = frozenset({"lead", "trail"})
_SO3_TOL, _MAX_DEPTH, _MAX_PLATES = 1e-9, 16, 2


class GRFInjectionError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


class GRFSourceConflictError(GRFInjectionError):
    pass


class GRFExtrapolationError(GRFInjectionError):
    pass


class GRFPayloadError(GRFInjectionError):
    pass


class GRFSource(str, Enum):
    HUNT_CROSSLEY = "hunt_crossley"
    MEASURED = "measured"
    ESTIMATED = "estimated"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class ForcePlateCalibration:
    plate_id: str
    foot_role: Literal["lead", "trail"]
    r_plate_to_world: np.ndarray
    t_plate_to_world_m: np.ndarray


@dataclass(frozen=True, slots=True)
class MeasuredForcePlateStream:
    calibration: ForcePlateCalibration
    timestamps_s: np.ndarray
    forces_plate_n: np.ndarray
    moments_plate_nm: np.ndarray
    cop_plate_m: np.ndarray
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GRFInjectionRequest:
    grf_source: GRFSource = GRFSource.HUNT_CROSSLEY
    query_time_s: float = 0.0
    p_ref_world_m: np.ndarray = field(default_factory=lambda: np.zeros(3))
    measured_plates: tuple[MeasuredForcePlateStream, ...] = ()
    hunt_crossley_wrench_6d: np.ndarray | None = None
    estimated_wrench_6d: np.ndarray | None = None
    frame_id: str = "z_up_rh"
    units: str = "SI"


@dataclass(frozen=True, slots=True)
class GRFInjectionResult:
    grf_source: GRFSource
    suppress_hunt_crossley: bool
    kkt_rhs_wrench_6d: np.ndarray
    per_foot_wrenches_6d: Mapping[str, np.ndarray]
    provenance_sha256: str
    metadata: Mapping[str, Any]


def _ro(a: np.ndarray) -> np.ndarray:
    out = np.array(a, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


def _walk(obj: Any, *, no_bool: bool = False) -> None:
    stack: list[tuple[Any, int, bool]] = [(obj, 0, False)]
    seen: set[int] = set()
    while stack:
        node, d, done = stack.pop()
        if done:
            seen.discard(id(node))
            continue
        if d > _MAX_DEPTH:
            raise GRFPayloadError("CYCLIC_OR_DEEP_PAYLOAD", "depth>16")
        if no_bool and isinstance(node, (bool, np.bool_)):
            raise GRFPayloadError("BOOL_NOT_NUMERIC", "bool not numeric")
        if isinstance(node, (Mapping, list, tuple, set, frozenset)):
            if id(node) in seen:
                raise GRFPayloadError("CYCLIC_OR_DEEP_PAYLOAD", "cycle")
            seen.add(id(node))
            stack.append((node, d, True))
            kids = (
                [x for kv in node.items() for x in kv]
                if isinstance(node, Mapping)
                else node
            )
            stack.extend((x, d + 1, False) for x in kids)


def _scalar(val: Any) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise GRFPayloadError("BOOL_NOT_NUMERIC", "bool scalar")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise GRFPayloadError("INVALID_NUMERIC_VALUE", "not scalar")
    try:
        out = float(val)
    except OverflowError as exc:
        raise GRFPayloadError("NON_FINITE_VALUE", "overflow") from exc
    if not math.isfinite(out):
        raise GRFPayloadError("NON_FINITE_VALUE", "non-finite")
    return 0.0 if out == 0.0 else out


def _arr(
    val: Any, shape: tuple[int | None, ...], sc: str = "INVALID_ARRAY_SHAPE"
) -> np.ndarray:
    if isinstance(val, (bool, np.bool_)):
        raise GRFPayloadError("BOOL_NOT_NUMERIC", "bool array")
    if isinstance(val, np.ndarray):
        if val.dtype == np.bool_ or (
            val.dtype == object
            and any(isinstance(x, (bool, np.bool_)) for x in val.flat)
        ):
            raise GRFPayloadError("BOOL_NOT_NUMERIC", "bool ndarray")
    elif isinstance(val, (list, tuple)):
        _walk(val, no_bool=True)
    else:
        raise GRFPayloadError("INVALID_NUMERIC_VALUE", "not array")
    try:
        out = np.asarray(val, dtype=np.float64)
    except OverflowError as exc:
        raise GRFPayloadError("NON_FINITE_VALUE", "overflow") from exc
    except (TypeError, ValueError) as exc:
        raise GRFPayloadError("INVALID_NUMERIC_VALUE", "invalid") from exc
    if out.ndim != len(shape) or any(
        e is not None and g != e for g, e in zip(out.shape, shape, strict=True)
    ):
        raise GRFPayloadError(sc, f"{out.shape}!={shape}")
    if not bool(np.all(np.isfinite(out))):
        raise GRFPayloadError("NON_FINITE_VALUE", "non-finite")
    return np.array(out, dtype=np.float64, copy=True)


def _check_cal(cal: Any) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(cal, ForcePlateCalibration) or cal.foot_role not in _ROLES:
        raise GRFPayloadError("INVALID_CALIBRATION", "bad calibration")
    if not isinstance(cal.plate_id, str) or not cal.plate_id.strip():
        raise GRFPayloadError("INVALID_CALIBRATION", "empty plate_id")
    rot = _arr(cal.r_plate_to_world, (3, 3), "INVALID_PLATE_ROTATION")
    if (
        float(np.max(np.abs(rot.T @ rot - np.eye(3)))) > _SO3_TOL
        or abs(float(np.linalg.det(rot)) - 1.0) > _SO3_TOL
    ):
        raise GRFPayloadError("INVALID_PLATE_ROTATION", "R not SO(3)")
    return rot, _arr(cal.t_plate_to_world_m, (3,))


def transform_plate_wrench_to_world(
    force_plate_n: np.ndarray,
    moment_plate_nm: np.ndarray,
    cop_plate_m: np.ndarray,
    calibration: ForcePlateCalibration,
    p_ref_world_m: np.ndarray,
) -> np.ndarray:
    """Transform local plate wrench and CoP to world KKT reference point."""
    rot, t_vec = _check_cal(calibration)
    f_w = rot @ _arr(force_plate_n, (3,))
    cop_w = rot @ _arr(cop_plate_m, (3,)) + t_vec
    m_w = rot @ _arr(moment_plate_nm, (3,)) + np.cross(
        cop_w - _arr(p_ref_world_m, (3,)), f_w
    )
    w = np.concatenate((f_w, m_w))
    if not bool(np.all(np.isfinite(w))):
        raise GRFPayloadError("NON_FINITE_VALUE", "non-finite wrench")
    return _ro(w)


def _digest(
    src: GRFSource,
    fid: str,
    units: str,
    t_q: float,
    pairs: list[list[str]],
    w: np.ndarray,
) -> str:
    rec = {
        "frame_id": fid,
        "grf_source": src.value,
        "kkt_rhs_wrench_6d": [0.0 if float(v) == 0.0 else float(v) for v in w],
        "plates": pairs,
        "query_time_s": 0.0 if t_q == 0.0 else t_q,
        "units": units,
    }
    return hashlib.sha256(
        json.dumps(rec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _measured(
    plates: tuple[MeasuredForcePlateStream, ...], t_q: float, p_ref: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, str]]:
    if not plates:
        raise GRFPayloadError("MISSING_MEASURED_PLATES", "empty plates")
    if len(plates) > _MAX_PLATES:
        raise GRFPayloadError("DUPLICATE_FOOT_OR_PLATE_ASSIGNMENT", ">2 plates")
    per_foot: dict[str, np.ndarray] = {}
    assign: dict[str, str] = {}
    tot = np.zeros(6, dtype=np.float64)
    for pl in plates:
        if not isinstance(pl, MeasuredForcePlateStream) or not isinstance(
            pl.metadata, Mapping
        ):
            raise GRFPayloadError("INVALID_MEASURED_PLATES", "bad plate")
        _walk(pl.metadata)
        _check_cal(pl.calibration)
        pid, role = pl.calibration.plate_id, str(pl.calibration.foot_role)
        if pid in assign or role in per_foot:
            raise GRFPayloadError("DUPLICATE_FOOT_OR_PLATE_ASSIGNMENT", "dup")
        ts = _arr(pl.timestamps_s, (None,), "NON_MONOTONIC_TIMESTAMPS")
        if ts.size < 2 or not bool(np.all(np.diff(ts) > 0.0)):
            raise GRFPayloadError("NON_MONOTONIC_TIMESTAMPS", "bad ts")
        n = int(ts.size)
        f, m, c = (
            _arr(pl.forces_plate_n, (n, 3)),
            _arr(pl.moments_plate_nm, (n, 3)),
            _arr(pl.cop_plate_m, (n, 3)),
        )
        if t_q < float(ts[0]) or t_q > float(ts[-1]):
            raise GRFExtrapolationError("OUT_OF_WINDOW_EXTRAPOLATION", "oob")
        i = min(max(int(np.searchsorted(ts, t_q, side="right")) - 1, 0), n - 2)
        a = (t_q - float(ts[i])) / (float(ts[i + 1]) - float(ts[i]))
        b = 1.0 - a
        w = transform_plate_wrench_to_world(
            b * f[i] + a * f[i + 1],
            b * m[i] + a * m[i + 1],
            b * c[i] + a * c[i + 1],
            pl.calibration,
            p_ref,
        )
        per_foot[role], assign[pid] = w, role
        tot += w
    return _ro(tot), per_foot, assign


def inject_grf_wrench(request: GRFInjectionRequest) -> GRFInjectionResult:
    """Validate and assemble the exclusive 6D KKT RHS ground-reaction wrench."""
    if not isinstance(request, GRFInjectionRequest):
        raise GRFPayloadError("INVALID_REQUEST", "bad request")
    rs = request.grf_source
    if isinstance(rs, GRFSource):
        src = rs
    elif (
        isinstance(rs, str)
        and not isinstance(rs, bool)
        and rs in GRFSource._value2member_map_
    ):
        src = GRFSource(rs)
    else:
        raise GRFSourceConflictError("UNKNOWN_GRF_SOURCE", "bad src")
    if request.frame_id != "z_up_rh" or request.units != "SI":
        raise GRFPayloadError("UNSUPPORTED_FRAME_OR_UNITS", "need z_up_rh/SI")
    t_q, p_ref = _scalar(request.query_time_s), _arr(request.p_ref_world_m, (3,))
    mp = request.measured_plates
    if isinstance(mp, (str, bytes)) or not isinstance(mp, Sequence):
        raise GRFPayloadError("INVALID_MEASURED_PLATES", "not sequence")
    plates = tuple(mp)
    act = {
        GRFSource.MEASURED: len(plates) > 0,
        GRFSource.HUNT_CROSSLEY: request.hunt_crossley_wrench_6d is not None,
        GRFSource.ESTIMATED: request.estimated_wrench_6d is not None,
    }
    if sum(act.values()) > 1 or any(v for k, v in act.items() if k is not src):
        raise GRFSourceConflictError("CONFLICTING_GRF_SOURCES", "mixed")
    per_foot: dict[str, np.ndarray] = {}
    assign: dict[str, str] = {}
    if src is GRFSource.HUNT_CROSSLEY:
        if request.hunt_crossley_wrench_6d is None:
            raise GRFPayloadError("MISSING_HUNT_CROSSLEY_WRENCH", "missing hc")
        w = _ro(_arr(request.hunt_crossley_wrench_6d, (6,)))
    elif src is GRFSource.ESTIMATED:
        if request.estimated_wrench_6d is None:
            raise GRFPayloadError("MISSING_ESTIMATED_WRENCH", "missing est")
        w = _ro(_arr(request.estimated_wrench_6d, (6,)))
    elif src is GRFSource.NONE:
        w = _ro(np.zeros(6, dtype=np.float64))
    else:
        w, per_foot, assign = _measured(plates, t_q, p_ref)
    sup = src is not GRFSource.HUNT_CROSSLEY
    pairs = [[pid, assign[pid]] for pid in sorted(assign)]
    sha = _digest(src, request.frame_id, request.units, t_q, pairs, w)
    meta = MappingProxyType(
        {
            "grf_source": src.value,
            "suppress_hunt_crossley": sup,
            "frame_id": request.frame_id,
            "units": request.units,
            "query_time_s": t_q,
            "plate_ids": tuple(p[0] for p in pairs),
            "foot_assignments": MappingProxyType({p[0]: p[1] for p in pairs}),
            "provenance_sha256": sha,
        }
    )
    logger.debug("GRF source=%s suppress=%s sha=%s", src.value, sup, sha[:12])
    return GRFInjectionResult(src, sup, w, MappingProxyType(per_foot), sha, meta)


def _feet_match_total(
    per_foot: Any, assign: Mapping[str, str], total: np.ndarray
) -> bool:
    """Check that the per-foot wrenches cover the assigned feet and sum to total."""
    if not isinstance(per_foot, Mapping) or set(per_foot) != set(assign.values()):
        return False
    if not per_foot:
        return True
    try:
        feet = [_arr(v, (6,)) for v in per_foot.values()]
    except GRFInjectionError:
        return False
    return bool(np.allclose(np.sum(feet, axis=0), total, rtol=1e-12, atol=1e-9))


def verify_grf_provenance(result: GRFInjectionResult) -> bool:
    """Recompute and verify the canonical SHA-256 provenance digest of a result."""
    if not isinstance(result, GRFInjectionResult):
        return False
    src, m = result.grf_source, result.metadata
    if not isinstance(src, GRFSource) or not isinstance(m, Mapping):
        return False
    sup = src is not GRFSource.HUNT_CROSSLEY
    assign, fid, units = m.get("foot_assignments"), m.get("frame_id"), m.get("units")
    if (
        result.suppress_hunt_crossley is not sup
        or m.get("grf_source") != src.value
        or m.get("suppress_hunt_crossley") is not sup
    ):
        return False
    if (
        not isinstance(assign, Mapping)
        or not isinstance(fid, str)
        or not isinstance(units, str)
    ):
        return False
    try:
        t_q, w = _scalar(m.get("query_time_s")), _arr(result.kkt_rhs_wrench_6d, (6,))
    except GRFInjectionError:
        return False
    if not _feet_match_total(result.per_foot_wrenches_6d, assign, w):
        return False
    exp = _digest(
        src, fid, units, t_q, [[str(k), str(assign[k])] for k in sorted(assign)], w
    )
    ms = m.get("provenance_sha256")
    return (
        isinstance(result.provenance_sha256, str)
        and isinstance(ms, str)
        and hmac.compare_digest(exp, result.provenance_sha256)
        and hmac.compare_digest(exp, ms)
    )
