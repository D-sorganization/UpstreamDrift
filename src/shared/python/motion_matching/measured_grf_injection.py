"""Measured force-plate GRF injection and exclusive grf_source contract (WP6)."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)
_ROLES = frozenset({"lead", "trail"})
_SO3_TOL, _MAX_DEPTH, _MAX_PLATES = 1e-9, 16, 2
_FRAME_ID, _UNITS = "z_up_rh", "SI"


class GRFInjectionError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


class GRFSourceConflictError(GRFInjectionError):
    """Unknown or mixed GRF sources."""


class GRFExtrapolationError(GRFInjectionError):
    """Query outside the measured window."""


class GRFPayloadError(GRFInjectionError):
    """Malformed input payload."""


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
    frame_id: str = _FRAME_ID
    units: str = _UNITS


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


def _check_numeric_leaf(node: Any) -> None:
    """Reject any leaf NumPy would silently coerce to a real number."""
    # NumPy scalars go by dtype: timedelta64 subclasses np.signedinteger.
    kind = node.dtype.kind if isinstance(node, (np.ndarray, np.generic)) else None
    if kind == "b" or isinstance(node, bool):
        raise GRFPayloadError("BOOL_NOT_NUMERIC", "bool not numeric")
    if not (isinstance(node, (int, float)) if kind is None else kind in "iuf"):
        raise GRFPayloadError("INVALID_NUMERIC_VALUE", "not a real number")
    # np.asarray drops masks, which would turn hidden values into measurements.
    if isinstance(node, np.ma.MaskedArray) and np.ma.is_masked(node):
        raise GRFPayloadError("MASKED_NUMERIC_VALUE", "masked entry")


def _walk(obj: Any, *, numeric: bool = False) -> None:
    """Bound depth and reject cycles; with ``numeric``, also check every leaf."""
    nested = (list, tuple) if numeric else (Mapping, list, tuple, set, frozenset)
    stack: list[tuple[Any, int, bool]] = [(obj, 0, False)]
    seen: set[int] = set()
    while stack:
        node, d, done = stack.pop()
        if done:
            seen.discard(id(node))
            continue
        if d > _MAX_DEPTH:
            raise GRFPayloadError("CYCLIC_OR_DEEP_PAYLOAD", "depth>16")
        is_object_array = isinstance(node, np.ndarray) and node.dtype == object
        if isinstance(node, nested) or (numeric and is_object_array):
            if id(node) in seen:
                raise GRFPayloadError("CYCLIC_OR_DEEP_PAYLOAD", "cycle")
            seen.add(id(node))
            stack.append((node, d, True))
            kids = (
                [x for kv in node.items() for x in kv]
                if isinstance(node, Mapping)
                else (node.flat if is_object_array else node)
            )
            stack.extend((x, d + 1, False) for x in kids)
        elif numeric:
            _check_numeric_leaf(node)


def _arr(
    val: Any, shape: tuple[int | None, ...], sc: str = "INVALID_ARRAY_SHAPE"
) -> np.ndarray:
    _walk(val, numeric=True)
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
    return np.array(_finite(out, "non-finite"), dtype=np.float64, copy=True)


def _finite(a: np.ndarray, what: str) -> np.ndarray:
    if not bool(np.all(np.isfinite(a))):
        raise GRFPayloadError("NON_FINITE_VALUE", what)
    return a


def _is_name(value: Any) -> bool:
    """A plain nonblank ``str``; a subclass can compare and print differently."""
    return type(value) is str and bool(value.strip())


def _check_cal(cal: Any) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(cal, ForcePlateCalibration) or not (
        _is_name(cal.foot_role) and cal.foot_role in _ROLES
    ):
        raise GRFPayloadError("INVALID_CALIBRATION", "bad calibration")
    if not _is_name(cal.plate_id):
        raise GRFPayloadError("INVALID_CALIBRATION", "bad plate_id")
    rot = _arr(cal.r_plate_to_world, (3, 3), "INVALID_PLATE_ROTATION")
    with np.errstate(over="ignore", invalid="ignore"):
        ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
        det_err = abs(float(np.linalg.det(rot)) - 1.0)
    # Negated so an overflowed (NaN) error is rejected too.
    if not (ortho_err <= _SO3_TOL and det_err <= _SO3_TOL):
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
    force, moment = _arr(force_plate_n, (3,)), _arr(moment_plate_nm, (3,))
    cop, p_ref = _arr(cop_plate_m, (3,)), _arr(p_ref_world_m, (3,))
    with np.errstate(over="ignore", invalid="ignore"):
        f_w = rot @ force
        m_w = rot @ moment + np.cross(rot @ cop + t_vec - p_ref, f_w)
    return _ro(_finite(np.concatenate((f_w, m_w)), "wrench overflow"))


def _canon(w: np.ndarray) -> list[float]:
    """Wrench as plain floats, with -0.0 folded into 0.0."""
    return [0.0 if float(v) == 0.0 else float(v) for v in w]


def _digest(
    src: GRFSource,
    fid: str,
    units: str,
    t_q: float,
    pairs: list[list[str]],
    w: np.ndarray,
    per_foot: Mapping[str, np.ndarray],
) -> str:
    rec = {
        "frame_id": fid,
        "grf_source": src.value,
        "kkt_rhs_wrench_6d": _canon(w),
        "per_foot_wrenches_6d": {k: _canon(v) for k, v in per_foot.items()},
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
    for pl in plates:
        if not isinstance(pl, MeasuredForcePlateStream) or not isinstance(
            pl.metadata, Mapping
        ):
            raise GRFPayloadError("INVALID_MEASURED_PLATES", "bad plate")
        _walk(pl.metadata)
        _check_cal(pl.calibration)
        pid, role = pl.calibration.plate_id, pl.calibration.foot_role
        if pid in assign or role in per_foot:
            raise GRFPayloadError("DUPLICATE_FOOT_OR_PLATE_ASSIGNMENT", "dup")
        ts = _arr(pl.timestamps_s, (None,), "NON_MONOTONIC_TIMESTAMPS")
        with np.errstate(over="ignore"):
            dt = _finite(np.diff(ts), "timestamp step overflow")
        if ts.size < 2 or not bool(np.all(dt > 0.0)):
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
        a = (t_q - float(ts[i])) / float(dt[i])
        # Interpolate wrenches, not CoP and force: CoP x F is bilinear in time.
        w0, w1 = (
            transform_plate_wrench_to_world(f[k], m[k], c[k], pl.calibration, p_ref)
            for k in (i, i + 1)
        )
        per_foot[role], assign[pid] = _ro((1.0 - a) * w0 + a * w1), role
    with np.errstate(over="ignore"):
        tot = _finite(sum(per_foot.values(), np.zeros(6)), "total wrench overflow")
    return _ro(tot), per_foot, assign


def inject_grf_wrench(request: GRFInjectionRequest) -> GRFInjectionResult:
    """Validate and assemble the exclusive 6D KKT RHS ground-reaction wrench."""
    if not isinstance(request, GRFInjectionRequest):
        raise GRFPayloadError("INVALID_REQUEST", "bad request")
    rs = request.grf_source
    if not isinstance(rs, str) or rs not in GRFSource._value2member_map_:
        raise GRFSourceConflictError("UNKNOWN_GRF_SOURCE", "bad src")
    src = GRFSource(rs)
    tags = ((request.frame_id, _FRAME_ID), (request.units, _UNITS))
    if not all(type(got) is str and got == want for got, want in tags):
        raise GRFPayloadError("UNSUPPORTED_FRAME_OR_UNITS", "need z_up_rh/SI")
    t_q = float(_arr(request.query_time_s, ()))
    p_ref = _arr(request.p_ref_world_m, (3,))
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
    if src is GRFSource.MEASURED:
        w, per_foot, assign = _measured(plates, t_q, p_ref)
    elif src is GRFSource.NONE:
        w = _ro(np.zeros(6))
    else:
        raw = (
            request.hunt_crossley_wrench_6d
            if src is GRFSource.HUNT_CROSSLEY
            else request.estimated_wrench_6d
        )
        if raw is None:
            raise GRFPayloadError(f"MISSING_{src.name}_WRENCH", "missing wrench")
        w = _ro(_arr(raw, (6,)))
    sup = src is not GRFSource.HUNT_CROSSLEY
    pairs = [[pid, assign[pid]] for pid in sorted(assign)]
    sha = _digest(src, request.frame_id, request.units, t_q, pairs, w, per_foot)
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


def _source_invariants_hold(
    src: GRFSource, w: np.ndarray, feet: Mapping[str, np.ndarray]
) -> bool:
    """Per-foot wrenches exist only for MEASURED and sum exactly to the total."""
    if src is GRFSource.MEASURED:
        # At most two feet, so the float sum is order-independent and exact.
        total = sum(feet.values(), np.zeros(6))
        return bool(feet) and np.array_equal(total, w)
    return not feet and (src is not GRFSource.NONE or not np.any(w))


def _metadata_types_ok(meta: Any, feet: Any, sha: Any) -> bool:
    """Require exact types, so no later comparison can yield an array."""
    if not (isinstance(meta, Mapping) and isinstance(feet, Mapping)):
        return False
    assign, ids = meta.get("foot_assignments"), meta.get("plate_ids")
    if not (isinstance(assign, Mapping) and type(ids) is tuple):
        return False
    texts = [meta.get(k) for k in ("grf_source", "frame_id", "units")]
    texts += [meta.get("provenance_sha256"), sha]
    names = (*ids, *assign, *assign.values(), *feet)
    return (
        all(type(text) is str for text in texts)
        and all(_is_name(name) for name in names)
        and type(meta.get("query_time_s")) is float
    )


def verify_grf_provenance(result: GRFInjectionResult) -> bool:
    """Return True only if schema, source invariants and digest all hold.

    The digest is unkeyed: it detects accidental or partial edits, not a
    re-signed result whose contents are self-consistent.
    """
    if not isinstance(result, GRFInjectionResult) or not isinstance(
        result.grf_source, GRFSource
    ):
        return False
    try:
        m, src = result.metadata, result.grf_source
        feet_in, sha = result.per_foot_wrenches_6d, result.provenance_sha256
        if not _metadata_types_ok(m, feet_in, sha):
            return False
        assign = m["foot_assignments"]
        roles = sorted(assign.values())
        w = _arr(result.kkt_rhs_wrench_6d, (6,))
        feet = {k: _arr(v, (6,)) for k, v in result.per_foot_wrenches_6d.items()}
        pairs = [[k, assign[k]] for k in sorted(assign)]
        t_q = float(_arr(m["query_time_s"], ()))
        exp = _digest(src, m["frame_id"], m["units"], t_q, pairs, w, feet)
        sup = src is not GRFSource.HUNT_CROSSLEY
        return (
            result.suppress_hunt_crossley is sup
            and m["suppress_hunt_crossley"] is sup
            and m["grf_source"] == src.value
            and (m["frame_id"], m["units"]) == (_FRAME_ID, _UNITS)
            and m["plate_ids"] == tuple(p[0] for p in pairs)
            and _ROLES.issuperset(roles)
            and roles == sorted(feet)
            and _source_invariants_hold(src, w, feet)
            and hmac.compare_digest(exp, result.provenance_sha256)
            and hmac.compare_digest(exp, m["provenance_sha256"])
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
