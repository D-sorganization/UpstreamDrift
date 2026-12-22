"""Pure mass-inertia scaling consistency and marker-residual gates (#13991).

Decoupled from OpenSim/GUI runtimes. SI units, ``z_up_rh`` frame only.
Model: muse/muse-ember-1.1
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, cast

import numpy as np

from src.shared.python.contracts import ensure, require

MAX_SI_MAGNITUDE: float = 1.0e150
# Symmetry tolerance is relative to the tensor's own magnitude (dimensionless)
# with a scale floor in kg*m^2. An absolute-only tolerance admitted a tensor of
# order 1e-18 carrying a 5e-13 asymmetry, 2e5 times its own scale (#16983).
SYM_ATOL_REL: float = 1.0e-12
_SYM_SCALE_FLOOR_KGM2: float = 1.0e-30
# Non-widening maxima for caller-supplied verifier tolerances (#16988). Left
# unbounded, the verifier proved only that the caller was generous: the audit
# probe passed rtol=atol=1e6 and a forged mass verified clean.
MAX_VERIFIER_RTOL: float = 1.0e-6
MAX_VERIFIER_ATOL_KGM2: float = 1.0e-9
# Dimensionless numerical tolerance on the triangle inequality, applied
# relative to lam[2] (kg*m^2), so STRICT_TRIANGLE_REL_MIN * lam[2] is in
# kg*m^2. It bounds floating-point roundoff in the deficit; it is not a
# physical-validity bound.
STRICT_TRIANGLE_REL_MIN: float = 1.0e-12
DEFAULT_EVENT_LIMITS_M: tuple[tuple[str, float], ...] = (
    ("address", 0.012),
    ("top", 0.025),
    ("impact", 0.020),
    ("finish", 0.030),
)
_MAX_OVERALL_RMS_M = 0.025
_MAX_SEGMENT_RMS_M = 0.035
_MAX_PEAK_M = 0.060
_MAX_DEPTH = 8
_SCALE_MIN = 0.5
_SCALE_MAX = 2.0
_LONG_AXES: tuple[str, str, str] = ("x", "y", "z")


class OpenSimInertiaGateError(ValueError):
    """Base gate error."""


class InertiaNumericHygieneError(OpenSimInertiaGateError):
    """Bool/NaN/inf/overflow/cyclic/wrong-type input."""


class InertiaPhysicalRealizabilityError(OpenSimInertiaGateError):
    """Non-positive domain or non-realizable inertia tensor."""


class InertiaScalingConsistencyError(OpenSimInertiaGateError):
    """Forged or inconsistent scaled segment record."""


class MarkerResidualGateError(OpenSimInertiaGateError):
    """Invalid marker-residual policy or residuals."""


def _scalar(x: object) -> float:
    if (
        isinstance(x, (bool, np.bool_, str, bytes, complex, np.complexfloating))
        or x is None
    ):
        raise InertiaNumericHygieneError(f"non-numeric scalar: {type(x).__name__}")
    if isinstance(x, np.ndarray):
        if x.ndim != 0:
            raise InertiaNumericHygieneError("expected scalar, got array")
        if x.dtype.kind not in "fiu":
            raise InertiaNumericHygieneError(f"bad array dtype kind: {x.dtype.kind}")
    try:
        value = float(x)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError) as exc:
        raise InertiaNumericHygieneError("scalar not convertible to float") from exc
    if not math.isfinite(value) or abs(value) > MAX_SI_MAGNITUDE:
        raise InertiaNumericHygieneError("scalar NaN/inf/out of magnitude bound")
    return value


def _walk(node: object, ancestors: frozenset[int], depth: int) -> None:
    if depth > _MAX_DEPTH:
        raise InertiaNumericHygieneError("input nesting exceeds max depth")
    if isinstance(node, np.ndarray):
        if node.dtype.kind not in "fiu":
            raise InertiaNumericHygieneError(f"bad array dtype kind: {node.dtype.kind}")
        with np.errstate(over="raise", invalid="raise"):
            if node.size and (
                not np.all(np.isfinite(node))
                or float(np.max(np.abs(node))) > MAX_SI_MAGNITUDE
            ):
                raise InertiaNumericHygieneError("array NaN/inf/out of magnitude bound")
        return
    if isinstance(node, Mapping):
        if id(node) in ancestors:
            raise InertiaNumericHygieneError("cyclic mapping input")
        nxt = ancestors | {id(node)}
        for key, val in node.items():
            if not isinstance(key, str):
                _walk(key, nxt, depth + 1)
            _walk(val, nxt, depth + 1)
        return
    if isinstance(node, deque) or (
        isinstance(node, Sequence) and not isinstance(node, (str, bytes))
    ):
        if id(node) in ancestors:
            raise InertiaNumericHygieneError("cyclic sequence input")
        nxt = ancestors | {id(node)}
        for item in node:
            _walk(item, nxt, depth + 1)
        return
    _scalar(node)


def _array(node: object, shape: tuple[int, ...]) -> np.ndarray:
    _walk(node, frozenset(), 0)
    try:
        with np.errstate(over="raise", invalid="raise"):
            arr = np.array(node, dtype=np.float64)
    except (OverflowError, TypeError, ValueError) as exc:
        raise InertiaNumericHygieneError("array not convertible to float64") from exc
    if arr.shape != shape:
        raise InertiaNumericHygieneError(f"expected shape {shape}, got {arr.shape}")
    arr = np.where(arr == 0.0, 0.0, arr) + 0.0
    out = np.array(arr, dtype=np.float64, copy=True)
    out.flags.writeable = False
    return out


def _freeze(arr: np.ndarray) -> np.ndarray:
    out = np.array(np.where(arr == 0.0, 0.0, arr) + 0.0, dtype=np.float64, copy=True)
    out.flags.writeable = False
    return out


def _long_axis_index(axis: object) -> int:
    if not isinstance(axis, str) or axis not in _LONG_AXES:
        raise InertiaNumericHygieneError(
            f"long_axis must be one of {_LONG_AXES}, got {axis!r}"
        )
    return _LONG_AXES.index(axis)


@dataclass(frozen=True, slots=True)
class SegmentInertiaSpec:
    """Reference (unscaled) segment. Arrays are copied and frozen.

    ``length_m`` is the segment extent along ``long_axis`` (default ``"z"``), so
    scaling multiplies it by the scale factor of that axis, not always by
    ``s[2]`` (#16985).
    """

    name: str
    mass_kg: float
    length_m: float
    com_m: np.ndarray
    inertia_com_kgm2: np.ndarray
    long_axis: Literal["x", "y", "z"] = "z"

    def __post_init__(self) -> None:
        object.__setattr__(self, "com_m", _array(self.com_m, (3,)))
        object.__setattr__(
            self, "inertia_com_kgm2", _array(self.inertia_com_kgm2, (3, 3))
        )
        _long_axis_index(self.long_axis)


@dataclass(frozen=True, slots=True)
class ScaledSegmentRecord:
    """Scaled segment produced by :func:`scale_segments_mass_inertia`."""

    name: str
    mass_kg: float
    length_m: float
    scale_xyz: tuple[float, float, float]
    com_m: np.ndarray
    inertia_com_kgm2: np.ndarray
    inertia_origin_kgm2: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "com_m", _array(self.com_m, (3,)))
        object.__setattr__(
            self, "inertia_com_kgm2", _array(self.inertia_com_kgm2, (3, 3))
        )
        object.__setattr__(
            self, "inertia_origin_kgm2", _array(self.inertia_origin_kgm2, (3, 3))
        )


@dataclass(frozen=True, slots=True)
class ScaledInertiaBundle:
    """Scaled segments plus the whole-body aggregate (#16985).

    ``model_com_m`` is the mass-weighted COM of the scaled segments,
    ``model_com_drift_m`` is that COM minus the reference (unscaled) model COM,
    and ``model_inertia_com_kgm2`` is the whole-body inertia about
    ``model_com_m``. The aggregate is required: a bundle cannot be built without
    it, and a non-finite or misshaped value is refused rather than stored.
    """

    segments: tuple[ScaledSegmentRecord, ...]
    total_mass_kg: float
    density_factor: float
    frame_id: str
    receipt_sha256: str
    model_com_m: np.ndarray
    model_com_drift_m: np.ndarray
    model_inertia_com_kgm2: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_com_m", _array(self.model_com_m, (3,)))
        object.__setattr__(
            self, "model_com_drift_m", _array(self.model_com_drift_m, (3,))
        )
        object.__setattr__(
            self, "model_inertia_com_kgm2", _array(self.model_inertia_com_kgm2, (3, 3))
        )


@dataclass(frozen=True, slots=True)
class MarkerGatePolicy:
    max_overall_rms_m: float = 0.020
    max_segment_rms_m: float = 0.025
    max_peak_m: float = 0.045
    event_max_rms_m: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType(dict(DEFAULT_EVENT_LIMITS_M))
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "event_max_rms_m", MappingProxyType(dict(self.event_max_rms_m))
        )


@dataclass(frozen=True, slots=True)
class MarkerGateVerdict:
    passed: bool
    overall_rms_m: float
    segment_rms_m: Mapping[str, float]
    event_rms_m: Mapping[str, float]
    failed_gates: tuple[str, ...]


def validate_inertia_realizability(
    mass_kg: float, length_m: float, inertia_com_kgm2: object
) -> tuple[float, float, float]:
    """Return sorted principal moments, enforcing SPD + triangle inequality.

    The tensor is required to be symmetric positive definite with sorted
    principal moments; no exact axis of symmetry or exact rotational behaviour
    is assumed. Symmetry is judged relative to the tensor's own magnitude
    (``SYM_ATOL_REL``) with a scale floor, so a tiny tensor cannot hide an
    asymmetry that is large relative to itself (#16983). The exact statement is
    the perpendicular-axis equality
    ``lam[0] + lam[1] == lam[2]`` (real arithmetic; exact in double precision
    for dyadic moments such as ``diag(1, 1, 2)`` or ``diag(1, 2, 3)``, not for
    decimal ones: ``0.10 + 0.20 != 0.30``). The accept rule is a tolerance
    comparison, ``deficit >= -STRICT_TRIANGLE_REL_MIN * lam[2]`` with
    ``deficit = (lam[0] + lam[1]) - lam[2]``; the code never tests float ``==``.
    ``STRICT_TRIANGLE_REL_MIN`` is a numerical roundoff bound, not a
    physical-validity bound, so passing it does not prove a physical law.
    Whether a near-edge value lands inside or outside the band after rounding
    is an empirical observation, pinned by tests at several magnitudes
    (#16982).
    """
    mass = _scalar(mass_kg)
    length = _scalar(length_m)
    tensor = _array(inertia_com_kgm2, (3, 3))
    if mass <= 0.0 or length <= 0.0:
        raise InertiaPhysicalRealizabilityError("mass and length must be positive")
    require(mass > 0.0 and length > 0.0, "positive mass/length")
    if float(np.max(np.abs(tensor - tensor.T))) > SYM_ATOL_REL * max(
        _SYM_SCALE_FLOOR_KGM2, float(np.max(np.abs(tensor)))
    ):
        raise InertiaPhysicalRealizabilityError("inertia tensor is asymmetric")
    with np.errstate(over="raise", invalid="raise"):
        eig = np.linalg.eigvalsh(tensor)
    lam = tuple(float(v) for v in eig)
    deficit = (lam[0] + lam[1]) - lam[2]
    if lam[0] <= 0.0 or deficit < -STRICT_TRIANGLE_REL_MIN * lam[2]:
        raise InertiaPhysicalRealizabilityError(
            "principal moments violate triangle inequality"
        )
    ensure(lam[0] > 0.0 and lam[0] <= lam[1] <= lam[2], "sorted positive moments")
    return cast("tuple[float, float, float]", lam)


def _scaled_inertia(
    ref_inertia: np.ndarray, scale: np.ndarray, mu: float
) -> np.ndarray:
    sigma0 = 0.5 * float(np.trace(ref_inertia)) * np.eye(3) - ref_inertia
    sigma = mu * (scale[:, None] * sigma0 * scale[None, :])
    inertia = float(np.trace(sigma)) * np.eye(3) - sigma
    return _freeze(0.5 * (inertia + inertia.T))


def _steiner(inertia_com: np.ndarray, mass: float, com: np.ndarray) -> np.ndarray:
    term = float(com @ com) * np.eye(3) - np.outer(com, com)
    return _freeze(0.5 * ((inertia_com + mass * term) + (inertia_com + mass * term).T))


def _steiner_to_com(
    inertia_origin: np.ndarray, mass: float, com: np.ndarray
) -> np.ndarray:
    """Second Steiner step: move an about-origin inertia to ``com``."""
    term = float(com @ com) * np.eye(3) - np.outer(com, com)
    shifted = inertia_origin - mass * term
    return _freeze(0.5 * (shifted + shifted.T))


def _frame_units(
    frame_id: object, unit_system: object, exc: type[OpenSimInertiaGateError]
) -> None:
    if not isinstance(frame_id, str) or not isinstance(unit_system, str):
        raise InertiaNumericHygieneError("frame_id/unit_system must be str")
    if frame_id != "z_up_rh" or unit_system != "SI":
        raise exc("only frame_id='z_up_rh' and unit_system='SI' are supported")


def _scales_for(
    segments: Sequence[SegmentInertiaSpec], raw: Mapping[str, Sequence[float]]
) -> dict[str, np.ndarray]:
    if not isinstance(raw, Mapping):
        raise InertiaNumericHygieneError("scale_factors_xyz must be a Mapping")
    _walk(raw, frozenset(), 0)
    names = [s.name for s in segments]
    if set(raw) != set(names):
        raise InertiaPhysicalRealizabilityError(
            "scale factors must cover exactly the segments"
        )
    out: dict[str, np.ndarray] = {}
    for name in names:
        triple = raw[name]
        if isinstance(triple, (str, bytes)) or not isinstance(triple, Sequence):
            raise InertiaNumericHygieneError("scale triple must be a sequence")
        vals = [_scalar(v) for v in triple]
        if len(vals) != 3:
            raise InertiaNumericHygieneError("scale triple must have length 3")
        if any(v < _SCALE_MIN or v > _SCALE_MAX for v in vals):
            raise InertiaPhysicalRealizabilityError(
                "scale factors must lie in [0.5, 2.0]"
            )
        out[name] = np.array(vals, dtype=np.float64)
    return out


def scale_segments_mass_inertia(
    segments: Sequence[SegmentInertiaSpec],
    scale_factors_xyz: Mapping[str, Sequence[float]],
    *,
    target_total_mass_kg: float,
    frame_id: str = "z_up_rh",
    unit_system: str = "SI",
) -> ScaledInertiaBundle:
    """Volume-density mass scaling with second-moment + Steiner closure."""
    _frame_units(frame_id, unit_system, InertiaPhysicalRealizabilityError)
    target = _scalar(target_total_mass_kg)
    if target <= 0.0:
        raise InertiaPhysicalRealizabilityError("target_total_mass_kg must be positive")
    refs = tuple(segments) if isinstance(segments, Sequence) else ()
    if not refs:
        raise InertiaPhysicalRealizabilityError("at least one segment is required")
    names = [s.name for s in refs]
    if any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(
        names
    ):
        raise InertiaPhysicalRealizabilityError(
            "segment names must be non-empty and unique"
        )
    for ref in refs:
        validate_inertia_realizability(ref.mass_kg, ref.length_m, ref.inertia_com_kgm2)
        _array(ref.com_m, (3,))
    scales = _scales_for(refs, scale_factors_xyz)
    denom = sum(float(r.mass_kg) * float(np.prod(scales[r.name])) for r in refs)
    alpha = target / denom
    require(math.isfinite(alpha) and alpha > 0.0, "positive density factor")
    records: list[ScaledSegmentRecord] = []
    for ref in refs:
        s = scales[ref.name]
        mu = alpha * float(np.prod(s))
        mass = float(ref.mass_kg) * mu
        com = _freeze(s * np.asarray(ref.com_m, dtype=np.float64))
        inertia_com = _scaled_inertia(
            np.asarray(ref.inertia_com_kgm2, dtype=np.float64), s, mu
        )
        records.append(
            ScaledSegmentRecord(
                name=ref.name,
                mass_kg=mass,
                length_m=float(ref.length_m)
                * float(s[_long_axis_index(ref.long_axis)]),
                scale_xyz=(float(s[0]), float(s[1]), float(s[2])),
                com_m=com,
                inertia_com_kgm2=inertia_com,
                inertia_origin_kgm2=_steiner(inertia_com, mass, com),
            )
        )
    total = sum(r.mass_kg for r in records)
    if abs(total - target) > 1e-9 * target:
        raise InertiaScalingConsistencyError(
            "scaled masses do not conserve target mass"
        )
    ensure(abs(total - target) <= 1e-9 * target, "mass conservation")
    ref_moment = np.zeros(3, dtype=np.float64)
    ref_mass = 0.0
    for ref in refs:
        ref_mass += float(ref.mass_kg)
        ref_moment += float(ref.mass_kg) * np.asarray(ref.com_m, dtype=np.float64)
    scaled_moment = np.zeros(3, dtype=np.float64)
    origin_inertia = np.zeros((3, 3), dtype=np.float64)
    for record in records:
        scaled_moment += record.mass_kg * record.com_m
        origin_inertia += record.inertia_origin_kgm2
    model_com = _array(scaled_moment / total, (3,))
    model_com_drift = _array(model_com - ref_moment / ref_mass, (3,))
    model_inertia = _array(_steiner_to_com(origin_inertia, total, model_com), (3, 3))
    payload = [
        [
            r.name,
            r.mass_kg,
            r.length_m,
            list(r.scale_xyz),
            r.com_m.tolist(),
            r.inertia_com_kgm2.tolist(),
            r.inertia_origin_kgm2.tolist(),
        ]
        for r in records
    ]
    receipt = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return ScaledInertiaBundle(
        tuple(records),
        total,
        alpha,
        frame_id,
        receipt,
        model_com_m=model_com,
        model_com_drift_m=model_com_drift,
        model_inertia_com_kgm2=model_inertia,
    )


def verify_scaled_segment_consistency(
    ref: SegmentInertiaSpec,
    cand: ScaledSegmentRecord,
    *,
    density_factor: float = 1.0,
    rtol: float = 1.0e-9,
    atol_kgm2: float = 1.0e-12,
) -> None:
    """Recompute the expected record from ``ref``; forged fields fail closed.

    ``rtol``/``atol_kgm2`` are bounded at this entry point: a caller cannot widen
    them past :data:`MAX_VERIFIER_RTOL` / :data:`MAX_VERIFIER_ATOL_KGM2`, so an
    oversized tolerance cannot make a forged record verify (#16988).
    """
    alpha = _scalar(density_factor)
    rt = _scalar(rtol)
    atol = _scalar(atol_kgm2)
    if alpha <= 0.0:
        raise InertiaPhysicalRealizabilityError("density_factor must be positive")
    if rt < 0.0 or atol < 0.0:
        raise InertiaNumericHygieneError("rtol/atol must be non-negative")
    if rt > MAX_VERIFIER_RTOL or atol > MAX_VERIFIER_ATOL_KGM2:
        raise InertiaNumericHygieneError("rtol/atol exceed non-widening maxima")
    validate_inertia_realizability(ref.mass_kg, ref.length_m, ref.inertia_com_kgm2)
    if cand.name != ref.name:
        raise InertiaScalingConsistencyError("segment name mismatch")
    try:
        validate_inertia_realizability(
            cand.mass_kg, cand.length_m, cand.inertia_com_kgm2
        )
    except InertiaPhysicalRealizabilityError as exc:
        raise InertiaScalingConsistencyError(
            "candidate inertia not realizable"
        ) from exc
    scale = _array(cand.scale_xyz, (3,))
    if np.any(scale < _SCALE_MIN) or np.any(scale > _SCALE_MAX):
        raise InertiaPhysicalRealizabilityError("scale factors must lie in [0.5, 2.0]")
    mu = alpha * float(np.prod(scale))
    exp_mass = float(ref.mass_kg) * mu
    exp_com = scale * np.asarray(ref.com_m, dtype=np.float64)
    exp_inertia = _scaled_inertia(
        np.asarray(ref.inertia_com_kgm2, dtype=np.float64), scale, mu
    )
    exp_origin = _steiner(exp_inertia, exp_mass, exp_com)
    ok = (
        math.isclose(float(cand.mass_kg), exp_mass, rel_tol=rt, abs_tol=atol)
        and math.isclose(
            float(cand.length_m),
            float(ref.length_m) * float(scale[_long_axis_index(ref.long_axis)]),
            rel_tol=rt,
            abs_tol=atol,
        )
        and bool(np.allclose(cand.com_m, exp_com, rtol=rt, atol=atol))
        and bool(
            np.allclose(cand.inertia_com_kgm2, exp_inertia, rtol=rt, atol=atol_kgm2)
        )
        and bool(
            np.allclose(cand.inertia_origin_kgm2, exp_origin, rtol=rt, atol=atol_kgm2)
        )
    )
    if not ok:
        raise InertiaScalingConsistencyError(
            "candidate does not match recomputed scaling"
        )
    ensure(ok, "scaled segment consistency")


def _residual_rms(name: str, values: object) -> tuple[np.ndarray, float]:
    _walk(values, frozenset(), 1)
    try:
        with np.errstate(over="raise", invalid="raise"):
            arr = np.array(values, dtype=np.float64)
    except (OverflowError, TypeError, ValueError) as exc:
        raise InertiaNumericHygieneError(f"residuals for {name!r} not numeric") from exc
    if arr.ndim != 1 or arr.size == 0:
        raise MarkerResidualGateError(
            f"residuals for {name!r} must be a non-empty 1-D array"
        )
    if bool(np.any(arr < 0.0)):
        raise MarkerResidualGateError(f"residuals for {name!r} must be non-negative")
    return arr, float(np.sqrt(np.mean(arr * arr)))


def _residual_is_degenerate(arr: np.ndarray) -> bool:
    """True when a residual set cannot be a real marker measurement.

    All-zero residuals mean nothing was measured, and a set with fewer distinct
    values than markers means at least two markers coincide, so both score as a
    perfect fit without the gate having observed anything.
    """
    if bool(np.all(arr == 0.0)):
        return True
    return int(np.unique(arr).size) < int(arr.size)


def _marker_counts(declared: object, segments: tuple[str, ...]) -> dict[str, int]:
    """Validate a per-segment marker-count declaration against the segment set.

    Exact cover is required: a positive integer count for every declared segment
    and no count for a segment outside it. A declaration that omits a segment is
    refused rather than ignored, because the omitted segment is exactly the case
    the count exists to catch.
    """
    if isinstance(declared, (str, bytes)) or not isinstance(declared, Mapping):
        raise InertiaNumericHygieneError(
            "expected_marker_counts_m must be a mapping of segment to count"
        )
    counts: dict[str, int] = {}
    for key, value in declared.items():
        if not isinstance(key, str) or not key:
            raise InertiaNumericHygieneError(
                "expected_marker_counts_m keys must be non-empty strings"
            )
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise InertiaNumericHygieneError(
                f"marker count for {key!r} must be an integer, "
                f"got {type(value).__name__}"
            )
        count = int(value)
        if count < 1:
            raise MarkerResidualGateError(f"marker count for {key!r} must be positive")
        counts[key] = count
    for name in segments:
        if name not in counts:
            raise MarkerResidualGateError(
                f"no expected marker count declared for segment {name!r}"
            )
    for name in sorted(counts):
        if name not in segments:
            raise MarkerResidualGateError(
                f"marker count declares unknown segment {name!r}"
            )
    return counts


def _check_policy(policy: MarkerGatePolicy) -> dict[str, float]:
    overall = _scalar(policy.max_overall_rms_m)
    segment = _scalar(policy.max_segment_rms_m)
    peak = _scalar(policy.max_peak_m)
    if overall <= 0.0 or segment <= 0.0 or peak <= 0.0:
        raise MarkerResidualGateError("policy caps must be positive")
    if (
        overall > _MAX_OVERALL_RMS_M
        or segment > _MAX_SEGMENT_RMS_M
        or peak > _MAX_PEAK_M
    ):
        raise MarkerResidualGateError("policy caps exceed non-widening maxima")
    defaults = dict(DEFAULT_EVENT_LIMITS_M)
    event_caps: dict[str, float] = {}
    for key, limit in defaults.items():
        raw = policy.event_max_rms_m.get(key, limit)
        cap = _scalar(raw)
        if cap <= 0.0 or cap > limit:
            raise MarkerResidualGateError(
                f"event cap for {key!r} widened or non-positive"
            )
        event_caps[key] = cap
    for key in policy.event_max_rms_m:
        if key not in defaults:
            _scalar(policy.event_max_rms_m[key])
            raise MarkerResidualGateError(f"unknown swing event: {key!r}")
    return {
        "overall": overall,
        "segment": segment,
        "peak": peak,
        **{f"event:{k}": v for k, v in event_caps.items()},
    }


@dataclass(frozen=True)
class _SegmentResidualStats:
    """Per-segment residual metrics collected once for one gate evaluation."""

    rms: dict[str, float]
    peak: dict[str, float]
    markers: dict[str, int]
    degenerate: dict[str, bool]
    values: list[np.ndarray]


def _declared_cover(
    expected_segments: Sequence[str] | None, infer_expected_segments: bool
) -> tuple[str, ...] | None:
    """Validate the declared segment cover, or the explicit named opt-out.

    An omitted cover is not evidence that no segment is expected, so it raises
    unless ``infer_expected_segments`` was passed as a real bool; declaring a
    cover and opting out at the same time is a contradiction, not a widen.
    """
    if expected_segments is None:
        if not infer_expected_segments:
            raise MarkerResidualGateError(
                "segment coverage is undeclared: pass expected_segments, or opt out "
                "explicitly with infer_expected_segments=True"
            )
        return None
    if isinstance(expected_segments, (str, bytes)) or not isinstance(
        expected_segments, Sequence
    ):
        raise InertiaNumericHygieneError(
            "expected_segments must be a sequence of names"
        )
    expected = tuple(expected_segments)
    if any(not isinstance(n, str) or not n for n in expected) or len(
        set(expected)
    ) != len(expected):
        raise InertiaNumericHygieneError(
            "expected segment names must be non-empty and unique"
        )
    if infer_expected_segments:
        raise InertiaNumericHygieneError(
            "infer_expected_segments is only valid when expected_segments is omitted"
        )
    return expected


def _segment_stats(
    segment_residuals_m: Mapping[str, object],
) -> _SegmentResidualStats:
    """Reduce every segment residual series to its RMS, peak and degeneracy."""
    rms: dict[str, float] = {}
    peak: dict[str, float] = {}
    markers: dict[str, int] = {}
    degenerate: dict[str, bool] = {}
    values: list[np.ndarray] = []
    for name, series in segment_residuals_m.items():
        if not isinstance(name, str) or not name:
            raise InertiaNumericHygieneError("segment names must be non-empty strings")
        arr, seg_rms = _residual_rms(name, series)
        rms[name] = seg_rms
        peak[name] = float(np.max(arr))
        markers[name] = int(arr.size)
        degenerate[name] = _residual_is_degenerate(arr)
        values.append(arr)
    return _SegmentResidualStats(
        rms=rms, peak=peak, markers=markers, degenerate=degenerate, values=values
    )


def _event_stats(event_residuals_m: Mapping[str, object]) -> dict[str, float]:
    """Reduce every swing-event residual series to its RMS, rejecting non-events."""
    defaults = dict(DEFAULT_EVENT_LIMITS_M)
    rms: dict[str, float] = {}
    for name, series in event_residuals_m.items():
        if not isinstance(name, str) or not name:
            raise InertiaNumericHygieneError("event names must be non-empty strings")
        if name not in defaults:
            raise MarkerResidualGateError(f"unknown swing event: {name!r}")
        _, evt_rms = _residual_rms(name, series)
        rms[name] = evt_rms
    return rms


def _segment_failures(
    stats: _SegmentResidualStats,
    counts: Mapping[str, int] | None,
    caps: Mapping[str, float],
) -> list[str]:
    """Collect the per-segment RMS, peak, degeneracy and marker-count tokens."""
    failed: list[str] = []
    for name in sorted(stats.rms):
        if not (stats.rms[name] <= caps["segment"]):
            failed.append(f"SEGMENT_RMS:{name}")
    for name in sorted(stats.peak):
        if not (stats.peak[name] <= caps["peak"]):
            failed.append(f"PEAK_EXCEEDED:{name}")
    for name in sorted(stats.degenerate):
        if stats.degenerate[name]:
            failed.append(f"DEGENERATE_MARKERS:{name}")
    if counts is not None:
        for name in sorted(stats.markers):
            want = counts.get(name)
            if want is None:
                continue
            if stats.markers[name] < want:
                failed.append(f"MISSING_MARKERS:{name}")
            elif stats.markers[name] > want:
                failed.append(f"EXTRA_MARKERS:{name}")
    return failed


def _event_failures(
    evt_rms: Mapping[str, float], caps: Mapping[str, float]
) -> list[str]:
    """Collect the per-event RMS tokens and any omitted declared event."""
    failed: list[str] = []
    for name in sorted(evt_rms):
        if not (evt_rms[name] <= caps[f"event:{name}"]):
            failed.append(f"EVENT_RMS:{name}")
    for name in sorted(dict(DEFAULT_EVENT_LIMITS_M)):
        if name not in evt_rms:
            failed.append(f"MISSING_EVENT:{name}")
    return failed


def _coverage_failures(
    seg_rms: Mapping[str, float], expected: tuple[str, ...] | None
) -> list[str]:
    """Collect the declared-but-absent and reported-but-undeclared segments."""
    if expected is None:
        return []
    failed: list[str] = []
    for name in expected:
        if name not in seg_rms:
            failed.append(f"MISSING_SEGMENT:{name}")
    for name in sorted(seg_rms):
        if name not in expected:
            failed.append(f"UNEXPECTED_SEGMENT:{name}")
    return failed


def evaluate_marker_residual_gate(
    segment_residuals_m: Mapping[str, object],
    event_residuals_m: Mapping[str, object],
    *,
    policy: MarkerGatePolicy | None = None,
    frame_id: str = "z_up_rh",
    unit_system: str = "SI",
    expected_segments: Sequence[str] | None = None,
    expected_marker_counts_m: Mapping[str, int] | None = None,
    infer_expected_segments: bool = False,
) -> MarkerGateVerdict:
    """Per-segment and per-event RMS/peak acceptance gate (NaN-safe).

    Coverage fails closed. Every event in :data:`DEFAULT_EVENT_LIMITS_M` must be
    present; an omitted event is reported as ``MISSING_EVENT:<name>``. The caller
    must declare the segment set in ``expected_segments``, against which missing
    and unexpected segments are reported as ``MISSING_SEGMENT:<name>`` /
    ``UNEXPECTED_SEGMENT:<name>``. An undeclared call raises rather than passing:
    leaving ``expected_segments`` out is not evidence that no segment is
    expected. Only the named opt-out ``infer_expected_segments=True`` makes the
    residual map authoritative, and it must be a real bool so a truthy string
    cannot opt out by accident.

    ``expected_marker_counts_m`` pins how many markers each declared segment
    must report, which is what makes a dropped marker inside a segment visible:
    too few yields ``MISSING_MARKERS:<name>``, too many ``EXTRA_MARKERS:<name>``.

    A segment whose residuals are all zero or repeat a value is not a
    measurement and yields ``DEGENERATE_MARKERS:<name>``; both would otherwise
    score as a perfect fit. Every rule above is an ordinary ``raise`` or a
    verdict token, so an ``-O`` run refuses identically.
    """
    _frame_units(frame_id, unit_system, MarkerResidualGateError)
    if not isinstance(infer_expected_segments, bool):
        raise InertiaNumericHygieneError("infer_expected_segments must be a bool")
    _walk(segment_residuals_m, frozenset(), 0)
    _walk(event_residuals_m, frozenset(), 0)
    if not isinstance(segment_residuals_m, Mapping) or not isinstance(
        event_residuals_m, Mapping
    ):
        raise InertiaNumericHygieneError("residual inputs must be mappings")
    if not segment_residuals_m:
        raise MarkerResidualGateError("segment residuals must be non-empty")
    expected = _declared_cover(expected_segments, infer_expected_segments)
    caps = _check_policy(policy if policy is not None else MarkerGatePolicy())
    declared = expected if expected is not None else tuple(segment_residuals_m)
    counts = (
        _marker_counts(expected_marker_counts_m, declared)
        if expected_marker_counts_m is not None
        else None
    )
    stats = _segment_stats(segment_residuals_m)
    evt_rms = _event_stats(event_residuals_m)
    joined = np.concatenate(stats.values)
    overall = float(np.sqrt(np.mean(joined * joined)))
    failed = (
        _segment_failures(stats, counts, caps)
        + _event_failures(evt_rms, caps)
        + _coverage_failures(stats.rms, expected)
    )
    if not (overall <= caps["overall"]):
        failed.append("OVERALL_RMS")
    failed_t = tuple(failed)
    passed = len(failed_t) == 0
    ensure(passed == (len(failed_t) == 0), "gate biconditional")
    return MarkerGateVerdict(
        passed=passed,
        overall_rms_m=overall,
        segment_rms_m=MappingProxyType(dict(stats.rms)),
        event_rms_m=MappingProxyType(dict(evt_rms)),
        failed_gates=failed_t,
    )
