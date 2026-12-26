"""ZTCF/ZVCF control sensitivity and l2 trust-region perturbation envelope (#14559).

SHOW-C3 may apply a spline-torque perturbation only when both
``step_accepted`` and ``delivery_targets_met`` are true. The former reports
rho-based trust-region acceptance; the latter independently reports whether
delivery still hits the straight target at the matched speed.

Per ADR-0062 / #14497 ``ztcf/1`` is drift and ``zvcf/2`` control, so
``control_operator_hb`` is the caller's same-branch ``H @ B`` (Z-up
right-handed, SI). Guards raise typed ``ContractViolationError`` subclasses
because ``contracts.require`` disables itself under ``python -O``.
"""

from __future__ import annotations

from dataclasses import asdict, astuple, dataclass, fields, replace
import hashlib
import hmac
import json
import math
import re
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.contracts import ContractViolationError

SCHEMA = "ztcf_zvcf_perturbation_envelope/v1"
ZTCF_TAG = "ztcf/1"
ZVCF_TAG = "zvcf/2"
FRAME_ID = "z_up_rh"
UNITS = "SI"
ZERO_TOL = 1e-12
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


class PerturbationEnvelopeError(ContractViolationError, ValueError):
    """Base class for perturbation-envelope contract violations."""

    def __init__(self, message: str, value: object = None) -> None:
        super().__init__("pre-condition", message, value)


class PerturbationEnvelopeHygieneError(PerturbationEnvelopeError):
    """A raw input broke type, finiteness, shape, frame or unit rules."""


class ZvcfDecompositionContractError(PerturbationEnvelopeError):
    """The ZTCF/ZVCF tags or their affine closure are invalid."""


class TrustRegionViolationError(PerturbationEnvelopeError):
    """The torque step leaves the l2 trust-region ball."""


@dataclass(frozen=True, slots=True)
class DeliveryStateDegMps:
    """Delivery face/path/AoA in degrees with clubhead speed in m/s."""

    face_deg: float
    path_deg: float
    aoa_deg: float
    clubhead_speed_mps: float


@dataclass(frozen=True, slots=True)
class DeliveryTargetDeg:
    """Straight-target face/path/AoA in degrees for the matched speed."""

    face_deg: float
    path_deg: float
    aoa_deg: float


@dataclass(frozen=True, slots=True)
class PerturbationEnvelopeConfig:
    """Trust-region schedule and delivery tolerances for one evaluation."""

    # Defaults mirror TrustRegionConfig in show_c3_trust_region_step.py so the
    # two gates cannot disagree on rho thresholds or radius schedule (#17458).
    eta_accept: float = 0.25
    eta_expand: float = 0.75
    shrink_factor: float = 0.25
    expand_factor: float = 2.0
    boundary_ratio: float = 0.90
    min_radius_nm: float = 1e-4
    max_radius_nm: float = 50.0
    n_probes: int = 16
    speed_atol_mps: float = 0.5
    face_atol_deg: float = 0.5
    path_atol_deg: float = 1.5
    aoa_atol_deg: float = 1.0


@dataclass(frozen=True, slots=True)
class PerturbationEnvelopeInput:
    """Caller-supplied decomposition, torque step and delivery state."""

    a_ztcf_rad_s2: ArrayLike
    a_zvcf_base_rad_s2: ArrayLike
    a_full_base_rad_s2: ArrayLike
    control_operator_hb: ArrayLike
    delta_tau_nm: ArrayLike
    matched_delivery: DeliveryStateDegMps
    candidate_delivery: DeliveryStateDegMps
    target_delivery: DeliveryTargetDeg
    trust_radius_nm: float
    actual_reduction: float
    predicted_reduction: float
    seed: int
    ztcf_id: str = ZTCF_TAG
    zvcf_id: str = ZVCF_TAG
    frame_id: str = FRAME_ID
    units: str = UNITS


@dataclass(frozen=True, slots=True)
class PerturbationEnvelopeReportV1:
    """Machine-readable verdict for one trust-region perturbation step."""

    ztcf_id: str
    zvcf_id: str
    frame_id: str
    units: str
    seed: int
    affine_closure_err: float
    delta_tau_l2_nm: float
    delta_a_zvcf_rad_s2: NDArray[np.float64]
    control_sensitivity_ratio: float
    probe_max_zvcf_norm: float
    rho: float
    step_decision: str
    step_accepted: bool
    next_trust_radius_nm: float
    delivery_targets_met: bool
    input_fingerprint_sha256: str
    receipt_sha256: str


_Err = type[PerturbationEnvelopeError]
_PE = PerturbationEnvelopeError
_HYG = PerturbationEnvelopeHygieneError
_ZVC = ZvcfDecompositionContractError
_TRV = TrustRegionViolationError


def _check(ok: bool, error: _Err, message: str, value: object = None) -> None:
    """Raise ``error`` unless ``ok``; stays active under ``python -O`` too."""
    if not ok:
        raise error(message, value)


def _raw_scalar(value: ArrayLike, name: str) -> float:
    """Return a finite real scalar, rejecting bool, non-real and non-finite."""
    _check(not isinstance(value, (bool, np.bool_)), _HYG, f"{name} must not be bool")
    array = np.asarray(value)
    _check(array.ndim == 0 and array.dtype.kind in "iuf", _HYG, f"{name} real", array)
    scalar = float(array)
    _check(math.isfinite(scalar), _HYG, f"{name} must be finite", scalar)
    return scalar


def _finite_array(value: ArrayLike, ndim: int, name: str) -> NDArray[np.float64]:
    """Return a fresh finite float64 copy of ``value`` with rank ``ndim``."""
    array = np.asarray(value)
    ok = array.ndim == ndim and array.dtype.kind in "iuf"
    _check(ok, _HYG, f"{name} must be a real {ndim}-D array", array)
    floats = np.array(array, dtype=np.float64, copy=True)
    _check(bool(np.all(np.isfinite(floats))), _HYG, f"{name} must be finite")
    return floats


def _seed_value(value: object) -> int:
    """Return ``value`` as a non-bool seed in ``[0, 2**63 - 1]``."""
    ok = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
    seed = int(cast(int, value)) if ok else -1
    _check(ok and 0 <= seed <= 2**63 - 1, _HYG, "seed must be an int in range", value)
    return seed


#: Canonical #14559 delivery ceilings; a config may narrow but never widen.
_TOLERANCE_CEILINGS = {
    "face_atol_deg": 0.5,
    "path_atol_deg": 1.5,
    "aoa_atol_deg": 1.0,
    "speed_atol_mps": 0.5,
}


def _validated_config(cfg: PerturbationEnvelopeConfig) -> PerturbationEnvelopeConfig:
    """Return ``cfg`` once its ordering, positivity and types hold."""
    names = (
        "eta_accept",
        "eta_expand",
        "shrink_factor",
        "expand_factor",
        "boundary_ratio",
        "min_radius_nm",
        "max_radius_nm",
    )
    accept, expand, shrink, grown, boundary, low, high = (
        _raw_scalar(getattr(cfg, n), n) for n in names
    )
    _check(0.0 < accept < expand < 1.0, _HYG, "need 0 < eta_accept < eta_expand < 1")
    _check(
        0.0 < shrink < 1.0 < grown,
        _HYG,
        "need 0 < shrink_factor < 1 < expand_factor",
    )
    _check(0.0 < boundary <= 1.0, _HYG, "need 0 < boundary_ratio <= 1", boundary)
    _check(0.0 < low <= high, _HYG, "need 0 < min_radius_nm <= max_radius_nm")
    probes = cfg.n_probes
    ok = isinstance(probes, (int, np.integer)) and not isinstance(probes, bool)
    _check(ok and int(probes) >= 1, _HYG, "n_probes must be an int >= 1", probes)
    for field, ceiling in _TOLERANCE_CEILINGS.items():
        value = _raw_scalar(getattr(cfg, field), field)
        _check(
            0.0 < value <= ceiling,
            _HYG,
            f"{field} must be in (0, {ceiling}] (non-widening ceiling)",
            value,
        )
    return cfg


_Delivery = DeliveryStateDegMps | DeliveryTargetDeg


def _scalars(state: _Delivery, prefix: str) -> tuple:
    """Return ``state``'s scalars validated as finite reals, labelled by field."""
    names = (f.name for f in fields(state))
    pairs = zip(names, astuple(state), strict=True)
    return tuple(_raw_scalar(value, f"{prefix}_{n}") for n, value in pairs)


def _ball_probes(nu: int, radius: float, count: int, seed: int) -> NDArray[np.float64]:
    """Draw ``count`` points inside the l2 ball of ``radius`` from a private PCG64."""
    rng = np.random.Generator(np.random.PCG64(seed))
    directions = rng.standard_normal((count, nu))
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    unit = directions / np.where(norms > 0.0, norms, 1.0)
    radial = rng.uniform(0.0, 1.0, size=count) ** (1.0 / nu)
    return np.asarray(unit * (radial * radius)[:, None], dtype=np.float64)


def _digest(report: PerturbationEnvelopeReportV1) -> str:
    """Return the SHA-256 hex digest of the report's canonical RFC-8259 payload.

    ``float(v) + 0.0`` maps ``-0.0`` to ``+0.0``, so the digest ignores the
    zero sign, and the digest field is itself excluded from the payload.
    """
    payload = asdict(report)
    del payload["receipt_sha256"]
    payload["schema"] = SCHEMA
    payload["delta_a_zvcf_rad_s2"] = [
        float(v) + 0.0 for v in report.delta_a_zvcf_rad_s2
    ]
    normed = {
        k: (float(v) + 0.0 if isinstance(v, float) else v) for k, v in payload.items()
    }
    blob = json.dumps(normed, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _decide(
    rho: float, cfg: PerturbationEnvelopeConfig, radius: float, step_l2: float
) -> tuple:
    """Classify by ``rho`` exactly as the SHOW-C3 step gate does.

    Expand only when ``rho > eta_expand`` and the step sits at the ball
    boundary (``step_l2 >= boundary_ratio * radius``); accept at
    ``rho >= eta_accept``; otherwise reject and shrink by ``shrink_factor``.
    """
    if rho > cfg.eta_expand and step_l2 >= cfg.boundary_ratio * radius:
        decision, grown = "ACCEPT_EXPAND", radius * cfg.expand_factor
    elif rho >= cfg.eta_accept:
        decision, grown = "ACCEPT_KEEP", radius
    else:
        decision, grown = "REJECT_SHRINK", radius * cfg.shrink_factor
    return decision, float(min(max(grown, cfg.min_radius_nm), cfg.max_radius_nm))


def _canon_floats(value: object) -> object:
    """Map ``-0.0`` to ``+0.0`` recursively for a canonical digest payload."""
    if isinstance(value, float):
        return value + 0.0
    if isinstance(value, np.ndarray):
        return [float(v) + 0.0 for v in value.ravel(order="C")]
    if isinstance(value, list):
        return [_canon_floats(v) for v in value]
    if isinstance(value, dict):
        return {k: _canon_floats(v) for k, v in value.items()}
    return value


@dataclass(frozen=True, slots=True)
class _ValidatedStep:
    """Shape-checked arrays and finite scalars of one caller step."""

    a_ztcf: NDArray[np.float64]
    a_zvcf: NDArray[np.float64]
    a_full: NDArray[np.float64]
    hb: NDArray[np.float64]
    delta_tau: NDArray[np.float64]
    radius: float
    actual: float
    predicted: float
    seed: int


@dataclass(frozen=True, slots=True)
class _Deliveries:
    """Validated matched/candidate/target scalars, each in field order."""

    matched: tuple
    candidate: tuple
    target: tuple


def _validated_step(
    inp: PerturbationEnvelopeInput, cfg: PerturbationEnvelopeConfig
) -> _ValidatedStep:
    """Return arrays and scalars once shapes and configured radius bounds hold."""
    seed = _seed_value(inp.seed)
    radius = _raw_scalar(inp.trust_radius_nm, "trust_radius_nm")
    _check(
        cfg.min_radius_nm <= radius <= cfg.max_radius_nm,
        _HYG,
        "trust_radius_nm outside [min_radius_nm, max_radius_nm]",
        radius,
    )
    actual = _raw_scalar(inp.actual_reduction, "actual_reduction")
    predicted = _raw_scalar(inp.predicted_reduction, "predicted_reduction")
    _check(predicted > 0.0, _HYG, "predicted_reduction must be > 0", predicted)

    a_ztcf = _finite_array(inp.a_ztcf_rad_s2, 1, "a_ztcf_rad_s2")
    a_zvcf = _finite_array(inp.a_zvcf_base_rad_s2, 1, "a_zvcf_base_rad_s2")
    a_full = _finite_array(inp.a_full_base_rad_s2, 1, "a_full_base_rad_s2")
    nv = a_ztcf.shape[0]
    same = nv >= 1 and a_zvcf.shape == (nv,) and a_full.shape == (nv,)
    _check(same, _HYG, "a_ztcf/a_zvcf_base/a_full_base need one (nv,) shape", nv)
    delta_tau = _finite_array(inp.delta_tau_nm, 1, "delta_tau_nm")
    nu = delta_tau.shape[0]
    _check(nu >= 1, _HYG, "delta_tau_nm must be non-empty", nu)
    hb = _finite_array(inp.control_operator_hb, 2, "control_operator_hb")
    _check(hb.shape == (nv, nu), _HYG, "control_operator_hb must be (nv, nu)")
    return _ValidatedStep(
        a_ztcf, a_zvcf, a_full, hb, delta_tau, radius, actual, predicted, seed
    )


def _deliveries(inp: PerturbationEnvelopeInput) -> _Deliveries:
    """Return the matched, candidate and target scalars, each rank-checked."""
    return _Deliveries(
        _scalars(inp.matched_delivery, "matched"),
        _scalars(inp.candidate_delivery, "cand"),
        _scalars(inp.target_delivery, "target"),
    )


def _closure_and_ball(step: _ValidatedStep) -> tuple:
    """Return the affine-closure error and the step's l2 norm, or raise."""
    closure_err = float(np.max(np.abs((step.a_ztcf + step.a_zvcf) - step.a_full)))
    scale = max(1.0, float(np.max(np.abs(step.a_full))))
    _check(closure_err <= ZERO_TOL * scale, _ZVC, "closure breach", closure_err)
    step_l2 = float(np.linalg.norm(step.delta_tau))
    _check(
        step_l2 <= step.radius + ZERO_TOL * max(1.0, step.radius),
        _TRV,
        "step leaves the ball",
        step_l2,
    )
    return closure_err, step_l2


def _delivery_met(deliveries: _Deliveries, cfg: PerturbationEnvelopeConfig) -> bool:
    """Return whether the candidate still hits the target inside every tolerance."""
    m_face, _m_path, _m_aoa, m_speed = deliveries.matched
    c_face, c_path, c_aoa, c_speed = deliveries.candidate
    t_face, t_path, t_aoa = deliveries.target
    return (
        abs(c_face - t_face) <= cfg.face_atol_deg
        and abs(c_path - t_path) <= cfg.path_atol_deg
        and abs(c_aoa - t_aoa) <= cfg.aoa_atol_deg
        and abs(c_speed - m_speed) <= cfg.speed_atol_mps
    )


def _input_fingerprint(
    inp: PerturbationEnvelopeInput,
    step: _ValidatedStep,
    deliveries: _Deliveries,
    cfg: PerturbationEnvelopeConfig,
) -> str:
    """SHA-256 over the validated inputs and config (not just the verdict)."""
    payload = _canon_floats(
        {
            "schema": SCHEMA,
            "ztcf_id": inp.ztcf_id,
            "zvcf_id": inp.zvcf_id,
            "frame_id": inp.frame_id,
            "units": inp.units,
            "seed": step.seed,
            "a_ztcf_rad_s2": step.a_ztcf,
            "a_zvcf_base_rad_s2": step.a_zvcf,
            "a_full_base_rad_s2": step.a_full,
            "control_operator_hb": list(step.hb),
            "delta_tau_nm": step.delta_tau,
            "matched_delivery": list(deliveries.matched),
            "candidate_delivery": list(deliveries.candidate),
            "target_delivery": list(deliveries.target),
            "trust_radius_nm": step.radius,
            "actual_reduction": step.actual,
            "predicted_reduction": step.predicted,
            "config": asdict(cfg),
        }
    )
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def evaluate_perturbation_envelope(
    inp: PerturbationEnvelopeInput,
    config: PerturbationEnvelopeConfig | None = None,
) -> PerturbationEnvelopeReportV1:
    """Evaluate one ZTCF/ZVCF torque step against trust region and delivery gate.

    ``step_accepted`` reflects only the rho-based ``step_decision``.
    ``delivery_targets_met`` independently checks delivery tolerances. Callers
    must require both flags before applying the perturbation.
    """
    cfg = _validated_config(PerturbationEnvelopeConfig() if config is None else config)
    _check(inp.frame_id == FRAME_ID, _HYG, "frame_id must be z_up_rh", inp.frame_id)
    _check(inp.units == UNITS, _HYG, "units must be SI", inp.units)
    _check(inp.ztcf_id == ZTCF_TAG, _ZVC, "ztcf_id must be ztcf/1", inp.ztcf_id)
    _check(inp.zvcf_id == ZVCF_TAG, _ZVC, "zvcf_id must be zvcf/2", inp.zvcf_id)
    step = _validated_step(inp, cfg)
    closure_err, step_l2 = _closure_and_ball(step)

    delta_a = np.asarray(step.hb @ step.delta_tau, dtype=np.float64)
    delta_a.setflags(write=False)
    denom = (
        float(np.linalg.norm(step.a_ztcf)) + float(np.linalg.norm(step.a_zvcf)) + 1e-12
    )
    ratio = float(np.linalg.norm(delta_a)) / denom
    nu = step.delta_tau.shape[0]
    probes = _ball_probes(nu, step.radius, int(cfg.n_probes), step.seed)
    probe_max = float(np.max(np.linalg.norm(probes @ step.hb.T, axis=1)))
    rho = step.actual / step.predicted
    decision, next_radius = _decide(rho, cfg, step.radius, step_l2)

    deliveries = _deliveries(inp)
    met = _delivery_met(deliveries, cfg)
    fingerprint = _input_fingerprint(inp, step, deliveries, cfg)

    # Field order mirrors PerturbationEnvelopeReportV1; the digest is added below.
    draft = PerturbationEnvelopeReportV1(
        inp.ztcf_id,
        inp.zvcf_id,
        inp.frame_id,
        inp.units,
        step.seed,
        closure_err,
        step_l2,
        delta_a,
        ratio,
        probe_max,
        rho,
        decision,
        decision != "REJECT_SHRINK",
        next_radius,
        bool(met),
        fingerprint,
        "",
    )
    report = replace(draft, receipt_sha256=_digest(draft))

    _check(report.step_accepted == (decision != "REJECT_SHRINK"), _PE, "verdict drift")
    _check(cfg.min_radius_nm <= next_radius <= cfg.max_radius_nm, _PE, "radius clamp")
    _check(min(ratio, probe_max) >= 0.0, _PE, "ratio/probe norm must be >= 0")
    _check(verify_envelope_receipt_sha256(report), _PE, "receipt must verify")
    return report


def verify_envelope_receipt_sha256(report: PerturbationEnvelopeReportV1) -> bool:
    """Recompute the canonical digest and compare it in constant time.

    The verdict comes from the report's current field values, never from state
    it carries, so a forged or copied digest fails.
    """
    try:
        expected = _digest(report)
    except (TypeError, ValueError):
        return False
    digest = report.receipt_sha256
    if not isinstance(digest, str) or _SHA256_HEX.fullmatch(digest) is None:
        return False
    return hmac.compare_digest(expected, digest)
