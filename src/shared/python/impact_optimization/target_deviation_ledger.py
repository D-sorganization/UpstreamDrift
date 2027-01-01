"""Trust-region target-deviation and constraint ledger for matched-swing optimization.

Scoped boundary (SHOW-C3, #14559): complements :class:`TrustRegionTargetReport`
(which reports mph and 2-D spline-knot optimizer runs) with an SI (``m/s``,
``N*m``), 1-D torque-vector, RFC-8259 SHA-256 receipt evaluator.
Exported through :mod:`src.shared.python.impact_optimization` and reuses
:class:`ImpactTarget`, :class:`ImpactTolerance`, :func:`impact_errors_deg`,
:func:`within_tolerance`, and the SHOW-C3 binding definitions
:func:`box_bound_bindings` / :func:`trust_region_binding` from
:mod:`trust_region_acceptance`.

The digest is an unkeyed integrity checksum, not a signature.  It binds the
outputs *and* an ``input_sha256`` fingerprint of every input (states, target
angles and tolerances, both torque vectors, box bounds, trust radius and atols).
The record carries the applied tolerances and trust radius, so
:func:`verify_ledger_sha256` re-derives both verdicts from the record alone;
:func:`verify_ledger_inputs` re-evaluates from the claimed inputs.
"""

from __future__ import annotations

import hmac
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.impact_optimization._ledger_validation import (
    _CANONICAL_FRAME_ID,
    EMPTY_SHA256,
    TargetDeviationContractError,
    _canonical_ledger_sha256,
    _ensure,
    _l2_norm_scaled,
    _norm_f64,
    _require,
    _require_active_bounds,
    _require_bool,
    _require_f64_1d,
    _require_f64_scalar,
    _require_frame_id,
    _require_seed,
    _require_sha256_hex,
    _set_fields,
)
from src.shared.python.impact_optimization.impact_target import ImpactTarget
from src.shared.python.impact_optimization.trajectory_optimiser import (
    ImpactTolerance,
    impact_errors_deg,
    within_tolerance,
)
from src.shared.python.impact_optimization.trust_region_acceptance import (
    box_bound_bindings,
    trust_region_binding,
)
from src.shared.python.impact_parameters.extract import MPS_TO_MPH as _MPS_TO_MPH

MAX_BOUND_ATOL_NM: float = 1e-6
_CANONICAL_ANGLE_TOL: ImpactTolerance = ImpactTolerance()
_MAX_SPEED_ATOL_MPS: float = 0.5


@dataclass(slots=True)
class _MeasuredDelivery:
    """Internal ``MeasuredImpact`` view for facade angle/tolerance helpers."""

    face_deg: float | None
    path_deg: float | None
    aoa_deg: float
    speed_mph: float
    strike_offset_x_m: float | None = None
    strike_offset_y_m: float | None = None


@dataclass(frozen=True, slots=True)
class DeliveryState:
    """Clubhead delivery state in degrees and m/s."""

    face_deg: float
    path_deg: float
    aoa_deg: float
    clubhead_speed_mps: float

    def __post_init__(self) -> None:
        _set_fields(
            self,
            face_deg=_require_f64_scalar(self.face_deg, "face_deg"),
            path_deg=_require_f64_scalar(self.path_deg, "path_deg"),
            aoa_deg=_require_f64_scalar(self.aoa_deg, "aoa_deg"),
            clubhead_speed_mps=_require_f64_scalar(
                self.clubhead_speed_mps, "clubhead_speed_mps", lo=0.0, lo_inc=False
            ),
        )

    def _as_measured_impact(self) -> _MeasuredDelivery:
        """Return a ``MeasuredImpact``-compatible projection for shared helpers."""
        return _MeasuredDelivery(
            face_deg=self.face_deg,
            path_deg=self.path_deg,
            aoa_deg=self.aoa_deg,
            speed_mph=_require_f64_scalar(
                self.clubhead_speed_mps * _MPS_TO_MPH,
                "clubhead_speed_mph",
                lo=0.0,
                lo_inc=False,
            ),
        )


@dataclass(frozen=True, slots=True)
class TargetDeliverySpec:
    """Target delivery angles and non-widening acceptance tolerances."""

    face_deg: float
    path_deg: float
    aoa_deg: float
    face_atol_deg: float = _CANONICAL_ANGLE_TOL.face_deg
    path_atol_deg: float = _CANONICAL_ANGLE_TOL.path_deg
    aoa_atol_deg: float = _CANONICAL_ANGLE_TOL.aoa_deg
    speed_atol_mps: float = _MAX_SPEED_ATOL_MPS

    def __post_init__(self) -> None:
        _set_fields(
            self,
            face_deg=_require_f64_scalar(self.face_deg, "face_deg"),
            path_deg=_require_f64_scalar(self.path_deg, "path_deg"),
            aoa_deg=_require_f64_scalar(self.aoa_deg, "aoa_deg"),
            face_atol_deg=_require_f64_scalar(
                self.face_atol_deg,
                "face_atol_deg",
                lo=0.0,
                hi=_CANONICAL_ANGLE_TOL.face_deg,
                lo_inc=False,
            ),
            path_atol_deg=_require_f64_scalar(
                self.path_atol_deg,
                "path_atol_deg",
                lo=0.0,
                hi=_CANONICAL_ANGLE_TOL.path_deg,
                lo_inc=False,
            ),
            aoa_atol_deg=_require_f64_scalar(
                self.aoa_atol_deg,
                "aoa_atol_deg",
                lo=0.0,
                hi=_CANONICAL_ANGLE_TOL.aoa_deg,
                lo_inc=False,
            ),
            speed_atol_mps=_require_f64_scalar(
                self.speed_atol_mps,
                "speed_atol_mps",
                lo=0.0,
                hi=_MAX_SPEED_ATOL_MPS,
                lo_inc=False,
            ),
        )

    def to_impact_target(self) -> ImpactTarget:
        """Bridge angle targets to the canonical ``ImpactTarget`` facade type."""
        return ImpactTarget(
            face_deg=self.face_deg, path_deg=self.path_deg, aoa_deg=self.aoa_deg
        )

    def to_impact_tolerance(self) -> ImpactTolerance:
        """Bridge angle tolerances to the canonical ``ImpactTolerance`` facade type."""
        return ImpactTolerance(
            face_deg=self.face_atol_deg,
            path_deg=self.path_atol_deg,
            aoa_deg=self.aoa_atol_deg,
        )


@dataclass(frozen=True, slots=True)
class TorqueBoundSpec:
    """Box torque bounds and L2 trust-region radius specification."""

    tau_min_nm: np.ndarray
    tau_max_nm: np.ndarray
    trust_region_radius_nm: float
    bound_atol_nm: float = 1e-9
    trust_region_atol_nm: float = 1e-9

    def __post_init__(self) -> None:
        tau_min = _require_f64_1d(self.tau_min_nm, "tau_min_nm")
        tau_max = _require_f64_1d(self.tau_max_nm, "tau_max_nm")
        _require(
            tau_min.shape == tau_max.shape,
            f"Shape mismatch: {tau_min.shape} vs {tau_max.shape}",
        )
        _require(
            bool(np.all(tau_min < tau_max)), "tau_min_nm must be strictly < tau_max_nm"
        )
        tr_radius = _require_f64_scalar(
            self.trust_region_radius_nm,
            "trust_region_radius_nm",
            lo=0.0,
            lo_inc=False,
        )
        bound_atol = _require_f64_scalar(
            self.bound_atol_nm,
            "bound_atol_nm",
            lo=0.0,
            hi=MAX_BOUND_ATOL_NM,
            lo_inc=True,
        )
        tr_atol = _require_f64_scalar(
            self.trust_region_atol_nm,
            "trust_region_atol_nm",
            lo=0.0,
            hi=MAX_BOUND_ATOL_NM,
            lo_inc=True,
        )
        _require(
            bool(np.all(tau_min + 2.0 * bound_atol < tau_max)),
            "tau_max_nm - tau_min_nm must exceed 2 * bound_atol_nm",
        )
        _require(
            tr_radius > tr_atol,
            "trust_region_radius_nm must exceed trust_region_atol_nm",
        )
        _set_fields(
            self,
            tau_min_nm=tau_min,
            tau_max_nm=tau_max,
            trust_region_radius_nm=tr_radius,
            bound_atol_nm=bound_atol,
            trust_region_atol_nm=tr_atol,
        )


def _require_tolerances(
    fields: Any,
) -> tuple[tuple[float, float, float, float], float, float]:
    """Validate recorded applied tolerances (non-widening) and the trust radius."""

    def tol(name: str, hi: float) -> float:
        return _require_f64_scalar(
            getattr(fields, name), name, lo=0.0, hi=hi, lo_inc=False
        )

    atols = (
        tol("face_atol_deg", _CANONICAL_ANGLE_TOL.face_deg),
        tol("path_atol_deg", _CANONICAL_ANGLE_TOL.path_deg),
        tol("aoa_atol_deg", _CANONICAL_ANGLE_TOL.aoa_deg),
        tol("speed_atol_mps", _MAX_SPEED_ATOL_MPS),
    )
    tr_atol = _require_f64_scalar(
        fields.trust_region_atol_nm,
        "trust_region_atol_nm",
        lo=0.0,
        hi=MAX_BOUND_ATOL_NM,
    )
    radius = _require_f64_scalar(
        fields.trust_region_radius_nm, "trust_region_radius_nm", lo=tr_atol
    )
    _require(radius > tr_atol, "trust_region_radius_nm must exceed its atol")
    return atols, radius, tr_atol


def _require_verdict_consistency(
    errors: tuple[float, float, float, float],
    targets_met: bool,
    deviation_l2_nm: float,
    trust_region_active: bool,
    applied: tuple[tuple[float, float, float, float], float, float],
) -> None:
    """Re-derive both verdicts from the recorded applied tolerances and radius."""
    atols, radius, tr_atol = applied
    within = all(abs(err) <= atol for err, atol in zip(errors, atols, strict=True))
    _require(
        targets_met is within,
        f"targets_met={targets_met} contradicts the recorded applied tolerances",
    )
    _require(
        deviation_l2_nm <= radius + tr_atol,
        "deviation_l2_nm exceeds the recorded trust_region_radius_nm",
    )
    _require(
        trust_region_active is trust_region_binding(deviation_l2_nm, radius, tr_atol),
        f"trust_region_active={trust_region_active} contradicts the recorded radius",
    )


@dataclass(frozen=True, slots=True)
class TargetDeviationLedger:
    """Immutable checksummed ledger of target errors and constraint status.

    ``seed`` is a caller-supplied provenance tag: it is recorded and hashed but
    the evaluation is deterministic and never draws from it.
    """

    seed: int
    frame_id: str
    face_err_deg: float
    path_err_deg: float
    aoa_err_deg: float
    speed_delta_mps: float
    targets_met: bool
    deviation_l2_nm: float
    active_torque_bounds: tuple[tuple[str, int], ...]
    trust_region_active: bool
    input_sha256: str
    face_atol_deg: float
    path_atol_deg: float
    aoa_atol_deg: float
    speed_atol_mps: float
    trust_region_radius_nm: float
    trust_region_atol_nm: float
    ledger_sha256: str

    def __post_init__(self) -> None:
        face_err_deg = _require_f64_scalar(self.face_err_deg, "face_err_deg")
        path_err_deg = _require_f64_scalar(self.path_err_deg, "path_err_deg")
        aoa_err_deg = _require_f64_scalar(self.aoa_err_deg, "aoa_err_deg")
        speed_delta_mps = _require_f64_scalar(self.speed_delta_mps, "speed_delta_mps")
        targets_met = _require_bool(self.targets_met, "targets_met")
        deviation_l2_nm = _require_f64_scalar(
            self.deviation_l2_nm, "deviation_l2_nm", lo=0.0, lo_inc=True
        )
        trust_region_active = _require_bool(
            self.trust_region_active, "trust_region_active"
        )
        applied = _require_tolerances(self)
        _require_verdict_consistency(
            (face_err_deg, path_err_deg, aoa_err_deg, speed_delta_mps),
            targets_met,
            deviation_l2_nm,
            trust_region_active,
            applied,
        )
        (face_atol, path_atol, aoa_atol, speed_atol), radius, tr_atol = applied
        _set_fields(
            self,
            seed=_require_seed(self.seed),
            frame_id=_require_frame_id(self.frame_id),
            face_err_deg=face_err_deg,
            path_err_deg=path_err_deg,
            aoa_err_deg=aoa_err_deg,
            speed_delta_mps=speed_delta_mps,
            targets_met=targets_met,
            deviation_l2_nm=deviation_l2_nm,
            active_torque_bounds=_require_active_bounds(self.active_torque_bounds),
            trust_region_active=trust_region_active,
            input_sha256=_require_sha256_hex(self.input_sha256, "input_sha256"),
            face_atol_deg=face_atol,
            path_atol_deg=path_atol,
            aoa_atol_deg=aoa_atol,
            speed_atol_mps=speed_atol,
            trust_region_radius_nm=radius,
            trust_region_atol_nm=tr_atol,
            ledger_sha256=_require_sha256_hex(self.ledger_sha256),
        )


_PAYLOAD_FLOATS: tuple[str, ...] = (
    "face_err_deg",
    "path_err_deg",
    "aoa_err_deg",
    "speed_delta_mps",
    "deviation_l2_nm",
    "face_atol_deg",
    "path_atol_deg",
    "aoa_atol_deg",
    "speed_atol_mps",
    "trust_region_radius_nm",
    "trust_region_atol_nm",
)


def _ledger_payload(fields: Any) -> dict[str, Any]:
    """Build the canonical hashed payload from every ledger field but the digest.

    ``fields`` is a ledger or a ``Mapping`` of its field names.
    """
    get = fields.__getitem__ if isinstance(fields, dict) else fields.__getattribute__
    payload: dict[str, Any] = {name: _norm_f64(get(name)) for name in _PAYLOAD_FLOATS}
    payload.update(
        active_torque_bounds=[[kind, idx] for kind, idx in get("active_torque_bounds")],
        frame_id=get("frame_id"),
        input_sha256=get("input_sha256"),
        seed=get("seed"),
        targets_met=get("targets_met"),
        trust_region_active=get("trust_region_active"),
    )
    return payload


def _state_payload(state: DeliveryState) -> list[float]:
    return [state.face_deg, state.path_deg, state.aoa_deg, state.clubhead_speed_mps]


def _require_ledger_input_types(
    matched: DeliveryState,
    candidate: DeliveryState,
    target: TargetDeliverySpec,
    bounds: TorqueBoundSpec,
) -> None:
    """Precondition shared by every ledger entry point: inputs have exact types.

    Raises ``TargetDeviationContractError`` naming the first mistyped input.
    """
    _require(isinstance(matched, DeliveryState), "matched must be DeliveryState")
    _require(isinstance(candidate, DeliveryState), "candidate must be DeliveryState")
    _require(
        isinstance(target, TargetDeliverySpec), "target must be TargetDeliverySpec"
    )
    _require(isinstance(bounds, TorqueBoundSpec), "bounds must be TorqueBoundSpec")


def ledger_input_sha256(
    matched: DeliveryState,
    candidate: DeliveryState,
    target: TargetDeliverySpec,
    tau_fit_nm: np.ndarray,
    tau_opt_nm: np.ndarray,
    bounds: TorqueBoundSpec,
) -> str:
    """Canonical SHA-256 fingerprint of every input the ledger verdicts depend on."""
    _require_ledger_input_types(matched, candidate, target, bounds)
    return _canonical_ledger_sha256(
        {
            "schema": "target_deviation_ledger.inputs/v1",
            "matched": _state_payload(matched),
            "candidate": _state_payload(candidate),
            "target": [
                target.face_deg,
                target.path_deg,
                target.aoa_deg,
                target.face_atol_deg,
                target.path_atol_deg,
                target.aoa_atol_deg,
                target.speed_atol_mps,
            ],
            "tau_fit_nm": _require_f64_1d(tau_fit_nm, "tau_fit_nm").tolist(),
            "tau_opt_nm": _require_f64_1d(tau_opt_nm, "tau_opt_nm").tolist(),
            "tau_min_nm": bounds.tau_min_nm.tolist(),
            "tau_max_nm": bounds.tau_max_nm.tolist(),
            "trust_region": [
                bounds.trust_region_radius_nm,
                bounds.bound_atol_nm,
                bounds.trust_region_atol_nm,
            ],
        }
    )


_FAIL_CLOSED = (
    TargetDeviationContractError,
    TypeError,
    ValueError,
    AttributeError,
    OverflowError,
)


def verify_ledger_sha256(ledger: TargetDeviationLedger) -> bool:
    """Verify a ledger's digest and re-derived verdicts in constant time (fail-closed).

    Confirms the record is self-consistent under its recorded applied tolerances
    and radius.  It cannot confirm the record describes particular inputs; use
    :func:`verify_ledger_inputs` for that.
    """
    if not isinstance(ledger, TargetDeviationLedger):
        return False
    try:
        _require_seed(ledger.seed)
        _require_frame_id(ledger.frame_id)
        _require_sha256_hex(ledger.input_sha256, "input_sha256")
        errors = (
            _require_f64_scalar(ledger.face_err_deg, "face_err_deg"),
            _require_f64_scalar(ledger.path_err_deg, "path_err_deg"),
            _require_f64_scalar(ledger.aoa_err_deg, "aoa_err_deg"),
            _require_f64_scalar(ledger.speed_delta_mps, "speed_delta_mps"),
        )
        targets_met = _require_bool(ledger.targets_met, "targets_met")
        deviation_l2_nm = _require_f64_scalar(
            ledger.deviation_l2_nm, "deviation_l2_nm", lo=0.0, lo_inc=True
        )
        _require_active_bounds(ledger.active_torque_bounds)
        tr_active = _require_bool(ledger.trust_region_active, "trust_region_active")
        _require_verdict_consistency(
            errors, targets_met, deviation_l2_nm, tr_active, _require_tolerances(ledger)
        )
        digest = _require_sha256_hex(ledger.ledger_sha256)
        expected = _canonical_ledger_sha256(_ledger_payload(ledger))
        return hmac.compare_digest(digest, expected)
    except _FAIL_CLOSED:
        return False


def _require_tau_within_box(
    vec: np.ndarray, name: str, bounds: TorqueBoundSpec
) -> None:
    """Require a torque vector inside the box, widened only by ``bound_atol_nm``."""
    _require(
        bool(np.all(vec >= bounds.tau_min_nm - bounds.bound_atol_nm))
        and bool(np.all(vec <= bounds.tau_max_nm + bounds.bound_atol_nm)),
        f"{name} violates torque box bounds beyond bound_atol_nm",
    )


def _require_angle_resolution(
    candidate: DeliveryState, target: TargetDeliverySpec
) -> None:
    """Reject angles whose float64 ulp exceeds the applied atol.

    At magnitudes where the spacing exceeds the tolerance (e.g. ulp 2.0 at
    1e16 against a 0.5 deg atol), a genuine miss can cancel to a stored
    error of 0.0 and fake ``targets_met=True``; fail closed instead.
    """
    angles = (
        ("face_deg", candidate.face_deg, target.face_deg, target.face_atol_deg),
        ("path_deg", candidate.path_deg, target.path_deg, target.path_atol_deg),
        ("aoa_deg", candidate.aoa_deg, target.aoa_deg, target.aoa_atol_deg),
    )
    for name, cand_val, target_val, atol in angles:
        _require(
            math.ulp(cand_val) <= atol and math.ulp(target_val) <= atol,
            f"{name} angle resolution exceeds applied atol {atol}: "
            f"ulp(candidate)={math.ulp(cand_val)}, ulp(target)={math.ulp(target_val)}",
        )


def verify_ledger_inputs(
    ledger: TargetDeviationLedger,
    matched: DeliveryState,
    candidate: DeliveryState,
    target: TargetDeliverySpec,
    tau_fit_nm: np.ndarray,
    tau_opt_nm: np.ndarray,
    bounds: TorqueBoundSpec,
) -> bool:
    """Re-evaluate from the claimed inputs and compare digests (fail-closed)."""
    if not verify_ledger_sha256(ledger):
        return False
    try:
        fresh = evaluate_target_deviation_ledger(
            matched,
            candidate,
            target,
            tau_fit_nm,
            tau_opt_nm,
            bounds,
            seed=ledger.seed,
            frame_id=ledger.frame_id,
        )
    except _FAIL_CLOSED:
        return False
    return hmac.compare_digest(fresh.ledger_sha256, ledger.ledger_sha256)


def evaluate_target_deviation_ledger(
    matched: DeliveryState,
    candidate: DeliveryState,
    target: TargetDeliverySpec,
    tau_fit_nm: np.ndarray,
    tau_opt_nm: np.ndarray,
    bounds: TorqueBoundSpec,
    *,
    seed: int,
    frame_id: str = _CANONICAL_FRAME_ID,
) -> TargetDeviationLedger:
    """Evaluate delivery target errors, torque L2 deviation, and active constraints."""
    _require_ledger_input_types(matched, candidate, target, bounds)
    _require_angle_resolution(candidate, target)
    valid_frame = _require_frame_id(frame_id)
    valid_seed = _require_seed(seed)

    tau_fit = _require_f64_1d(tau_fit_nm, "tau_fit_nm")
    tau_opt = _require_f64_1d(tau_opt_nm, "tau_opt_nm")
    _require(
        tau_fit.shape == bounds.tau_min_nm.shape
        and tau_opt.shape == bounds.tau_min_nm.shape,
        "Shape mismatch",
    )

    box_atol = bounds.bound_atol_nm
    tr_atol = bounds.trust_region_atol_nm
    _require_tau_within_box(tau_fit, "tau_fit_nm", bounds)
    _require_tau_within_box(tau_opt, "tau_opt_nm", bounds)

    with np.errstate(over="ignore", invalid="ignore"):
        tau_diff = tau_opt - tau_fit
    deviation_l2_nm = _require_f64_scalar(
        _l2_norm_scaled(tau_diff), "deviation_l2_nm", lo=0.0, lo_inc=True
    )
    _require(
        deviation_l2_nm <= bounds.trust_region_radius_nm + tr_atol,
        "tau_opt_nm violates trust_region_radius_nm beyond trust_region_atol_nm",
    )

    measured = candidate._as_measured_impact()
    impact_target = target.to_impact_target()
    raw_face, raw_path, raw_aoa = impact_errors_deg(measured, impact_target)
    face_err_deg = _require_f64_scalar(raw_face, "face_err_deg")
    path_err_deg = _require_f64_scalar(raw_path, "path_err_deg")
    aoa_err_deg = _require_f64_scalar(raw_aoa, "aoa_err_deg")
    speed_delta_mps = _require_f64_scalar(
        candidate.clubhead_speed_mps - matched.clubhead_speed_mps,
        "speed_delta_mps",
    )
    targets_met = (
        within_tolerance(measured, impact_target, target.to_impact_tolerance())
        and abs(speed_delta_mps) <= target.speed_atol_mps
    )
    fields: dict[str, Any] = {
        "seed": valid_seed,
        "frame_id": valid_frame,
        "face_err_deg": face_err_deg,
        "path_err_deg": path_err_deg,
        "aoa_err_deg": aoa_err_deg,
        "speed_delta_mps": speed_delta_mps,
        "targets_met": targets_met,
        "deviation_l2_nm": deviation_l2_nm,
        "active_torque_bounds": box_bound_bindings(
            tau_opt, bounds.tau_min_nm, bounds.tau_max_nm, box_atol
        ),
        "trust_region_active": trust_region_binding(
            deviation_l2_nm, bounds.trust_region_radius_nm, tr_atol
        ),
        "input_sha256": ledger_input_sha256(
            matched, candidate, target, tau_fit, tau_opt, bounds
        ),
        "face_atol_deg": target.face_atol_deg,
        "path_atol_deg": target.path_atol_deg,
        "aoa_atol_deg": target.aoa_atol_deg,
        "speed_atol_mps": target.speed_atol_mps,
        "trust_region_radius_nm": bounds.trust_region_radius_nm,
        "trust_region_atol_nm": tr_atol,
    }
    digest = _canonical_ledger_sha256(_ledger_payload(fields))
    ledger = TargetDeviationLedger(**fields, ledger_sha256=digest)
    _ensure(ledger.deviation_l2_nm >= 0.0, "deviation_l2_nm must be non-negative")
    _ensure(
        ledger.ledger_sha256 != EMPTY_SHA256 and verify_ledger_sha256(ledger),
        "SHA-256 verification failed",
    )
    return ledger
