"""Phased kinematic-fit receipt gate for the tour driver (Refs #15296).

A sibling of :mod:`segment_fit_acceptance`: that module gates the full-swing
segment-length receipt, this one gates a sealed receipt that reports lead elbow
flexion at address and impact and marker RMS before and after fitting over the
``whole_swing``, ``address`` and ``to_impact`` phases. Every threshold is read
from ``src/config/segment_fit_acceptance.json`` through the shared loader, so no
tolerance is duplicated here. Units are SI (m, rad) in a right-handed Z-up frame.

Passing this gate accepts a kinematic fit only; it never qualifies forward
dynamics.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from src.shared.python.contracts import ContractViolationError, ensure
from src.shared.python.motion_matching import segment_fit_acceptance as _shared

__all__ = [
    "ELBOW_EVENTS",
    "EMPTY_SHA256",
    "RMS_PHASES",
    "SCHEMA_VERSION",
    "KinematicFitReceiptError",
    "KinematicFitTolerances",
    "KinematicFitVerdict",
    "canonical_receipt_sha256",
    "evaluate_kinematic_fit_receipt",
    "load_kinematic_fit_tolerances",
]

SCHEMA_VERSION = "kinematic-fit-receipt/1"
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
ELBOW_EVENTS = ("address", "impact")
RMS_PHASES = ("whole_swing", "address", "to_impact")
SEAL_KEY = "receipt_sha256"
_ANGLE_CONSISTENCY_RAD = 1e-12
_HEX64 = re.compile(r"[0-9a-f]{64}")
_EXPECTED_HEADER = {
    "schema_version": SCHEMA_VERSION,
    "issue_ref": "#15296",
    "coordinate_frame": "z_up_rh",
    "units": "SI",
}


class KinematicFitReceiptError(ContractViolationError):
    """A kinematic-fit receipt or its tolerance config failed the gate."""

    def __init__(self, message: str, value: Any = None) -> None:
        super().__init__("pre-condition", message, value)


def _check(condition: bool, message: str, value: Any = None) -> None:
    if not condition:
        raise KinematicFitReceiptError(message, value)


def _finite(value: Any, field: str) -> float:
    """Return ``value`` as float after rejecting bools, non-numbers and NaN/inf."""
    _check(
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating)),
        f"{field} must be a real number",
        value,
    )
    number = float(value)
    _check(math.isfinite(number), f"{field} must be finite", value)
    return number


def _field(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    _check(isinstance(mapping, Mapping) and key in mapping, f"{where} missing {key}")
    return mapping[key]


@dataclass(frozen=True, slots=True)
class KinematicFitTolerances:
    """Named SI tolerances for the phased kinematic-fit gate."""

    max_lead_elbow_flexion_error_rad: Mapping[str, float]
    max_marker_rms_after_m: Mapping[str, float]
    max_marker_rms_regression_m: float

    def elbow_limit_rad(self, event: str) -> float:
        """Return the allowed |model - marker| lead elbow flexion at ``event``."""
        _check(event in self.max_lead_elbow_flexion_error_rad, f"elbow event {event}")
        return self.max_lead_elbow_flexion_error_rad[event]

    def rms_after_limit_m(self, phase: str) -> float:
        """Return the post-fit marker RMS ceiling for ``phase``."""
        _check(phase in self.max_marker_rms_after_m, f"unknown RMS phase {phase}")
        return self.max_marker_rms_after_m[phase]


@dataclass(frozen=True, slots=True)
class KinematicFitVerdict:
    """Outcome of a passing gate; failures raise instead of returning."""

    passed: bool
    preset_id: str
    forward_dynamics_qualified: bool
    max_elbow_error_rad: float
    max_rms_after_m: float
    receipt_sha256: str


def load_kinematic_fit_tolerances(
    config_path: Path = _shared.ROOT / _shared.CONFIG,
) -> KinematicFitTolerances:
    """Project the shared segment-fit config onto the phased gate.

    Postcondition: every elbow event and RMS phase has a positive finite limit
    and the regression allowance is finite and non-negative.
    """
    spec = _shared.load_segment_fit_tolerances(config_path)
    elbow = {
        e: _finite(spec.max_lead_elbow_flexion_error_rad[e], e) for e in ELBOW_EVENTS
    }
    ceiling = _finite(spec.max_marker_rms_after_m, "max_marker_rms_after_m")
    regression = _finite(
        spec.max_marker_rms_regression_m, "max_marker_rms_regression_m"
    )
    ensure(
        all(v > 0 for v in elbow.values()) and ceiling > 0 and regression >= 0,
        "kinematic-fit tolerances must be positive",
    )
    return KinematicFitTolerances(
        max_lead_elbow_flexion_error_rad=MappingProxyType(elbow),
        max_marker_rms_after_m=MappingProxyType(dict.fromkeys(RMS_PHASES, ceiling)),
        max_marker_rms_regression_m=regression,
    )


def _canonical(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) + 0.0  # -0.0 + 0.0 == 0.0
    return value


def canonical_receipt_sha256(payload: Mapping[str, Any]) -> str:
    """SHA-256 of sorted-key RFC 8259 JSON, excluding the seal itself."""
    body = {k: v for k, v in payload.items() if k != SEAL_KEY}
    try:
        text = json.dumps(
            _canonical(body),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            ensure_ascii=False,
        )
    except (TypeError, ValueError) as exc:
        raise KinematicFitReceiptError("receipt is not canonical JSON") from exc
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _check_anonymity_and_seal(receipt: Mapping[str, Any]) -> str:
    try:
        _shared.check_anonymity_hygiene(_canonical(receipt))
    except _shared.SegmentFitAcceptanceError as exc:
        raise KinematicFitReceiptError(
            "anonymity: raw capture or private data"
        ) from exc
    except (TypeError, ValueError) as exc:
        raise KinematicFitReceiptError("receipt is not canonical JSON") from exc
    seal = receipt.get(SEAL_KEY)
    _check(
        isinstance(seal, str) and _HEX64.fullmatch(seal) is not None,
        "receipt_sha256 must be 64 lowercase hex characters",
    )
    _check(seal != EMPTY_SHA256, "receipt_sha256 is the empty digest")
    _check(seal == canonical_receipt_sha256(receipt), "receipt_sha256 mismatch")
    return str(seal)


def _check_header_and_scope(receipt: Mapping[str, Any]) -> None:
    for key, expected in _EXPECTED_HEADER.items():
        _check(receipt.get(key) == expected, f"{key} must be {expected!r}")
    _check(isinstance(receipt.get("preset_id"), str), "preset_id must be a string")
    scope = _field(receipt, "qualification_scope", "receipt")
    _check(
        _field(scope, "kinematic_fit_accepted", "scope") is True,
        "kinematic_fit_accepted must be True",
    )
    _check(
        _field(scope, "forward_dynamics_qualified", "scope") is False,
        "forward_dynamics_qualified must be False",
    )


def _elbow_errors(receipt: Mapping[str, Any], t: KinematicFitTolerances) -> list[float]:
    flexion = _field(receipt, "lead_elbow_flexion", "receipt")
    _check(set(flexion) == set(ELBOW_EVENTS), "lead_elbow_flexion events")
    errors = []
    for event in ELBOW_EVENTS:
        row = flexion[event]
        model = _finite(_field(row, "model_angle_rad", event), f"{event} model angle")
        marker = _finite(
            _field(row, "marker_derived_angle_rad", event), f"{event} marker angle"
        )
        error = _finite(_field(row, "angle_error_rad", event), f"{event} angle error")
        _check(0.0 <= min(model, marker) <= max(model, marker) <= math.pi, event)
        _check(
            abs(error - (model - marker)) <= _ANGLE_CONSISTENCY_RAD,
            f"{event} angle_error_rad inconsistent",
        )
        _check(abs(error) <= t.elbow_limit_rad(event), f"{event} elbow tolerance")
        errors.append(abs(error))
    return errors


def _rms_after(receipt: Mapping[str, Any], t: KinematicFitTolerances) -> list[float]:
    phases = _field(receipt, "marker_rms_phases", "receipt")
    _check(set(phases) == set(RMS_PHASES), "marker_rms_phases must be exactly phases")
    afters = []
    for phase in RMS_PHASES:
        row = phases[phase]
        n_frames = _field(row, "n_frames", phase)
        _check(type(n_frames) is int and n_frames >= 1, f"{phase} n_frames", n_frames)
        before = _finite(_field(row, "rms_before_m", phase), f"{phase} rms_before_m")
        after = _finite(_field(row, "rms_after_m", phase), f"{phase} rms_after_m")
        _check(before > 0 and after > 0, f"{phase} rms must be positive")
        _check(
            after <= before + t.max_marker_rms_regression_m,
            f"{phase} marker RMS regression",
            (before, after),
        )
        _check(after <= t.rms_after_limit_m(phase), f"{phase} RMS ceiling", after)
        afters.append(after)
    return afters


def evaluate_kinematic_fit_receipt(
    receipt: Mapping[str, Any], tolerances: KinematicFitTolerances
) -> KinematicFitVerdict:
    """Gate a sealed kinematic-fit receipt; raise on any failure.

    Preconditions: anonymous, correctly sealed, SI/Z-up schema, kinematic scope
    only, finite numbers. Postcondition: a returned verdict always passed, is
    not dynamics-qualified and carries the verified seal. ``receipt`` is not
    mutated.
    """
    _check(isinstance(receipt, Mapping), "receipt must be a mapping")
    _check(isinstance(tolerances, KinematicFitTolerances), "tolerances type")
    seal = _check_anonymity_and_seal(receipt)
    _check_header_and_scope(receipt)
    verdict = KinematicFitVerdict(
        passed=True,
        preset_id=str(receipt["preset_id"]),
        forward_dynamics_qualified=False,
        max_elbow_error_rad=max(_elbow_errors(receipt, tolerances)),
        max_rms_after_m=max(_rms_after(receipt, tolerances)),
        receipt_sha256=seal,
    )
    ensure(
        verdict.receipt_sha256 != EMPTY_SHA256
        and not verdict.forward_dynamics_qualified,
        "verdict must be sealed and kinematic-only",
    )
    return verdict
