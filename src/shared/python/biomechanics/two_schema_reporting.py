"""Two-Schema Angular-Speed & Energy-Transfer Reporting Standard (#16739).

Panel ``th_2bfb9bb4448c`` (parent #16735, equal-work trial #16737, AffineDrift
#6102 / PR #6103): one canonical pair of report schemas, so a peak angular speed
or a segment-to-segment transfer means the same in a MuJoCo, Pinocchio or Drake
receipt and in prose.

Frames are right-handed and orthonormal only: ``z_up_rh`` is world/inertial,
``segment_local_rh`` body-fixed; free-text labels (``world``, ``global``,
``body``) are rejected so no reader reverse-engineers the exporter, and
``rate_kind`` (``absolute`` | ``relative``) is orthogonal to ``frame``. Units are
rad/s, J, s; every number is a finite IEEE-754 binary64 canonicalised so ``-0.0``
is stored ``+0.0``. Equations, ``R_WB`` a proper rotation:

* frame parity: ``norm(R_WB @ omega_B - omega_W) <= atol`` (a vector residual,
  which bounds the norm gap by the triangle inequality; comparing norms alone
  cannot see a mislabelled frame, because a proper rotation preserves the norm)
* triangle bounds: ``abs(|w_prox| - |w_rel|) <= |w_abs| <= |w_prox| + |w_rel|``
* target closure: ``abs(dE_tgt - (W_if + W_ext_tgt)) <= closure_tolerance_j``
* ledger closure: ``abs(dE_i - (sum(W_in) - sum(W_out) + W_ext_i)) <= tol``

The source side closes in the ledger, not the record: a source segment usually
also receives interface work upstream (#16737 Run-3 thorax), so a per-record
``dE_src = W_ext_src - W_if`` would reject a valid chain link. Documented
limitation, role precedence: a segment's authoritative ``W_ext`` is the one in its
own outgoing record -- an inbound record's target-role value is that pair's
partial view -- and same-role declarations must still agree. Peak *ordering*
proves sequencing, not transfer, so claims on it fail closed (#16735). Guards are
``if ...: raise`` (never ``assert``), so ``python -O`` cannot elide them.

Reproduce: ``python -O -m pytest
tests/unit/biomechanics/test_two_schema_parity_16739.py``
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = [
    "ANGULAR_SPEED_SCHEMA_ID",
    "ENERGY_TRANSFER_SCHEMA_ID",
    "SCHEMA_VERSION",
    "TwoSchemaContractError",
    "absolute_norm_bounds",
    "assess_energy_transfer_claim",
    "canonical_sha256",
    "validate_energy_ledger",
    "validate_record",
    "verify_body_world_angular_frame_parity",
]

ANGULAR_SPEED_SCHEMA_ID = "angular_speed_schema"
ENERGY_TRANSFER_SCHEMA_ID = "energy_transfer_schema"
SCHEMA_VERSION = "1.0.0"
DEFAULT_CLOSURE_TOLERANCE_J = 1e-6
NORM_ATOL_RAD_S = 1e-12
ROTATION_TOL = 1e-9
SIGNED_QUANTITY = "signed_component"
PEAK_ORDERING_EVIDENCE = "peak_ordering"
_HEADER_KEYS = frozenset(("schema_id", "schema_version"))
_RATE_KINDS = frozenset(("absolute", "relative"))
_QUANTITIES = frozenset(("vector", "norm", SIGNED_QUANTITY))
_FRAMES = frozenset(("z_up_rh", "segment_local_rh"))
_AXES = frozenset(("x", "y", "z", "-x", "-y", "-z"))
_METHODS = frozenset(
    ("interface_power_integration", "segment_energy_balance", "joint_work")
)
# Peak ordering is deliberately absent: it is rejected evidence, not admitted.
_EVIDENCE = frozenset(("interface_work",))
_TEXT_FIELDS: dict[str, tuple[str, ...]] = {
    ANGULAR_SPEED_SCHEMA_ID: ("segment", "time_origin", "filtering"),
    ENERGY_TRANSFER_SCHEMA_ID: ("source_segment", "target_segment", "system_boundary"),
}
_ENUM_FIELDS: dict[str, dict[str, frozenset[str]]] = {
    ANGULAR_SPEED_SCHEMA_ID: {
        "rate_kind": _RATE_KINDS,
        "quantity": _QUANTITIES,
        "frame": _FRAMES,
    },
    ENERGY_TRANSFER_SCHEMA_ID: {"method": _METHODS},
}
_NUMERIC_FIELDS: dict[str, tuple[str, ...]] = {
    ANGULAR_SPEED_SCHEMA_ID: ("peak_value_rad_s", "peak_time_s"),
    ENERGY_TRANSFER_SCHEMA_ID: (
        "interface_work_j",
        "source_energy_change_j",
        "target_energy_change_j",
        "external_work_on_source_j",
        "external_work_on_target_j",
        "closure_tolerance_j",
    ),
}
_EXPECTED_KEYS: dict[str, frozenset[str]] = {
    schema_id: _HEADER_KEYS
    | frozenset(_TEXT_FIELDS[schema_id])
    | frozenset(_ENUM_FIELDS[schema_id])
    | frozenset(_NUMERIC_FIELDS[schema_id])
    | (frozenset(("axis",)) if schema_id == ANGULAR_SPEED_SCHEMA_ID else frozenset())
    for schema_id in (ANGULAR_SPEED_SCHEMA_ID, ENERGY_TRANSFER_SCHEMA_ID)
}


class TwoSchemaContractError(ValueError):
    """A report violates the #16739 reporting contract."""


def _scalar(value: object, name: str, *, non_negative: bool = False) -> float:
    """Return ``value`` as a finite canonical binary64 (precondition)."""
    if isinstance(value, (bool, np.bool_)):
        raise TwoSchemaContractError(f"{name}: bool is not a physical quantity")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TwoSchemaContractError(
            f"{name}: real number expected, got {type(value).__name__}"
        )
    number = float(np.float64(value))
    if not math.isfinite(number):
        raise TwoSchemaContractError(f"{name}: must be finite, got {number!r}")
    if non_negative and number < 0.0:
        raise TwoSchemaContractError(f"{name}: must be >= 0, got {number!r}")
    return 0.0 if number == 0.0 else number


def _label(value: object, name: str) -> str:
    """Return ``value`` as a non-empty ASCII identifier (precondition)."""
    if not isinstance(value, str) or not value or not value.isascii():
        raise TwoSchemaContractError(
            f"{name}: non-empty ASCII string expected, got {value!r}"
        )
    return value


def _enum(value: object, name: str, allowed: frozenset[str]) -> str:
    """Return ``value`` when it is one of ``allowed`` (precondition)."""
    if not isinstance(value, str) or value not in allowed:
        raise TwoSchemaContractError(
            f"{name}: {value!r} is not one of {sorted(allowed)}"
        )
    return value


def _canonical_fields(schema_id: str, record: Mapping[str, object]) -> dict[str, Any]:
    """Copy ``record`` through the ingress validators, key by key."""
    canonical: dict[str, Any] = {
        "schema_id": schema_id,
        "schema_version": SCHEMA_VERSION,
    }
    for name in _TEXT_FIELDS[schema_id]:
        canonical[name] = _label(record[name], name)
    for name, allowed in _ENUM_FIELDS[schema_id].items():
        canonical[name] = _enum(record[name], name, allowed)
    for name in _NUMERIC_FIELDS[schema_id]:
        canonical[name] = _scalar(record[name], name)
    if schema_id == ANGULAR_SPEED_SCHEMA_ID:
        canonical["axis"] = record["axis"]
    return canonical


def _check_angular_speed(canonical: dict[str, Any]) -> None:
    """Schema A: an axis belongs to a signed component; a magnitude is >= 0."""
    signed = canonical["quantity"] == SIGNED_QUANTITY
    if signed:
        _enum(canonical["axis"], "axis", _AXES)
    elif canonical["axis"] is not None:
        raise TwoSchemaContractError(
            f"axis: {canonical['axis']!r} pairs with signed_component only"
        )
    peak = canonical["peak_value_rad_s"]
    if not signed and peak < 0.0:
        raise TwoSchemaContractError(
            f"peak_value_rad_s: {canonical['quantity']} is a magnitude, got {peak!r}"
        )


def _check_energy_transfer(canonical: dict[str, Any]) -> None:
    """Schema B: distinct pair, tolerance >= 0, target energy balance closed."""
    source, target = canonical["source_segment"], canonical["target_segment"]
    if source == target:
        raise TwoSchemaContractError(
            f"source_segment and target_segment must differ: {source!r}"
        )
    tolerance = canonical["closure_tolerance_j"]
    if tolerance < 0.0:
        raise TwoSchemaContractError(
            f"closure_tolerance_j: must be >= 0, got {tolerance!r}"
        )
    delivered = canonical["interface_work_j"] + canonical["external_work_on_target_j"]
    gap = abs(canonical["target_energy_change_j"] - delivered)
    if gap > tolerance:
        raise TwoSchemaContractError(
            f"{source} -> {target}: target closure residual {gap:.3e} J exceeds {tolerance:.3e} J"
        )


def validate_record(schema_id: str, record: Mapping[str, object]) -> dict[str, Any]:
    """Return the canonical copy of ``record`` (pre- and postcondition).

    Postcondition: the key set is exactly that schema's closed set,
    ``schema_version`` is :data:`SCHEMA_VERSION`, every number is a finite
    canonical float, and a Schema B record closes its target energy balance.
    """
    if schema_id not in _EXPECTED_KEYS:
        raise TwoSchemaContractError(f"unknown schema_id {schema_id!r}")
    if not isinstance(record, Mapping):
        raise TwoSchemaContractError(
            f"{schema_id}: mapping expected, got {type(record).__name__}"
        )
    seen = frozenset(record)
    if seen != _EXPECTED_KEYS[schema_id]:
        raise TwoSchemaContractError(
            f"{schema_id}: key set mismatch (missing={sorted(_EXPECTED_KEYS[schema_id] - seen)}, "
            f"unexpected={sorted(seen - _EXPECTED_KEYS[schema_id])})"
        )
    if record["schema_id"] != schema_id or record["schema_version"] != SCHEMA_VERSION:
        raise TwoSchemaContractError(
            f"expected {schema_id!r} at schema_version {SCHEMA_VERSION!r}, got "
            f"{record['schema_id']!r} / {record['schema_version']!r}"
        )
    canonical = _canonical_fields(schema_id, record)
    if schema_id == ANGULAR_SPEED_SCHEMA_ID:
        _check_angular_speed(canonical)
    else:
        _check_energy_transfer(canonical)
    return canonical


def canonical_sha256(record: Mapping[str, Any]) -> str:
    """Return the digest of ``record``'s canonical JSON form.

    Sorted keys, no whitespace, no NaN/Infinity, signed zero normalised: two
    engines that agree on canonical values agree on the receipt hash.
    """
    if not isinstance(record, Mapping):
        raise TwoSchemaContractError(f"mapping expected, got {type(record).__name__}")
    canonical: dict[str, Any] = {}
    for key, value in record.items():
        if not isinstance(key, str):
            raise TwoSchemaContractError(f"non-string record key {key!r}")
        canonical[key] = (
            value if value is None or isinstance(value, str) else _scalar(value, key)
        )
    payload = json.dumps(
        canonical, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _array(value: object, name: str, shape: tuple[int, ...]) -> np.ndarray:
    """Return ``value`` as a finite float64 array of ``shape`` (precondition)."""
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TwoSchemaContractError(
            f"{name}: finite real array {shape} expected"
        ) from exc
    if arr.shape != shape or not bool(np.all(np.isfinite(arr))):
        raise TwoSchemaContractError(f"{name}: expected shape {shape}, got {arr.shape}")
    return arr


def verify_body_world_angular_frame_parity(
    *,
    omega_body: object,
    omega_world: object,
    r_world_from_body: object,
    atol: float = NORM_ATOL_RAD_S,
) -> float:
    """Return the body-vs-world angular-velocity residual (postcondition) [rad/s].

    Precondition: both rates are finite 3-vectors, ``r_world_from_body`` is a
    proper rotation (``R.T @ R == I``, ``det R == +1`` within
    :data:`ROTATION_TOL`), ``atol >= 0``. A residual over ``atol`` is what a
    mislabelled frame or a non-orthonormal engine basis looks like: the vectors
    are compared, not their norms, because a proper rotation preserves the norm
    and a norm-only gap accepts ``omega_world == omega_body``.
    """
    body = _array(omega_body, "omega_body", (3,))
    world = _array(omega_world, "omega_world", (3,))
    rotation = _array(r_world_from_body, "r_world_from_body", (3, 3))
    tolerance = _scalar(atol, "atol", non_negative=True)
    skew = float(np.max(np.abs(rotation.T @ rotation - np.eye(3))))
    mirror = abs(float(np.linalg.det(rotation)) - 1.0)
    if skew > ROTATION_TOL or mirror > ROTATION_TOL:
        raise TwoSchemaContractError(
            f"r_world_from_body is not a proper rotation (orthogonality {skew:.3e}, "
            f"det-1 {mirror:.3e})"
        )
    gap = float(np.linalg.norm(rotation @ body - world))
    if gap > tolerance:
        raise TwoSchemaContractError(
            f"body-vs-world frame parity residual {gap:.3e} > atol {tolerance:.3e} rad/s"
        )
    return gap


def absolute_norm_bounds(
    proximal_norm: object, relative_norm: object
) -> tuple[float, float]:
    """Return ``(abs(|w_prox| - |w_rel|), |w_prox| + |w_rel|)`` [rad/s].

    Precondition: both norms finite and ``>= 0``. An absolute speed reported
    outside this window contradicts its own proximal and relative components.
    """
    proximal = _scalar(proximal_norm, "proximal_norm", non_negative=True)
    relative = _scalar(relative_norm, "relative_norm", non_negative=True)
    return _scalar(abs(proximal - relative), "lower bound"), proximal + relative


def validate_energy_ledger(
    reports: Sequence[Mapping[str, Any]],
    *,
    closure_tolerance_j: float = DEFAULT_CLOSURE_TOLERANCE_J,
) -> dict[str, float]:
    """Return each segment's closure residual (postcondition) [J].

    Precondition: ``reports`` is a non-empty sequence of Schema B records and
    ``closure_tolerance_j >= 0``. Every segment then satisfies
    ``abs(dE_i - (sum(W_in) - sum(W_out) + W_ext_i)) <= closure_tolerance_j``,
    shared intermediates declare one energy change, and same-role external-work
    declarations agree -- a chain cannot mint or lose a joule.
    """
    tolerance = _scalar(closure_tolerance_j, "closure_tolerance_j", non_negative=True)
    if isinstance(reports, (str, bytes)) or not isinstance(reports, Sequence):
        raise TwoSchemaContractError(
            "reports must be a sequence of energy_transfer_schema records"
        )
    if len(reports) == 0:
        raise TwoSchemaContractError("energy ledger is empty; nothing closes")
    energy: dict[str, list[float]] = {}
    own_external: dict[str, list[float]] = {}
    pair_external: dict[str, list[float]] = {}
    net_interface: dict[str, float] = {}
    for report in reports:
        record = validate_record(ENERGY_TRANSFER_SCHEMA_ID, report)
        source, target = record["source_segment"], record["target_segment"]
        work = float(record["interface_work_j"])
        net_interface[source] = net_interface.get(source, 0.0) - work
        net_interface[target] = net_interface.get(target, 0.0) + work
        energy.setdefault(source, []).append(float(record["source_energy_change_j"]))
        energy.setdefault(target, []).append(float(record["target_energy_change_j"]))
        own_external.setdefault(source, []).append(
            float(record["external_work_on_source_j"])
        )
        pair_external.setdefault(target, []).append(
            float(record["external_work_on_target_j"])
        )
    for label, sightings in (
        ("energy change", energy),
        ("external work", own_external),
    ):
        for segment, values in sightings.items():
            if max(values) - min(values) > tolerance:
                raise TwoSchemaContractError(
                    f"segment {segment!r} declares inconsistent {label} {values}"
                )
    residuals: dict[str, float] = {}
    for segment in sorted(energy):
        external = own_external.get(segment) or pair_external[segment]
        inflow = net_interface.get(segment, 0.0)
        residual = abs(energy[segment][0] - (inflow + external[0]))
        if residual > tolerance:
            raise TwoSchemaContractError(
                f"segment {segment!r} closure residual {residual:.3e} J exceeds {tolerance:.3e} J "
                f"(dE {energy[segment][0]!r}, net interface work {inflow!r}, work {external[0]!r})"
            )
        residuals[segment] = residual
    return residuals


def assess_energy_transfer_claim(claim: Mapping[str, object]) -> dict[str, Any]:
    """Return the verdict on a source -> target energy-transfer claim.

    Precondition: ``claim`` declares ``evidence_type``; peak ordering fails
    closed (#16735). Postcondition: an ``interface_work`` claim is ``supported``
    only when its record validates against Schema B (residual inside tolerance)
    and ``interface_work_j > closure_tolerance_j``; otherwise ``rejected``.
    """
    if not isinstance(claim, Mapping):
        raise TwoSchemaContractError(f"mapping expected, got {type(claim).__name__}")
    evidence = claim.get("evidence_type")
    if evidence == PEAK_ORDERING_EVIDENCE:
        raise TwoSchemaContractError(
            "peak ordering is not evidence of energy transfer (#16735): submit an "
            "interface_work record with a closed energy balance"
        )
    if evidence not in _EVIDENCE:
        raise TwoSchemaContractError(
            f"evidence_type: {evidence!r} is not one of {sorted(_EVIDENCE)}"
        )
    payload = claim.get("record")
    if not isinstance(payload, Mapping):
        raise TwoSchemaContractError("interface_work claim needs a 'record' mapping")
    record = validate_record(ENERGY_TRANSFER_SCHEMA_ID, payload)
    work, tolerance = (
        float(record["interface_work_j"]),
        float(record["closure_tolerance_j"]),
    )
    verdict = "supported" if work > tolerance else "rejected"
    reason = (
        "closed target balance with interface work above the tolerance"
        if verdict == "supported"
        else f"interface work {work:.3e} J does not exceed tolerance {tolerance:.3e} J"
    )
    return {
        "verdict": verdict,
        "reason": reason,
        "segment_pair": [record["source_segment"], record["target_segment"]],
        "interface_work_j": work,
        "closure_tolerance_j": tolerance,
        "digest": canonical_sha256(record),
    }
