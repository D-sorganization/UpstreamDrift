"""Discriminating tests for the surviving spatial-gate mutants (#17167).

Spec: band2-upstreamdrift-20261223-6654 (UpstreamDrift#17167, follow-ups from
the exact-head approval of #16900). Test-only slice: no runtime behaviour
changes. Each refusal test goes red when its guard is neutered and green when
restored; every guard keeps its own negative control so a single mutation
turns exactly one test red.

Owned here (the three surviving mutants of the #16900 review that no open PR
pins):

- Verifier ``schema_version`` re-check (``spatial_inertia_extent_gate.py:573``):
  a *re-sealed* v2-tagged receipt carries a digest that matches its own payload
  byte-for-byte, so only the schema re-check can refuse it.
- ``math.isfinite(inv_tol)`` (:317): an overflowed relative tolerance bound is
  ``+inf``, which silently admits every comparison; the finiteness clause is
  the only refusal left when both kinetic energies are finite.
- The separate non-empty audit clauses (:520, :521): each is one ``and`` term
  of the recomputed ``epic_ready_to_close`` verdict, so deleting either one
  promotes an audit-free receipt to ready-to-close.

Deliberately not here: the audit ``isinstance`` checks (:490, :496) and the
non-string ``active_holds`` check (:509) are already pinned by #17141, and
the hostile-stateful-sequence pre-walk (:193) plus the ``var-annotated`` lines
of the #16900 test file need production/edits inside #16900 itself; both are
reported on #17167 instead of duplicated or stacked here.

The runtime module lands with #16900, which is not yet on ``main``, so this
PR must merge after #16900. Until the gate file exists on the base, the module
skips at collection (``find_spec`` absence only, below); once the file is
present the imports are plain, so a renamed symbol or broken transitive import
fails at collection instead of skipping. Verified against the #16900 runtime
staged locally: 14 passed normally and under ``python -O``, and each of the
four mutations below (``schema_version`` re-check, ``math.isfinite(inv_tol)``,
``len(inertia_items) > 0``, ``len(extent_items) > 0``) turns exactly its own
refusal tests red and every control green.
"""

from __future__ import annotations

import hashlib
import importlib.util
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest

_GATE_MODULE = "src.shared.python.physics.spatial_inertia_extent_gate"

# Skip only while the gate file is absent (it lands with #16900, after which
# this PR merges). Once present, a renamed symbol or broken transitive import
# must fail at collection, not skip: the imports below stay plain.
if importlib.util.find_spec(_GATE_MODULE) is None:
    pytest.skip(
        "spatial inertia gate runtime not on this base (#16900)",
        allow_module_level=True,
    )

from src.shared.python.physics.spatial_inertia_extent_gate import (  # noqa: E402
    ExtentParityAudit,
    SpatialGateContractError,
    SpatialInertiaAudit,
    SpatialRigorReceiptV1,
    build_spatial_rigor_receipt,
    compute_rotated_rotational_ke_j,
    validate_spatial_inertia,
    verify_spatial_receipt_digest,
    verify_urdf_mjcf_extent_parity,
)

pytestmark = pytest.mark.unit

_SCHEMA_V1 = "spatial_rigor_receipt_v1"
_SCHEMA_V2 = "spatial_rigor_receipt_v2"


def _check(condition: bool, message: str) -> None:
    """python -O safe assertion helper (no dependence on bare assert)."""
    if not condition:
        raise AssertionError(message)


def _rel_close(actual: float, expected: float, rel: float = 1.0e-12) -> bool:
    """Relative comparison only; no absolute floor hides a scaled error."""
    scale = max(abs(actual), abs(expected), 1.0)
    return abs(actual - expected) <= rel * scale


def test_17167_gate_runtime_present_not_skipped() -> None:
    """Pin that execution really happened once the gate is present.

    This test only runs when the gate file exists (the module-level
    ``find_spec`` absence skip above); reaching it at all proves the survivor
    tests below executed rather than skipping.
    """
    spec = importlib.util.find_spec(_GATE_MODULE)
    _check(spec is not None, "spatial inertia gate runtime is absent (#16900)")


def _verified_inertia() -> SpatialInertiaAudit:
    return validate_spatial_inertia(
        "pelvis",
        2.0,
        np.diag(np.array([0.25 / 6.0, 0.20 / 6.0, 0.13 / 6.0], dtype=np.float64)),
    )


def _verified_extent() -> ExtentParityAudit:
    return verify_urdf_mjcf_extent_parity(
        "box",
        np.array([0.4, 0.2, 0.6], dtype=np.float64),
        np.array([0.2, 0.1, 0.3], dtype=np.float64),
        asset_relpath="models/golfer.xml",
    )


def _honest_receipt() -> SpatialRigorReceiptV1:
    return build_spatial_rigor_receipt(
        inertia_audits=(_verified_inertia(),),
        extent_audits=(_verified_extent(),),
        rotational_ke_samples_j=(1.0,),
    )


def _resealed(
    receipt: SpatialRigorReceiptV1, **overrides: Any
) -> SpatialRigorReceiptV1:
    """Re-seal an otherwise honest receipt after one field override.

    The digest is recomputed over the overridden payload with the module's own
    canonical RFC-8259 rule, so the forged record is tamper-evident-correct and
    only a recomputed verdict can refuse it.
    """
    draft = replace(receipt, receipt_sha256="", **overrides)
    try:
        digest = hashlib.sha256(draft.to_canonical_json().encode("utf-8")).hexdigest()
    except (TypeError, ValueError):
        digest = "0" * 64
    return replace(draft, receipt_sha256=digest)


# --- Guard 1: verifier schema_version re-check (:573) ------------------------


def test_17167_verifier_accepts_valid_v1_receipt_control() -> None:
    """Control: the unmodified, honestly sealed v1 receipt verifies."""
    honest = _honest_receipt()
    _check(honest.schema_version == _SCHEMA_V1, "builder did not seal a v1 receipt")
    _check(
        verify_spatial_receipt_digest(honest) is True,
        "valid v1 receipt must verify",
    )


def test_17167_verifier_refuses_resealed_v2_receipt() -> None:
    """Neutering the schema re-check accepts a v2 receipt with a matching digest."""
    forged = _resealed(_honest_receipt(), schema_version=_SCHEMA_V2)
    payload_digest = hashlib.sha256(
        forged.to_canonical_json().encode("utf-8")
    ).hexdigest()
    _check(
        forged.receipt_sha256 == payload_digest,
        "forged receipt is not validly re-sealed over its own v2 payload",
    )
    _check(
        verify_spatial_receipt_digest(forged) is False,
        "re-sealed v2 receipt must never verify",
    )


def test_17167_verifier_refuses_non_string_schema_version_resealed() -> None:
    """A re-sealed non-string schema tag is refused, never coerced to a match."""
    for bad_schema in (1, None, cast(Any, b"spatial_rigor_receipt_v1")):
        forged = _resealed(_honest_receipt(), schema_version=bad_schema)
        _check(
            verify_spatial_receipt_digest(forged) is False,
            f"schema_version {bad_schema!r} must never verify",
        )


# --- Guard 2: math.isfinite(inv_tol) (:317) ----------------------------------


def test_17167_finite_inv_tol_within_bound_passes_control() -> None:
    """Control: a finite bound on a real tensor returns the independent energy."""
    rot = np.eye(3, dtype=np.float64)
    inertia = np.diag(np.array([0.042, 0.031, 0.019], dtype=np.float64))
    omega = np.array([3.1, -2.4, 8.7], dtype=np.float64)
    actual = compute_rotated_rotational_ke_j(rot, inertia, omega)
    expected = 0.5 * float(omega.T @ (rot @ inertia @ rot.T) @ omega)
    _check(
        _rel_close(actual, expected), f"kinetic energy drifted: {actual} vs {expected}"
    )


def test_17167_nonfinite_inv_tol_rejected_with_contract_error() -> None:
    """An overflowed tolerance bound is +inf, which would accept everything.

    Both kinetic energies stay finite here (the spin axis is the tiny
    principal moment), so ``math.isfinite(inv_tol)`` is the only clause that
    can refuse the input; deleting it returns 5e299 J without complaint.
    """
    rot = np.eye(3, dtype=np.float64)
    inertia = np.diag(np.array([1.0e-100, 1.0e12, 1.0e12], dtype=np.float64))
    omega = np.array([1.0e200, 0.0, 0.0], dtype=np.float64)
    with pytest.raises(SpatialGateContractError, match="Frame-invariance failed"):
        compute_rotated_rotational_ke_j(rot, inertia, omega)


@pytest.mark.parametrize(
    "omega",
    [
        np.array([float("nan"), 0.0, 0.0], dtype=np.float64),
        np.array([float("inf"), 0.0, 0.0], dtype=np.float64),
        np.array([float("-inf"), 0.0, 0.0], dtype=np.float64),
    ],
    ids=["nan", "pos-inf", "neg-inf"],
)
def test_17167_nonfinite_omega_rejected_with_contract_error(omega: np.ndarray) -> None:
    """NaN/inf angular velocity is a typed contract refusal, never a result."""
    rot = np.eye(3, dtype=np.float64)
    inertia = np.diag(np.array([0.042, 0.031, 0.019], dtype=np.float64))
    with pytest.raises(SpatialGateContractError):
        compute_rotated_rotational_ke_j(rot, inertia, cast(Any, omega))


# --- Guard 3: separate non-empty audit clauses (:520, :521) ------------------


def test_17167_receipt_accepts_both_nonempty_audits_control() -> None:
    """Control: one valid audit of each kind and no holds is ready to close."""
    receipt = _honest_receipt()
    _check(
        isinstance(receipt, SpatialRigorReceiptV1),
        "builder must return a SpatialRigorReceiptV1",
    )
    _check(
        receipt.epic_ready_to_close is True,
        "fully audited receipt must be ready to close",
    )
    _check(
        verify_spatial_receipt_digest(receipt) is True,
        "fully audited receipt must verify",
    )


def test_17167_receipt_rejects_empty_inertia_audit_clause_520() -> None:
    """Deleting ``len(inertia_items) > 0`` promotes an unaudited body to ready."""
    receipt = build_spatial_rigor_receipt(
        inertia_audits=(),
        extent_audits=(_verified_extent(),),
        rotational_ke_samples_j=(1.0,),
    )
    _check(
        receipt.epic_ready_to_close is False,
        "empty inertia audits must never seal epic_ready_to_close=True",
    )
    _check(
        verify_spatial_receipt_digest(receipt) is True,
        "an honestly sealed not-ready receipt must still verify",
    )


def test_17167_receipt_rejects_empty_extent_audit_clause_521() -> None:
    """Deleting ``len(extent_items) > 0`` promotes an unparity'd rig to ready."""
    receipt = build_spatial_rigor_receipt(
        inertia_audits=(_verified_inertia(),),
        extent_audits=(),
        rotational_ke_samples_j=(1.0,),
    )
    _check(
        receipt.epic_ready_to_close is False,
        "empty extent audits must never seal epic_ready_to_close=True",
    )
    _check(
        verify_spatial_receipt_digest(receipt) is True,
        "an honestly sealed not-ready receipt must still verify",
    )


@pytest.mark.parametrize("field", ["inertia_audits", "extent_audits"])
def test_17167_resealed_empty_audit_ready_true_verifies_false(field: str) -> None:
    """Forged record: an audit-free receipt claiming ready is refused by verdict."""
    empty: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = {field: empty, "epic_ready_to_close": True}
    forged = _resealed(_honest_receipt(), **cast(Any, kwargs))
    _check(
        verify_spatial_receipt_digest(forged) is False,
        f"re-sealed receipt with empty {field} must not verify",
    )
