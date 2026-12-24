"""Discriminating tests for surviving audit/canonical guards (#17166).

Spec: band2-upstreamdrift-20261223-6663 (UD#17166 canonical_payload/audit
guards). Test-only slice; no runtime changes. Every test goes red when its
named guard is neutered (mutation proof in the PR) and green restored.

Scope split confirmed by inspection of the #16900 runtime: there is no
free-standing ``canonical_payload`` function, generic key-collision or
depth/cycle surface -- ``SpatialRigorReceiptV1.canonical_payload`` is the
canonicalisation surface, and the audit surface is
``_validated_receipt_contents`` plus the ``_check_*_audit`` helpers it calls.
The #17098 slice already pins duck-typed audit ``isinstance``, non-string
``active_holds`` and ``_nz`` on mass/principal moments; this file pins the
survivors it does not: ``_nz`` on triangle margin / extent error / KE
samples in ``canonical_payload``, the per-field audit type discipline
(bool ``passed``, tuple moments, bool/NaN/Inf numeric leaves), the
tuple-container guard per sequence argument, and non-string
``geom_kind``/``status`` impostors that merely compare equal.

The runtime lands with draft #16900, not yet on ``main``; the module skips
only while the gate file is absent (``find_spec`` absence only).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest

_GATE_MODULE = "src.shared.python.physics.spatial_inertia_extent_gate"

if importlib.util.find_spec(_GATE_MODULE) is None:
    pytest.skip(
        "spatial inertia gate runtime not on this base (#16900)",
        allow_module_level=True,
    )

from src.shared.python.physics.spatial_inertia_extent_gate import (  # noqa: E402
    FRAME_ID,
    UNITS,
    ExtentParityAudit,
    SpatialGateContractError,
    SpatialInertiaAudit,
    SpatialRigorReceiptV1,
    _validated_receipt_contents,
    build_spatial_rigor_receipt,
    validate_spatial_inertia,
    verify_spatial_receipt_digest,
    verify_urdf_mjcf_extent_parity,
)

pytestmark = pytest.mark.unit


def _check(condition: bool, message: str) -> None:
    """python -O safe assertion helper."""
    if not condition:
        raise AssertionError(message)


def test_gate_runtime_present_not_skipped() -> None:
    spec = importlib.util.find_spec(_GATE_MODULE)
    _check(spec is not None, "spatial gate runtime absent (#16900)")


def _inertia() -> SpatialInertiaAudit:
    return validate_spatial_inertia(
        "pelvis", 2.0, np.diag(np.array([0.25 / 6.0, 0.20 / 6.0, 0.13 / 6.0]))
    )


def _extent() -> ExtentParityAudit:
    return verify_urdf_mjcf_extent_parity(
        "box",
        np.array([0.4, 0.2, 0.6]),
        np.array([0.2, 0.1, 0.3]),
        asset_relpath="models/golfer.xml",
    )


def _direct_receipt(
    *,
    inertia: SpatialInertiaAudit | None = None,
    extent: ExtentParityAudit | None = None,
    ke: tuple[float, ...] = (0.0,),
) -> SpatialRigorReceiptV1:
    """Direct construction bypasses the builder and ``_validated_*``."""
    return SpatialRigorReceiptV1(
        "spatial_rigor_receipt_v1",
        FRAME_ID,
        UNITS,
        (inertia if inertia is not None else _inertia(),),
        (extent if extent is not None else _extent(),),
        ke,
        (),
        False,
        "",
    )


def _sealed(receipt: SpatialRigorReceiptV1) -> SpatialRigorReceiptV1:
    digest = hashlib.sha256(receipt.to_canonical_json().encode()).hexdigest()
    return replace(receipt, receipt_sha256=digest)


# --- C1/C3 adapted: _nz on every numeric field canonical_payload emits -----


def _signed_pair(field: str) -> tuple[SpatialRigorReceiptV1, SpatialRigorReceiptV1]:
    """(negative-zero, positive-zero) receipts differing in exactly one field."""
    ia, ea = _inertia(), _extent()
    neg: SpatialInertiaAudit | None = None
    pos: SpatialInertiaAudit | None = None
    neg_e: ExtentParityAudit | None = None
    pos_e: ExtentParityAudit | None = None
    ke_neg: tuple[float, ...] = (0.0,)
    ke_pos: tuple[float, ...] = (0.0,)
    if field == "mass_kg":
        neg, pos = replace(ia, mass_kg=-0.0), replace(ia, mass_kg=0.0)
    elif field == "principal_moment":
        neg = replace(ia, principal_moments_kgm2=(-0.0, 0.0, 0.0))
        pos = replace(ia, principal_moments_kgm2=(0.0, 0.0, 0.0))
    elif field == "triangle_margin_kgm2":
        neg, pos = (
            replace(ia, triangle_margin_kgm2=-0.0),
            replace(ia, triangle_margin_kgm2=0.0),
        )
    elif field == "max_abs_err_m":
        neg_e, pos_e = (
            replace(ea, max_abs_err_m=-0.0),
            replace(ea, max_abs_err_m=0.0),
        )
    elif field == "rotational_ke_samples_j":
        ke_neg, ke_pos = (-0.0,), (0.0,)
    else:  # pragma: no cover - parametrisation guard
        raise AssertionError(field)
    return (
        _direct_receipt(inertia=neg, extent=neg_e, ke=ke_neg),
        _direct_receipt(inertia=pos, extent=pos_e, ke=ke_pos),
    )


@pytest.mark.parametrize(
    "field",
    [
        "mass_kg",
        "principal_moment",
        "triangle_margin_kgm2",
        "max_abs_err_m",
        "rotational_ke_samples_j",
    ],
)
def test_canonical_payload_negative_zero_equals_positive_zero(field: str) -> None:
    """Neuter ``_nz`` for the field -> -0.0 payload/JSON/digest drift. Exact."""
    neg, pos = _signed_pair(field)
    _check(neg.canonical_payload() == pos.canonical_payload(), f"{field} payload drift")
    _check(
        "-0.0" not in repr(neg.canonical_payload()), f"{field} -0.0 survives payload"
    )
    _check(neg.to_canonical_json() == pos.to_canonical_json(), f"{field} JSON drift")
    _check(
        hashlib.sha256(neg.to_canonical_json().encode()).hexdigest()
        == hashlib.sha256(pos.to_canonical_json().encode()).hexdigest(),
        f"{field} digest drift",
    )
    # Idempotence (C3): canonicalising the canonical payload is a fixed point.
    _check(
        json.dumps(neg.canonical_payload(), sort_keys=True) == neg.to_canonical_json(),
        f"{field} payload not a JSON fixed point",
    )


def test_canonical_json_deterministic_sorted_and_input_unchanged() -> None:
    """Deleting ``sort_keys`` in to_canonical_json leaves key order raw."""
    receipt = _direct_receipt(ke=(1.0, 2.0))
    first = receipt.to_canonical_json()
    _check(first == receipt.to_canonical_json(), "canonical JSON not repeatable")
    _check(
        list(json.loads(first)) == sorted(json.loads(first)),
        "canonical JSON keys not sorted",
    )
    payload = receipt.canonical_payload()
    _check(
        isinstance(payload["inertia_audits"][0]["principal_moments_kgm2"], list),
        "tuple leaves must canonicalise to lists",
    )
    _check(receipt.rotational_ke_samples_j == (1.0, 2.0), "input receipt mutated")


def test_forged_receipt_verifier_recomputes_canonical_verdict() -> None:
    """Verifier recomputes: -0.0 KE reseals verify, stale digest KE forgery fails."""
    honest = build_spatial_rigor_receipt(
        inertia_audits=(_inertia(),),
        extent_audits=(_extent(),),
        rotational_ke_samples_j=(0.0,),
    )
    neg_zero = _sealed(replace(honest, rotational_ke_samples_j=(-0.0,)))
    _check(
        verify_spatial_receipt_digest(neg_zero) is True,
        "resealed -0.0 KE receipt must verify (canonical _nz)",
    )
    forged = replace(honest, rotational_ke_samples_j=(2.0,))
    _check(
        verify_spatial_receipt_digest(forged) is False,
        "KE forgery under stale digest must not verify",
    )


# --- A1/A3 adapted: tuple-container guard per sequence argument ------------


@pytest.mark.parametrize("which", ["inertia", "extent", "ke", "holds"])
def test_sequence_arguments_must_be_tuples(which: str) -> None:
    """Delete the tuple loop -> list sequences are silently tuple()-coerced."""
    args: dict[str, Any] = {
        "inertia": (_inertia(),),
        "extent": (_extent(),),
        "ke": (1.0,),
        "holds": (),
    }
    label = {
        "inertia": "inertia_audits",
        "extent": "extent_audits",
        "ke": "rotational_ke_samples_j",
        "holds": "active_holds",
    }[which]
    args[which] = list(args[which])
    with pytest.raises(SpatialGateContractError, match=label + " must be a tuple"):
        _validated_receipt_contents(
            args["inertia"], args["extent"], args["ke"], args["holds"]
        )


def test_empty_tuples_are_present_not_missing() -> None:
    """Empty-but-present tuples recompute ready=False; distinct from refusal."""
    ke, holds, ready = _validated_receipt_contents((), (), (), ())
    _check(ke == () and holds == () and ready is False, "empty-contents recompute")


# --- A4 adapted: per-field audit type discipline in _check_* / _real_float -


def test_passed_flag_must_be_bool_not_int() -> None:
    """Neuter the bool check -> passed=1 proceeds as a passing audit."""
    bad = replace(_inertia(), passed=cast(Any, 1))
    with pytest.raises(SpatialGateContractError, match="passed flag must be bool"):
        _validated_receipt_contents((bad,), (_extent(),), (1.0,), ())


def test_principal_moments_must_be_tuple_not_list() -> None:
    """Neuter the tuple check -> a list of moments iterates and passes."""
    bad = replace(
        _inertia(),
        passed=True,
        mass_kg=1.0,
        principal_moments_kgm2=cast(Any, [0.01, 0.01, 0.02]),
        triangle_margin_kgm2=0.0,
    )
    with pytest.raises(SpatialGateContractError, match="bad principal moments"):
        _validated_receipt_contents((bad,), (_extent(),), (1.0,), ())


@pytest.mark.parametrize(
    "make_bad,match",
    [
        (
            lambda: replace(_inertia(), mass_kg=cast(Any, True)),
            "mass_kg must not be bool",
        ),
        (
            lambda: replace(_inertia(), mass_kg=cast(Any, float("nan"))),
            "mass_kg must be finite",
        ),
        (
            lambda: replace(_inertia(), mass_kg=cast(Any, float("inf"))),
            "mass_kg must be finite",
        ),
    ],
)
def test_inertia_numeric_leaves_refuse_bool_and_non_finite(
    make_bad: Any, match: str
) -> None:
    """Widen ``_real_float`` (bool-as-int / drop finite) -> leaf coerced, proceeds."""
    with pytest.raises(SpatialGateContractError, match=match):
        _validated_receipt_contents((make_bad(),), (_extent(),), (1.0,), ())


@pytest.mark.parametrize(
    "ke,match",
    [
        ((cast(Any, True),), "ke must not be bool"),
        ((float("nan"),), "ke must be finite"),
        ((float("inf"),), "ke must be finite"),
    ],
)
def test_ke_numeric_leaves_refuse_bool_and_non_finite(ke: Any, match: str) -> None:
    """Same ``_real_float`` widening mutants, via the KE sample slot."""
    with pytest.raises(SpatialGateContractError, match=match):
        _validated_receipt_contents((_inertia(),), (_extent(),), ke, ())


class _EqualImpostor:
    """Non-string that compares equal to one target string (and only it)."""

    def __init__(self, target: str) -> None:
        self._target = target

    def __eq__(self, other: object) -> bool:
        return other == self._target

    __hash__ = object.__hash__  # type: ignore[assignment]


@pytest.mark.parametrize(
    "field,target,match",
    [
        ("geom_kind", "box", "bad geom_kind"),
        ("status", "VERIFIED", "bad extent status"),
    ],
)
def test_extent_string_fields_refuse_equal_impostors(
    field: str, target: str, match: str
) -> None:
    """Drop the isinstance(str) half -> impostor passes `in` and `==` checks."""
    bad = replace(_extent(), **{field: cast(Any, _EqualImpostor(target))})
    with pytest.raises(SpatialGateContractError, match=match):
        _validated_receipt_contents((_inertia(),), (bad,), (1.0,), ())
