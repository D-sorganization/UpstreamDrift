"""Discriminating tests for survivor guards in the spatial inertia gate (#17098).

Spec: UpstreamDrift#17098 (Gemini spec UpstreamDrift-17098-12221713.md).
Test-only slice: no runtime behavior changes. Each test below goes red when
its guard is neutered (mutation proof recorded in the PR) and green restored:

- Guard 1 (audit ``isinstance``): direct call of
  ``_validated_receipt_contents`` with a duck-typed fake audit that satisfies
  every downstream ``_check_inertia_audit``/``_check_extent_audit`` check, so
  only the ``isinstance`` refusal can reject it. The builder is bypassed on
  purpose; it masks this branch.
- Guard 2 (non-string ``active_holds`` ~line 509): direct call of
  ``_validated_receipt_contents`` plus a resealed (correctly digested) forged
  receipt verified through ``verify_spatial_receipt_digest``.
- Guard 3 (``_nz`` -0.0 -> 0.0): direct construction of
  ``SpatialRigorReceiptV1`` with -0.0 mass/principal moment; digests must be
  exactly equal to the 0.0 payload (no tolerance, digest equality is exact).

The runtime module lands with #16900, which is not yet on ``main``, so this
PR must merge after #16900. Until the gate file exists on the base, the
module skips at collection (``find_spec`` absence only, below); once the
file is present the imports are plain, so a renamed symbol or broken
transitive import fails at collection instead of skipping. Verified
against the #16900 runtime staged locally: 14 passed (normal and ``-O``).
"""

from __future__ import annotations

import hashlib
import importlib.util
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

_GATE_MODULE = "src.shared.python.physics.spatial_inertia_extent_gate"

# Skip only while the gate file is absent (it lands with #16900, after which
# this PR merges). Once present, a renamed symbol or broken transitive
# import must fail at collection, not skip: the imports below stay plain.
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
    """python -O safe assertion helper (zero bare assert dependency)."""
    if not condition:
        raise AssertionError(message)


def test_gate_runtime_present_not_skipped() -> None:
    """Pin that execution really happened once the gate is present.

    This test only runs when the gate file exists (the module-level
    ``find_spec`` absence skip above); reaching it at all proves the
    survivor-guard tests executed rather than skipping.
    """
    spec = importlib.util.find_spec(
        "src.shared.python.physics.spatial_inertia_extent_gate"
    )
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


def _sealed_valid_receipt(**overrides: Any) -> SpatialRigorReceiptV1:
    """Seal an otherwise honest receipt after one field override (reseal helper)."""
    honest = build_spatial_rigor_receipt(
        inertia_audits=(_verified_inertia(),),
        extent_audits=(_verified_extent(),),
        rotational_ke_samples_j=(1.0,),
    )
    _check(
        verify_spatial_receipt_digest(honest) is True, "honest receipt does not verify"
    )
    draft = replace(honest, receipt_sha256="", **overrides)
    # Forged fields (fake audits, non-string holds) can make canonical
    # serialization raise; the zero digest then simply fails verification,
    # which is the outcome these reseal tests assert (#17145 gap 1).
    try:
        digest = hashlib.sha256(draft.to_canonical_json().encode("utf-8")).hexdigest()
    except (TypeError, ValueError):
        digest = "0" * 64
    return replace(draft, receipt_sha256=digest)


# --- Guard 1: audit isinstance refusal in receipt re-validation ---------------


def test_inertia_audit_isinstance_refuses_duck_typed_fake() -> None:
    """Neuter the inertia isinstance check -> fake passes _check_inertia_audit, no refusal."""
    fake = SimpleNamespace(
        passed=True,
        link_name="pelvis",
        mass_kg=1.0,
        principal_moments_kgm2=(0.01, 0.01, 0.02),
        triangle_margin_kgm2=0.0,
    )
    with pytest.raises(SpatialGateContractError, match="inertia audit has bad type"):
        _validated_receipt_contents(
            (cast(Any, fake),), (_verified_extent(),), (1.0,), ()
        )


def test_extent_audit_isinstance_refuses_duck_typed_fake() -> None:
    """Neuter the extent isinstance check -> fake passes _check_extent_audit, no refusal."""
    fake = SimpleNamespace(
        asset_relpath="models/golfer.xml",
        geom_kind="box",
        status="VERIFIED",
        max_abs_err_m=0.0,
    )
    with pytest.raises(SpatialGateContractError, match="extent audit has bad type"):
        _validated_receipt_contents(
            (_verified_inertia(),), (cast(Any, fake),), (1.0,), ()
        )


def test_forged_receipt_with_fake_audit_verifies_false() -> None:
    """A resealed receipt carrying a non-audit object never verifies (recomputed verdict)."""
    fake = SimpleNamespace(
        asset_relpath="models/golfer.xml",
        geom_kind="box",
        status="VERIFIED",
        max_abs_err_m=0.0,
    )
    forged = _sealed_valid_receipt(extent_audits=(cast(Any, fake),))
    _check(
        verify_spatial_receipt_digest(forged) is False, "fake-audit receipt verified"
    )


# --- Guard 2: non-string active_holds (~line 509) ------------------------------


@pytest.mark.parametrize(
    "bad_holds",
    [(123,), (None,), (True,), (np.int64(123),)],
    ids=["int", "none", "bool", "numpy-int"],
)
def test_non_string_active_holds_refused_directly(bad_holds: tuple[Any, ...]) -> None:
    """Only str hold ids pass; neutered, this raises AttributeError/no refusal instead."""
    with pytest.raises(
        SpatialGateContractError, match="active_holds must contain only strings"
    ):
        _validated_receipt_contents(
            (_verified_inertia(),), (_verified_extent(),), (1.0,), cast(Any, bad_holds)
        )


@pytest.mark.parametrize(
    "bad_holds",
    [(123,), (None,), (True,)],
    ids=["int", "none", "bool"],
)
def test_resealed_non_string_hold_receipt_verifies_false(
    bad_holds: tuple[Any, ...],
) -> None:
    """Forged-record verifier: correctly sealed int/None/bool hold receipt -> exact False."""
    forged = _sealed_valid_receipt(
        active_holds=cast(Any, bad_holds), epic_ready_to_close=False
    )
    _check(
        verify_spatial_receipt_digest(forged) is False,
        f"non-string hold receipt verified: {bad_holds!r}",
    )


def test_blank_active_hold_refused_and_empty_tuple_allowed() -> None:
    """Whitespace-only hold is refused as blank; () is the no-holds contract (ready)."""
    with pytest.raises(SpatialGateContractError, match="non-blank"):
        _validated_receipt_contents(
            (_verified_inertia(),), (_verified_extent(),), (1.0,), (" ",)
        )
    _ke, holds, ready = _validated_receipt_contents(
        (_verified_inertia(),), (_verified_extent(),), (1.0,), ()
    )
    _check(holds == () and ready is True, "empty holds must recompute ready=True")


# --- Guard 3: _nz (-0.0 -> 0.0) in canonical_payload, mass/moments -----------


def _direct_receipt(mass: float, first_moment: float) -> SpatialRigorReceiptV1:
    """Direct construction (builder bypassed) with the given mass/moment signs."""
    return SpatialRigorReceiptV1(
        "spatial_rigor_receipt_v1",
        FRAME_ID,
        UNITS,
        (
            SpatialInertiaAudit(
                "thin_rod", mass, (first_moment, 0.01, 0.02), 0.0, False
            ),
        ),
        (ExtentParityAudit("models/golfer.xml", "box", "VERIFIED", 0.0),),
        (0.0,),
        (),
        False,
        "",
    )


def test_negative_zero_mass_and_moment_digest_equals_positive_zero() -> None:
    """_nz identity neutering makes the -0.0 payload digest differ from 0.0."""
    neg = _direct_receipt(-0.0, -0.0)
    pos = _direct_receipt(0.0, 0.0)
    digest_neg = hashlib.sha256(neg.to_canonical_json().encode("utf-8")).hexdigest()
    digest_pos = hashlib.sha256(pos.to_canonical_json().encode("utf-8")).hexdigest()
    _check(digest_neg == digest_pos, "-0.0 mass/moment digest drift vs 0.0")
    # Determinism: recomputation is stable within the same test.
    again = hashlib.sha256(neg.to_canonical_json().encode("utf-8")).hexdigest()
    _check(again == digest_neg, "canonical digest is not deterministic")
    _check('"-0.0"' not in neg.to_canonical_json(), "signed zero leaked into payload")


def test_nonfinite_mass_never_produces_a_digest() -> None:
    """NaN/inf mass: re-validation refuses typed; direct payload refuses to serialize."""
    bad = SpatialInertiaAudit("thin_rod", float("nan"), (0.01, 0.01, 0.02), 0.0, False)
    with pytest.raises(SpatialGateContractError):
        _validated_receipt_contents((bad,), (_verified_extent(),), (1.0,), ())
    direct = _direct_receipt(float("inf"), 0.01)
    with pytest.raises(ValueError, match="Out of range"):
        direct.to_canonical_json()
