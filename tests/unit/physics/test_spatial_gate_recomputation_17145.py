"""Pin verifier recomputation paths in the spatial inertia gate (#17145).

Spec: band2-upstreamdrift-20261223-6662
(UD#17145 recomputation paths; Refs #17145)

Test-only slice: no runtime behaviour changes. Every test builds a
*discriminating* forged record: its stored/sealed verdict disagrees with
the verdict recomputed from its own contents, the record is resealed so
its stored digest matches its content exactly, and the verifier must
still refuse it. Under the M-cache mutant (return the sealed verdict)
each forged-record test goes red; under the honest verifier each goes
green. Probe E for gap 2: neutering ``receipt.epic_ready_to_close ==
ready`` in ``verify_spatial_receipt_digest`` turns the ready-flag tests
red and leaves the rest green (recorded in the PR).

Two gaps from the issue are pinned here:

1. No silent digest fallback: this module's reseal helper has no
   ``except`` that substitutes a placeholder digest. An unserializable
   forged payload surfaces as the serialization error, and every real
   reseal asserts its digest is not the ``"0" * 64`` placeholder before
   use, so a forged-record assertion can never pass vacuously on a
   digest mismatch alone.
2. The recomputed ready verdict: ``verify_spatial_receipt_digest``
   re-checks ``receipt.epic_ready_to_close == ready`` where ``ready`` is
   recomputed from the receipt's own audits and holds. Both directions
   are pinned (stored False / recomputed True and the mirror).

Conditional spec rows recorded from investigation: no memoisation or
cache exists in the verifier (row R5 does not apply -- every verify call
recomputes from the supplied receipt), and no transform is consumed on
the recomputation path (row R4 does not apply; transforms are consumed
at audit construction only). Row R6 (canonical-payload interplay) is
pinned indirectly: resealing canonicalizes the forged payload, so the
stored digest always matches the canonical form the verifier recomputes.

The runtime module lands with #16900, which is not yet on ``main``, so
this PR must merge after #16900. Until the gate file exists on the base,
the module skips at collection (``find_spec`` absence only, below); once
the file is present the imports are plain, so a renamed symbol or broken
transitive import fails at collection instead of skipping. Verified
against the #16900 runtime staged locally.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
from dataclasses import replace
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

_PLACEHOLDER_DIGEST = "0" * 64


def _check(condition: bool, message: str) -> None:
    """python -O safe assertion helper (zero bare assert dependency)."""
    if not condition:
        raise AssertionError(message)


def test_gate_runtime_present_not_skipped() -> None:
    """Reaching this test proves the recomputation tests executed, not skipped."""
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


def _honest_receipt() -> SpatialRigorReceiptV1:
    honest = build_spatial_rigor_receipt(
        inertia_audits=(_verified_inertia(),),
        extent_audits=(_verified_extent(),),
        rotational_ke_samples_j=(1.0,),
    )
    _check(
        verify_spatial_receipt_digest(honest) is True, "honest receipt does not verify"
    )
    return honest


def _reseal(draft: SpatialRigorReceiptV1) -> SpatialRigorReceiptV1:
    """Seal a forged draft with its real digest -- no fallback, ever.

    Gap 1 fix: there is deliberately no ``try``/``except`` here. If the
    forged payload cannot be serialized, the ``ValueError`` propagates and
    the test errors instead of sealing a placeholder digest that would
    make the verifier's ``False`` vacuous (a plain digest mismatch).
    """
    _check(draft.receipt_sha256 == "", "reseal expects a cleared digest field")
    digest = hashlib.sha256(draft.to_canonical_json().encode("utf-8")).hexdigest()
    _check(
        digest != _PLACEHOLDER_DIGEST and len(digest) == 64,
        "reseal produced a placeholder/short digest",
    )
    _check(
        all(c in "0123456789abcdef" for c in digest),
        "reseal produced a non-hex digest",
    )
    return replace(draft, receipt_sha256=digest)


def _sealed_valid_receipt(**overrides: Any) -> SpatialRigorReceiptV1:
    """Seal an otherwise honest receipt after one field override (reseal helper)."""
    honest = _honest_receipt()
    return _reseal(replace(honest, receipt_sha256="", **overrides))


def _independent_digest(receipt: SpatialRigorReceiptV1) -> str:
    """Digest recomputed in the test from first principles (not via the verifier)."""
    draft = replace(receipt, receipt_sha256="")
    return hashlib.sha256(draft.to_canonical_json().encode("utf-8")).hexdigest()


def _recomputed_ready(receipt: SpatialRigorReceiptV1) -> bool:
    _ke, _holds, ready = _validated_receipt_contents(
        receipt.inertia_audits,
        receipt.extent_audits,
        receipt.rotational_ke_samples_j,
        receipt.active_holds,
    )
    return ready


# --- Gap 1: no silent placeholder-digest fallback ----------------------------


def test_reseal_digest_is_real_and_matches_content() -> None:
    """A resealed forgery carries its true digest, never the placeholder.

    This is what makes the verdict tests below non-vacuous: when the
    verifier later returns False it cannot be merely reporting a digest
    mismatch against a substituted ``"0" * 64`` -- the stored digest is
    proven equal to the independently recomputed digest of the content.
    """
    forged = _sealed_valid_receipt(epic_ready_to_close=False)
    _check(
        forged.receipt_sha256 != _PLACEHOLDER_DIGEST,
        "reseal fell back to the placeholder digest",
    )
    _check(
        forged.receipt_sha256 == _independent_digest(forged),
        "stored digest does not match the forged content",
    )


def test_unserializable_forged_payload_surfaces_instead_of_placeholder() -> None:
    """An infinite mass cannot be sealed: the error surfaces, no receipt emerges."""
    honest = _honest_receipt()
    bad_audit = replace(honest.inertia_audits[0], mass_kg=float("inf"))
    draft = replace(honest, inertia_audits=(bad_audit,), receipt_sha256="")
    with pytest.raises(ValueError, match="Out of range"):
        _reseal(draft)


# --- Gap 2 / spec R3: recomputed ready verdict, both directions --------------


def test_forged_ready_false_refused_when_recomputed_ready_true() -> None:
    """Stored ready=False vs recomputed True: only the ready check can refuse."""
    forged = _sealed_valid_receipt(epic_ready_to_close=False)
    _check(forged.epic_ready_to_close is False, "fixture: stored ready must be False")
    _check(
        forged.receipt_sha256 == _independent_digest(forged),
        "fixture: digest must match content so only recomputation can refuse",
    )
    _check(
        _recomputed_ready(forged) is True,
        "fixture: recomputed verdict must be ready=True for honest audits/holds",
    )
    _check(
        verify_spatial_receipt_digest(forged) is False,
        "receipt with flipped ready flag verified (M-cache on ready verdict)",
    )


def test_forged_ready_true_refused_when_recomputed_ready_false() -> None:
    """Mirror: an active hold recomputes ready=False; stored True must refuse."""
    honest_with_hold = build_spatial_rigor_receipt(
        inertia_audits=(_verified_inertia(),),
        extent_audits=(_verified_extent(),),
        rotational_ke_samples_j=(1.0,),
        active_holds=("hold-16387",),
    )
    _check(
        honest_with_hold.epic_ready_to_close is False
        and verify_spatial_receipt_digest(honest_with_hold) is True,
        "fixture: honest held receipt must carry ready=False and verify",
    )
    forged = _reseal(
        replace(honest_with_hold, receipt_sha256="", epic_ready_to_close=True)
    )
    _check(forged.epic_ready_to_close is True, "fixture: stored ready must be True")
    _check(
        forged.receipt_sha256 == _independent_digest(forged),
        "fixture: digest must match content so only recomputation can refuse",
    )
    _check(
        _recomputed_ready(forged) is False,
        "fixture: recomputed verdict must be ready=False under an active hold",
    )
    _check(
        verify_spatial_receipt_digest(forged) is False,
        "held receipt with forged ready=True verified (M-cache on ready verdict)",
    )


def test_ready_verdict_independent_of_sealed_value_and_deterministic() -> None:
    """Same contents, two sealed ready values: both refuse; honest verifies twice."""
    honest = _honest_receipt()
    _check(
        verify_spatial_receipt_digest(honest) is True
        and verify_spatial_receipt_digest(honest) is True,
        "honest receipt must verify deterministically",
    )
    expected = _recomputed_ready(honest)
    for stored in (False, True):
        sealed = _sealed_valid_receipt(epic_ready_to_close=stored)
        _check(
            verify_spatial_receipt_digest(sealed) is (stored == expected),
            f"receipt sealed with ready={stored!r} must verify iff it equals "
            f"the recomputed verdict {expected!r}",
        )


# --- Spec R1/R2: component verdicts are recomputed, not read from the seal ---


def test_forged_extent_parity_error_refused_despite_correct_digest() -> None:
    """Extent parity error above tolerance: recomputed refusal, digest correct.

    The stored ready flag is True -- the honest verdict for these audits
    -- so the ready-flag comparison alone would pass. Only the extent
    parity recomputation can refuse this record: a verifier that read
    the sealed verdict, or that skipped the parity re-check, would
    accept it.
    """
    honest = _honest_receipt()
    bad_extent = replace(honest.extent_audits[0], max_abs_err_m=1.0)
    forged = _reseal(
        replace(
            honest,
            extent_audits=(bad_extent,),
            epic_ready_to_close=True,
            receipt_sha256="",
        )
    )
    _check(
        forged.epic_ready_to_close is True,
        "fixture: stored ready must be the honest True so only the "
        "extent recomputation can refuse",
    )
    _check(
        forged.receipt_sha256 == _independent_digest(forged),
        "fixture: digest must match content so only recomputation can refuse",
    )
    with pytest.raises(SpatialGateContractError, match="parity error"):
        _validated_receipt_contents(
            forged.inertia_audits,
            forged.extent_audits,
            forged.rotational_ke_samples_j,
            forged.active_holds,
        )
    _check(
        verify_spatial_receipt_digest(forged) is False,
        "extent parity forgery verified (M-cache on extent verdict)",
    )


def test_forged_inertia_triangle_margin_refused_despite_correct_digest() -> None:
    """Inertia margin inconsistent with its own moments: recomputed refusal.

    The expected margin is computed independently in the test from the
    audit's principal moments (``l1 - (l3 - l2)``); the honest audit's
    stored margin must match it at relative tolerance, the forged one
    must not -- and the verifier must refuse the forged record even
    though its digest is correct and its stored ready flag is True, the
    honest verdict, so the ready-flag comparison alone would pass and
    only the margin recomputation can refuse it.
    """
    honest = _honest_receipt()
    audit = honest.inertia_audits[0]
    l1, l2, l3 = audit.principal_moments_kgm2
    expected_margin = l1 - (l3 - l2)
    _check(
        math.isclose(
            audit.triangle_margin_kgm2,
            expected_margin,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ),
        "fixture: honest margin must match independent recomputation",
    )
    bad_inertia = replace(audit, triangle_margin_kgm2=expected_margin + 1.0)
    forged = _reseal(
        replace(
            honest,
            inertia_audits=(bad_inertia,),
            epic_ready_to_close=True,
            receipt_sha256="",
        )
    )
    _check(
        forged.epic_ready_to_close is True,
        "fixture: stored ready must be the honest True so only the "
        "margin recomputation can refuse",
    )
    _check(
        forged.receipt_sha256 == _independent_digest(forged),
        "fixture: digest must match content so only recomputation can refuse",
    )
    _check(
        not math.isclose(
            bad_inertia.triangle_margin_kgm2,
            expected_margin,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ),
        "fixture: forged margin must disagree with independent recomputation",
    )
    with pytest.raises(SpatialGateContractError, match="triangle margin"):
        _validated_receipt_contents(
            forged.inertia_audits,
            forged.extent_audits,
            forged.rotational_ke_samples_j,
            forged.active_holds,
        )
    _check(
        verify_spatial_receipt_digest(forged) is False,
        "inertia margin forgery verified (M-cache on inertia verdict)",
    )


# --- Design-by-Contract edges on the recomputation inputs --------------------


@pytest.mark.parametrize(
    "bad_ready",
    [1, 0, "true", None],
    ids=["int-one", "int-zero", "string", "none"],
)
def test_non_bool_ready_flag_refused_despite_correct_digest(
    bad_ready: Any,
) -> None:
    """bool is not int here: a non-bool ready flag refuses even when resealed."""
    forged = _sealed_valid_receipt(epic_ready_to_close=cast(Any, bad_ready))
    _check(
        forged.receipt_sha256 == _independent_digest(forged),
        "fixture: digest must match content so only the type check can refuse",
    )
    _check(
        verify_spatial_receipt_digest(forged) is False,
        f"receipt with ready={bad_ready!r} ({type(bad_ready).__name__}) verified",
    )


@pytest.mark.parametrize(
    "bad_err",
    [float("nan"), float("inf"), float("-inf"), True, "0.0"],
    ids=["nan", "inf", "-inf", "bool", "string"],
)
def test_nonfinite_or_wrong_type_extent_error_refused(bad_err: Any) -> None:
    """NaN/inf/bool/str parity errors: typed refusal direct, False via verifier.

    The digest field is a well-formed hex string that cannot match the
    (unserializable) content, so the direct ``_validated_receipt_contents``
    refusal is the pin for the recomputation path; the verifier refusal
    is asserted as the public-surface behaviour.
    """
    honest = _honest_receipt()
    bad_extent = replace(honest.extent_audits[0], max_abs_err_m=cast(Any, bad_err))
    forged = replace(
        honest,
        extent_audits=(bad_extent,),
        epic_ready_to_close=False,
        receipt_sha256="f" * 64,
    )
    with pytest.raises(SpatialGateContractError):
        _validated_receipt_contents(
            forged.inertia_audits,
            forged.extent_audits,
            forged.rotational_ke_samples_j,
            forged.active_holds,
        )
    _check(
        verify_spatial_receipt_digest(forged) is False,
        f"receipt with extent error {bad_err!r} verified",
    )
