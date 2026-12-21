"""Caller-tolerance bound for the scaled-inertia verifier (#16988).

Finding F6 of the post-merge audit of #16976: ``verify_scaled_segment_consistency``
took ``rtol``/``atol_kgm2`` from its caller and never bounded them, so a forged
record verified clean under an oversized tolerance. The receipt/verifier pair is
the only tamper check downstream consumers treat as sealed evidence, so the
tolerance accepted at that entry point is non-widening.

Model: muse/muse-ember-1.1
"""

from __future__ import annotations

import inspect
from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.motion_matching import opensim_inertia_gate as oig

from .test_opensim_inertia_gate_13991 import _fixture_segments

pytestmark = pytest.mark.unit

_FORGED_MASS_KG = 999.0


def _honest_pair() -> tuple[oig.SegmentInertiaSpec, oig.ScaledSegmentRecord, float]:
    """Reference segment plus the correctly scaled record the gate must accept."""
    refs = _fixture_segments()
    bundle = oig.scale_segments_mass_inertia(
        refs,
        {"pelvis": (1.04, 1.02, 1.05), "thigh_r": (0.97, 0.97, 1.08)},
        target_total_mass_kg=23.10,
        frame_id="z_up_rh",
        unit_system="SI",
    )
    return refs[0], bundle.segments[0], bundle.density_factor


def _forged_pair() -> tuple[oig.SegmentInertiaSpec, oig.ScaledSegmentRecord, float]:
    """Same bundle with a forged ``mass_kg``; every other field stays honest."""
    ref, cand, alpha = _honest_pair()
    return ref, replace(cand, mass_kg=_FORGED_MASS_KG), alpha


def test_oversized_rtol_and_atol_no_longer_bless_forged_bundle() -> None:
    """The audit probe: mass=999 kg must not verify under rtol=atol=1e6."""
    ref, forged, alpha = _forged_pair()
    with pytest.raises(oig.InertiaNumericHygieneError):
        oig.verify_scaled_segment_consistency(
            ref, forged, density_factor=alpha, rtol=1.0e6, atol_kgm2=1.0e6
        )


@pytest.mark.parametrize("rtol", [1.0e-6 * 1.0000001, 1.0e-5, 1.0e-3, 1.0, 1.0e150])
def test_rejects_rtol_above_the_non_widening_cap(rtol: float) -> None:
    ref, cand, alpha = _honest_pair()
    with pytest.raises(oig.InertiaNumericHygieneError):
        oig.verify_scaled_segment_consistency(
            ref, cand, density_factor=alpha, rtol=rtol
        )


@pytest.mark.parametrize(
    "atol_kgm2", [1.0e-9 * 1.0000001, 1.0e-8, 1.0e-3, 1.0, 1.0e150]
)
def test_rejects_atol_above_the_non_widening_cap(atol_kgm2: float) -> None:
    ref, cand, alpha = _honest_pair()
    with pytest.raises(oig.InertiaNumericHygieneError):
        oig.verify_scaled_segment_consistency(
            ref, cand, density_factor=alpha, atol_kgm2=atol_kgm2
        )


def test_caps_match_the_governed_values_and_defaults_sit_inside_them() -> None:
    """Lock the clamp so widening it later is a test-visible decision."""
    assert oig.MAX_VERIFIER_RTOL == 1.0e-6
    assert oig.MAX_VERIFIER_ATOL_KGM2 == 1.0e-9
    sig = inspect.signature(oig.verify_scaled_segment_consistency)
    rtol_default = sig.parameters["rtol"].default
    atol_default = sig.parameters["atol_kgm2"].default
    assert rtol_default == 1.0e-9
    assert atol_default == 1.0e-12
    assert 0.0 <= rtol_default <= oig.MAX_VERIFIER_RTOL
    assert 0.0 <= atol_default <= oig.MAX_VERIFIER_ATOL_KGM2


@pytest.mark.parametrize("rtol", [float("nan"), float("inf"), -float("inf"), -1.0])
def test_rejects_non_finite_or_negative_rtol(rtol: float) -> None:
    ref, cand, alpha = _honest_pair()
    with pytest.raises(oig.InertiaNumericHygieneError):
        oig.verify_scaled_segment_consistency(
            ref, cand, density_factor=alpha, rtol=rtol
        )


@pytest.mark.parametrize("atol_kgm2", [float("nan"), float("inf"), -float("inf"), -1.0])
def test_rejects_non_finite_or_negative_atol(atol_kgm2: float) -> None:
    ref, cand, alpha = _honest_pair()
    with pytest.raises(oig.InertiaNumericHygieneError):
        oig.verify_scaled_segment_consistency(
            ref, cand, density_factor=alpha, atol_kgm2=atol_kgm2
        )


@pytest.mark.parametrize("rtol", [True, np.bool_(True), "1e-9", np.array(True)])
@pytest.mark.parametrize("atol_kgm2", [True, np.bool_(True), "1e-12", np.array(b"1")])
def test_rejects_non_numeric_tolerance_scalars(rtol: object, atol_kgm2: object) -> None:
    ref, cand, alpha = _honest_pair()
    with pytest.raises(oig.InertiaNumericHygieneError):
        oig.verify_scaled_segment_consistency(
            ref,
            cand,
            density_factor=alpha,
            rtol=rtol,  # type: ignore[arg-type]
            atol_kgm2=atol_kgm2,  # type: ignore[arg-type]
        )


def test_clamp_boundary_and_extremes_still_verify_an_honest_bundle() -> None:
    """Tightest (exact zero, including ``-0.0``) and widest legal tolerances pass."""
    ref, cand, alpha = _honest_pair()
    for rtol, atol_kgm2 in (
        (0.0, 0.0),
        (-0.0, -0.0),
        (1.0e-9, 1.0e-12),
        (oig.MAX_VERIFIER_RTOL, oig.MAX_VERIFIER_ATOL_KGM2),
    ):
        oig.verify_scaled_segment_consistency(
            ref, cand, density_factor=alpha, rtol=rtol, atol_kgm2=atol_kgm2
        )


def test_forged_bundle_still_fails_at_default_tolerances() -> None:
    """The clamp must not become a bypass: defaults still raise the consistency error."""
    ref, forged, alpha = _forged_pair()
    with pytest.raises(oig.InertiaScalingConsistencyError):
        oig.verify_scaled_segment_consistency(ref, forged, density_factor=alpha)


def test_forged_bundle_still_fails_at_the_clamp_boundary() -> None:
    """Even the widest legal tolerance is far too tight to hide mass=999 kg."""
    ref, forged, alpha = _forged_pair()
    with pytest.raises(oig.InertiaScalingConsistencyError):
        oig.verify_scaled_segment_consistency(
            ref,
            forged,
            density_factor=alpha,
            rtol=oig.MAX_VERIFIER_RTOL,
            atol_kgm2=oig.MAX_VERIFIER_ATOL_KGM2,
        )
