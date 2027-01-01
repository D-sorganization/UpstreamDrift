"""Marker-fitted segment dimensions and inertia scaling (#15786 WP-1, #15296).

Red-first contract tests. Floating-base Newton-Euler wrench inference reads each
segment's mass, centre of mass and inertia, so a subject fitted with
tour-average inertias biases every inferred torque. Inertia must follow
``m * s**2`` when a segment's length scales by ``s`` and its mass by ``m``, and a
marker-fitted length must flow through to centre of mass and inertia while the
mass (a fraction of the declared body mass) stays closed.
"""

from __future__ import annotations

import dataclasses
import math
import subprocess
import sys
from pathlib import Path

import pytest

from src.shared.python.contracts import PreconditionError
from src.shared.python.motion_matching.anthropometry import (
    DE_LEVA_MALE,
    REFERENCE_MASS_KG,
    REFERENCE_STATURE_M,
    whole_body,
)
from src.shared.python.motion_matching.subject_library import (
    SubjectLibraryError,
    body_mass_closure_kg,
    capture_o_profile,
    fitted_segment_set,
    inertia_scaling_residual,
    require_body_mass_closure,
    segment_set,
)

pytestmark = pytest.mark.unit


def test_inertia_scales_as_mass_times_length_squared() -> None:
    """Capture-O vs the tour-average reference follows I ∝ m·s² on every axis."""
    profile = capture_o_profile()
    reference = whole_body(REFERENCE_STATURE_M, REFERENCE_MASS_KG)
    residual = inertia_scaling_residual(
        segment_set(profile),
        reference,
        mass_ratio=profile.mass_kg / REFERENCE_MASS_KG,
        length_ratio=profile.height_m / REFERENCE_STATURE_M,
    )
    assert residual < 1e-9


def test_scaling_residual_detects_unscaled_default_inertia() -> None:
    """Handing back the unscaled reference inertias is flagged, not accepted."""
    profile = capture_o_profile()
    reference = whole_body(REFERENCE_STATURE_M, REFERENCE_MASS_KG)
    residual = inertia_scaling_residual(
        reference,
        reference,
        mass_ratio=profile.mass_kg / REFERENCE_MASS_KG,
        length_ratio=profile.height_m / REFERENCE_STATURE_M,
    )
    assert residual > 0.25


def test_scaling_residual_requires_positive_ratios_and_matching_segments() -> None:
    reference = whole_body(REFERENCE_STATURE_M, REFERENCE_MASS_KG)
    with pytest.raises(PreconditionError):
        inertia_scaling_residual(reference, reference, mass_ratio=0.0, length_ratio=1.0)
    with pytest.raises(SubjectLibraryError, match="forearm"):
        inertia_scaling_residual(
            {k: v for k, v in reference.items() if k != "forearm"},
            reference,
            mass_ratio=1.0,
            length_ratio=1.0,
        )


def test_fitted_length_flows_to_com_and_inertia_with_mass_unchanged() -> None:
    profile = capture_o_profile()
    base = segment_set(profile)
    fitted_len = 1.07 * base["forearm"].length_m
    fitted = fitted_segment_set(profile, {"forearm": fitted_len})
    row = DE_LEVA_MALE["forearm"]
    assert fitted["forearm"].length_m == pytest.approx(fitted_len)
    assert fitted["forearm"].mass_kg == pytest.approx(base["forearm"].mass_kg)
    assert fitted["forearm"].com_from_proximal_m == pytest.approx(
        row.com_fraction * fitted_len
    )
    for fit_i, base_i in zip(
        fitted["forearm"].inertia_principal_kg_m2,
        base["forearm"].inertia_principal_kg_m2,
        strict=True,
    ):
        assert fit_i == pytest.approx(base_i * 1.07**2, rel=1e-9)


def test_unfitted_segments_are_untouched_and_mass_still_closes() -> None:
    profile = capture_o_profile()
    base = segment_set(profile)
    fitted = fitted_segment_set(
        profile, {"upper_arm": 0.98 * base["upper_arm"].length_m}
    )
    for name in set(base) - {"upper_arm"}:
        assert fitted[name] == base[name]
    closure = require_body_mass_closure(fitted, profile.mass_kg)
    assert closure == pytest.approx(body_mass_closure_kg(base))


def test_fitted_set_refuses_unknown_or_nonpositive_lengths() -> None:
    profile = capture_o_profile()
    with pytest.raises(SubjectLibraryError, match="wing"):
        fitted_segment_set(profile, {"wing": 0.3})
    for bad in (0.0, -0.1, math.nan, math.inf):
        with pytest.raises(PreconditionError):
            fitted_segment_set(profile, {"forearm": bad})


@pytest.mark.parametrize("bad", [True, "0.3", None, 10**400, 1e200, 1e-200])
def test_fitted_length_refuses_non_real_and_unrepresentable_values(
    bad: object,
) -> None:
    """A length that cannot give a finite positive inertia must not be stored."""
    profile = capture_o_profile()
    with pytest.raises(PreconditionError):
        fitted_segment_set(profile, {"forearm": bad})  # type: ignore[dict-item]


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_scaling_residual_refuses_non_finite_inertia(bad: float) -> None:
    """``max(0.0, nan)`` is 0.0, so a NaN inertia must not read as exact."""
    reference = whole_body(REFERENCE_STATURE_M, REFERENCE_MASS_KG)
    broken = dict(reference)
    broken["forearm"] = dataclasses.replace(
        reference["forearm"], inertia_principal_kg_m2=(bad, bad, bad)
    )
    for segments, against in ((broken, reference), (reference, broken)):
        with pytest.raises(PreconditionError):
            inertia_scaling_residual(
                segments, against, mass_ratio=1.0, length_ratio=1.0
            )


def test_scaling_residual_refuses_an_empty_reference() -> None:
    """Comparing against nothing is not evidence of exact scaling."""
    reference = whole_body(REFERENCE_STATURE_M, REFERENCE_MASS_KG)
    with pytest.raises(PreconditionError):
        inertia_scaling_residual(reference, {}, mass_ratio=1.0, length_ratio=1.0)


def test_refusals_hold_when_contracts_are_disabled() -> None:
    """``python -O`` turns ``require`` into a no-op; these guards must not."""
    script = (
        "from src.shared.python.contracts import PreconditionError\n"
        "from src.shared.python.motion_matching.subject_library import (\n"
        "    capture_o_profile, fitted_segment_set)\n"
        "try:\n"
        "    fitted_segment_set(capture_o_profile(), {'forearm': -1.0})\n"
        "except PreconditionError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    done = subprocess.run(  # noqa: S603 - fixed interpreter and literal script
        [sys.executable, "-O", "-c", script],
        cwd=Path(__file__).resolve().parents[3],
        check=False,
        timeout=50,
    )
    assert done.returncode == 0
