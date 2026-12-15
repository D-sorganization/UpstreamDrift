"""Pinned subject profiles for multi-subject C3D matching (#15786 WP-1).

The epic's first acceptance line is that a fit carries explicit subject
provenance and "never silently falls back to an unscaled default golfer".
Nothing on the path from a capture id to a :class:`SubjectProfile` enforced
that: the capture registry knew *where* a swing file lived, and
:func:`~src.shared.python.motion_matching.anthropometry.whole_body` could scale
a table to any stature it was handed, but no seam bound the two. This module is
that seam.

Profiles are built from the frozen :class:`SubjectProfile` record in
:mod:`.model_library_contracts`, so they are content-addressed and save
directly into a ``ModelLibraryManifest``. Only subjects whose biometrics are a
declared input are pinned here; a registered capture with no pinned profile is
refused by name rather than defaulted, which is what keeps a later fit honest
about the body it matched.

The mass-closure helpers exist because :func:`whole_body` deliberately lists
each bilateral limb once and also carries the three trunk subdivisions. Summing
that mapping naively neither counts both sides nor avoids counting the trunk
twice, so "segment masses add up to the body" was not checkable anywhere.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType

from src.shared.python.contracts import require, require_positive
from src.shared.python.motion_matching.anthropometry import (
    DE_LEVA_MALE,
    SegmentParameters,
    whole_body,
)
from src.shared.python.motion_matching.model_library_contracts import SubjectProfile

__all__ = [
    "BILATERAL_SEGMENTS",
    "CAPTURE_O_HANDEDNESS",
    "CAPTURE_O_MASS_KG",
    "CAPTURE_O_STATURE_M",
    "MASS_CLOSURE_REL_TOL",
    "TRUNK_PART_SEGMENTS",
    "SubjectLibraryError",
    "SubjectMassClosureError",
    "SubjectProfileUnavailable",
    "UnknownSubjectError",
    "body_mass_closure_kg",
    "capture_o_profile",
    "fitted_segment_set",
    "inertia_scaling_residual",
    "require_body_mass_closure",
    "segment_set",
    "subject_profile_for_capture",
]

#: capture-O biometrics as revised by the owner on 2026-11-25 (epic #15786).
#: These supersede the earlier 1.956 m / 104.3 kg placeholder in the private
#: manifest; the private capture itself never reaches this repository.
CAPTURE_O_STATURE_M = 1.949
CAPTURE_O_MASS_KG = 106.6
CAPTURE_O_HANDEDNESS = "right"

#: Limbs that exist on both sides, so one table row stands for two segments.
BILATERAL_SEGMENTS = frozenset(
    {"upper_arm", "forearm", "hand", "thigh", "shank", "foot"}
)

#: Rows that subdivide ``trunk`` rather than adding to it (de Leva Table 4).
TRUNK_PART_SEGMENTS = frozenset({"upper_trunk", "middle_trunk", "lower_trunk"})

#: de Leva prints each mass as a percentage to two decimals, so a correctly
#: closed set can still differ from 1.0 by a few hundredths of a percent.
MASS_CLOSURE_REL_TOL = 2e-4


class SubjectLibraryError(ValueError):
    """Base error for subject-profile lookups and body-mass closure checks."""


class UnknownSubjectError(SubjectLibraryError):
    """Raised when a capture id is not registered at all."""


class SubjectProfileUnavailable(SubjectLibraryError):
    """Raised when a registered capture has no pinned subject profile."""


class SubjectMassClosureError(SubjectLibraryError):
    """Raised when a segment set does not add up to the subject's body mass."""


def capture_o_profile() -> SubjectProfile:
    """The owner's pinned profile, sourced from the registry's capture digest.

    ``source_ref`` is the SHA-256 the public registry already pins for the
    capture-O driver file, so the profile is bound to the exact swing it
    describes without copying private data into this repository.
    """
    from src.motion_capture.capture_registry import capture_info

    return SubjectProfile(
        subject_id="capture-O",
        handedness=CAPTURE_O_HANDEDNESS,
        height_m=CAPTURE_O_STATURE_M,
        mass_kg=CAPTURE_O_MASS_KG,
        source_ref=capture_info("capture-O").sha256,
    )


def _pinned_profiles() -> Mapping[str, SubjectProfile]:
    """capture id -> the profile pinned for it.

    Deliberately sparse: an entry here is a claim about a real body, so
    unmeasured subjects stay absent and their captures are refused. Built on
    call so importing this module never reads the capture registry.
    """
    return MappingProxyType({"capture-O": capture_o_profile()})


def subject_profile_for_capture(
    capture_id: str, *, require_data: bool = False
) -> SubjectProfile:
    """Return the pinned profile for ``capture_id``, refusing to guess one.

    ``require_data`` additionally resolves the capture file, so a caller about
    to fit can fail on missing private data instead of on a stale profile.
    """
    from src.motion_capture.capture_registry import (
        UnknownCaptureError,
        capture_info,
        resolve_capture,
    )

    try:
        capture_info(capture_id)
    except UnknownCaptureError as exc:
        raise UnknownSubjectError(
            f"{capture_id!r} is not in data/capture_registry.json; register the "
            "capture and pin its biometrics before matching it"
        ) from exc

    profile = _pinned_profiles().get(capture_id)
    if profile is None:
        raise SubjectProfileUnavailable(
            f"no pinned SubjectProfile for {capture_id!r}; deriving one from the "
            "capture would be a measurement, not a lookup"
        )

    if require_data:
        resolve_capture(capture_id)
    return profile


def segment_set(profile: SubjectProfile) -> Mapping[str, SegmentParameters]:
    """Every de Leva row scaled to ``profile`` (bilateral limbs listed once)."""
    return MappingProxyType(whole_body(profile.height_m, profile.mass_kg))


def body_mass_closure_kg(segments: Mapping[str, SegmentParameters]) -> float:
    """Body mass implied by ``segments``, counting both sides of each limb.

    Trunk subdivisions are skipped when the whole trunk row is present, since
    the three parts add up to it rather than to more than it.
    """
    total = 0.0
    carries_trunk = "trunk" in segments
    for name, params in segments.items():
        if carries_trunk and name in TRUNK_PART_SEGMENTS:
            continue
        sides = 2 if name in BILATERAL_SEGMENTS else 1
        total += params.mass_kg * sides
    return total


def require_body_mass_closure(
    segments: Mapping[str, SegmentParameters],
    mass_kg: float,
    *,
    rel_tol: float = MASS_CLOSURE_REL_TOL,
) -> float:
    """Return the closure total, or name the deficit when the set is short.

    A fit that carries segments which do not add up to the declared body mass
    reports forces and energies for a body that weighs something else, so this
    is checked before a model is trusted rather than after.
    """
    require(bool(segments), "at least one scaled segment is required")
    require_positive(mass_kg, "mass_kg")

    closure = body_mass_closure_kg(segments)
    deficit = closure - mass_kg
    if abs(deficit) > rel_tol * mass_kg:
        raise SubjectMassClosureError(
            f"scaled segment masses sum to {closure:.3f} kg, a deficit of "
            f"{deficit:+.3f} kg against body mass {mass_kg} kg "
            f"(tolerance {rel_tol:.1e} relative)"
        )
    return closure


def _require_finite_positive(value: float, name: str) -> None:
    """``require_positive`` lets NaN and +inf through; a fit must not."""
    require(
        math.isfinite(value) and value > 0.0,
        f"{name} must be finite and positive (got {value})",
    )


def fitted_segment_set(
    profile: SubjectProfile, fitted_lengths_m: Mapping[str, float]
) -> Mapping[str, SegmentParameters]:
    """Segment set with marker-fitted lengths carried into COM and inertia.

    Lengths come from the marker fit; mass stays the de Leva fraction of the
    declared body mass, so the set still closes on ``profile.mass_kg``. Centre
    of mass and the principal inertias are recomputed from the fitted length
    (``m (k L)^2`` with the tabulated radii), so a longer fitted limb is not
    left with the inertia of the stature-scaled default. Segments absent from
    ``fitted_lengths_m`` are returned unchanged.

    Precondition: every name is a table segment and every length is finite
    and positive. Postcondition: unfitted segments are bit-identical to
    :func:`segment_set`.
    """
    base = dict(segment_set(profile))
    for name, length in fitted_lengths_m.items():
        if name not in DE_LEVA_MALE:
            raise SubjectLibraryError(
                f"unknown segment {name!r}; known: {sorted(DE_LEVA_MALE)}"
            )
        _require_finite_positive(length, f"fitted length of {name}")
        row = DE_LEVA_MALE[name]
        mass = base[name].mass_kg
        inertia = tuple(float(mass * (k * length) ** 2) for k in row.radii)
        base[name] = SegmentParameters(
            length_m=float(length),
            mass_kg=mass,
            com_from_proximal_m=row.com_fraction * float(length),
            inertia_principal_kg_m2=(inertia[0], inertia[1], inertia[2]),
        )
    return MappingProxyType(base)


def inertia_scaling_residual(
    segments: Mapping[str, SegmentParameters],
    reference: Mapping[str, SegmentParameters],
    *,
    mass_ratio: float,
    length_ratio: float,
) -> float:
    """Largest relative departure of ``segments`` inertia from ``m * s**2``.

    Each principal inertia of ``segments`` is compared with the matching
    ``reference`` inertia scaled by ``mass_ratio * length_ratio**2``. Zero
    means every axis of every segment scales exactly; a subject carrying the
    unscaled default inertias reports a large residual instead of passing.
    """
    _require_finite_positive(mass_ratio, "mass_ratio")
    _require_finite_positive(length_ratio, "length_ratio")
    missing = sorted(set(reference) - set(segments))
    if missing:
        raise SubjectLibraryError(f"segments missing against reference: {missing}")
    factor = mass_ratio * length_ratio**2
    worst = 0.0
    for name, ref in reference.items():
        for got, base in zip(
            segments[name].inertia_principal_kg_m2,
            ref.inertia_principal_kg_m2,
            strict=True,
        ):
            expected = base * factor
            worst = max(worst, abs(got - expected) / expected)
    return worst
