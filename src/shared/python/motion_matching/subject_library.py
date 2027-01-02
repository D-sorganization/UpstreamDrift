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

import functools
import math
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

from src.shared.python.contracts import PreconditionError
from src.shared.python.motion_matching.anthropometry import (
    DE_LEVA_MALE,
    SegmentParameters,
    whole_body,
)
from src.shared.python.motion_matching.model_library_contracts import (
    MANIFEST_FILENAME,
    ModelLibraryManifest,
    ModelLibraryResolver,
    SubjectProfile,
    artifact_bytes,
    artifact_path,
    atomic_write_bytes,
    save_artifact,
)

__all__ = [
    "BILATERAL_SEGMENTS",
    "CAPTURE_O_HANDEDNESS",
    "CAPTURE_O_MASS_KG",
    "CAPTURE_O_STATURE_M",
    "MASS_CLOSURE_MAX_REL_TOL",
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
    "register_subject_profile",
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

#: Largest tolerance the closure gate accepts. A looser value would let a model
#: missing a whole limb register as closed, which defeats the gate.
MASS_CLOSURE_MAX_REL_TOL = 1e-2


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


def _real_float(value: object, name: str, error: type[Exception]) -> float:
    """Return ``value`` as a float, or raise ``error`` when it is not a real number.

    Rejects bool, strings, ``None``, sequences and integers too large for a
    float (``float(10**400)`` raises ``OverflowError``). Explicit raises, so it
    holds under ``python -O``.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise error(f"{name} must be a real number, got {type(value).__name__}")
    try:
        return float(value)
    except OverflowError:
        raise error(f"{name} is out of float range: {type(value).__name__}") from None


def _validated_rel_tol(rel_tol: object) -> float:
    """Return ``rel_tol`` when it is a finite real in ``(0, MASS_CLOSURE_MAX_REL_TOL]``.

    Checked in the body, not only by a decorator, so it still holds under
    ``python -O``. NaN, infinity, bool, non-numbers and oversized values would
    otherwise make the closure comparison always pass.
    """
    value = _real_float(rel_tol, "rel_tol", SubjectLibraryError)
    if not (math.isfinite(value) and 0.0 < value <= MASS_CLOSURE_MAX_REL_TOL):
        raise SubjectLibraryError(
            f"rel_tol must be finite and in (0, {MASS_CLOSURE_MAX_REL_TOL:g}], got {rel_tol!r}"
        )
    return value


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
    tol = _validated_rel_tol(rel_tol)
    # Explicit raises: contract decorators are no-ops under ``python -O``.
    if not segments:
        raise PreconditionError("at least one scaled segment is required")
    mass = _real_float(mass_kg, "mass_kg", PreconditionError)
    if not (math.isfinite(mass) and mass > 0.0):
        raise PreconditionError(f"mass_kg must be finite and positive, got {mass_kg!r}")

    closure = body_mass_closure_kg(segments)
    deficit = closure - mass
    if abs(deficit) > tol * mass:
        raise SubjectMassClosureError(
            f"scaled segment masses sum to {closure:.3f} kg, a deficit of "
            f"{deficit:+.3f} kg against body mass {mass_kg} kg "
            f"(tolerance {tol:.1e} relative)"
        )
    return closure


def register_subject_profile(
    library_root: Path,
    profile: SubjectProfile,
    *,
    rel_tol: float = MASS_CLOSURE_REL_TOL,
) -> tuple[SubjectProfile, ModelLibraryManifest]:
    """Verify mass closure, persist ``profile`` into the manifest, and verify loadback.

    Atomic with respect to the library directory: every check that can be made
    before writing is made first (types, tolerance, closure, directory layout,
    and a rebuild of the existing library). Files are written through a temp
    file and an atomic rename, and a profile file that already holds exactly
    these bytes is not rewritten. A failure after the first write restores the
    profile file and manifest to their previous bytes (or removes them) and
    removes the directories this call created.

    Raises:
        SubjectLibraryError: ``library_root``, ``profile`` or ``rel_tol`` has the
            wrong type or value (including a ``library_root`` that is, or lies
            under, a regular file), or the segment set does not close on the mass.
    """
    if not isinstance(library_root, Path):
        raise SubjectLibraryError(
            f"library_root must be a pathlib.Path, got {type(library_root).__name__}"
        )
    if not isinstance(profile, SubjectProfile):
        raise SubjectLibraryError(
            f"expected SubjectProfile, got {type(profile).__name__}"
        )
    tol = _validated_rel_tol(rel_tol)
    require_body_mass_closure(segment_set(profile), profile.mass_kg, rel_tol=tol)
    profile_path = artifact_path(library_root, profile)
    created_dirs = _missing_directories(profile_path.parent)
    if profile_path.exists() and not profile_path.is_file():
        raise SubjectLibraryError(f"{profile_path} exists but is not a regular file")
    manifest_path = library_root / MANIFEST_FILENAME
    if manifest_path.exists() and not manifest_path.is_file():
        raise SubjectLibraryError(f"{manifest_path} exists but is not a regular file")
    # Fails here, before anything is written, if a neighbouring artifact is invalid.
    ModelLibraryManifest.rebuild_from_directory(library_root)

    prior = {
        path: path.read_bytes() if path.is_file() else None
        for path in (profile_path, manifest_path)
    }
    try:
        # An identical file was already verified by the rebuild above;
        # rewriting it could only risk corrupting it.
        if prior[profile_path] != artifact_bytes(profile):
            save_artifact(library_root, profile)
        manifest = ModelLibraryManifest.rebuild_from_directory(library_root)
        manifest.save(library_root)
        ModelLibraryResolver.from_directory(library_root).resolve(
            profile.content_sha256, expected_kind="subject_profile"
        )
    except BaseException:
        _restore_library(prior, created_dirs)
        raise
    return profile, manifest


def _missing_directories(target: Path) -> tuple[Path, ...]:
    """Return the directories from ``target`` up that do not exist yet, deepest first.

    Raises ``SubjectLibraryError`` when the nearest existing ancestor (or
    ``target`` itself) is not a directory, before anything is written.
    """
    missing: list[Path] = []
    current = target
    while not current.exists() and current != current.parent:
        missing.append(current)
        current = current.parent
    if not current.is_dir():
        raise SubjectLibraryError(
            f"library path {current} must be a directory, not a regular file"
        )
    return tuple(missing)


def _restore_file(path: Path, before: bytes | None) -> None:
    """Put ``path`` back to ``before``, or remove it when it did not exist."""
    if before is None:
        path.unlink(missing_ok=True)
    elif not (path.is_file() and path.read_bytes() == before):
        atomic_write_bytes(path, before)


def _remove_if_empty(directory: Path) -> None:
    """Remove ``directory`` when it exists and is empty."""
    if directory.is_dir() and not any(directory.iterdir()):
        directory.rmdir()


def _restore_library(
    prior: Mapping[Path, bytes | None], created_dirs: tuple[Path, ...]
) -> None:
    """Undo a partial registration.

    Each file goes back to its previous bytes (or is removed if it did not
    exist), then the directories this call created are removed, deepest first,
    when they are empty. Every step is attempted even if an earlier one fails;
    the first failure is re-raised once the rollback is complete.
    """
    steps = [functools.partial(_restore_file, p, b) for p, b in prior.items()]
    steps += [functools.partial(_remove_if_empty, d) for d in created_dirs]
    first_error: BaseException | None = None
    for step in steps:
        try:
            step()
        except BaseException as exc:  # noqa: BLE001 - keep restoring; re-raised below
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


def _require_finite_positive(value: object, name: str) -> float:
    """Return ``value`` as a finite positive float, also under ``python -O``."""
    number = _real_float(value, name, PreconditionError)
    if not (math.isfinite(number) and number > 0.0):
        raise PreconditionError(f"{name} must be finite and positive, got {value!r}")
    return number


def _fitted_segment(name: str, mass_kg: float, length: object) -> SegmentParameters:
    """``name`` rebuilt at ``length``, refusing an unrepresentable inertia."""
    length_m = _require_finite_positive(length, f"fitted length of {name}")
    row = DE_LEVA_MALE[name]
    radius_x, radius_y, radius_z = (k * length_m for k in row.radii)
    inertia = (
        mass_kg * radius_x * radius_x,
        mass_kg * radius_y * radius_y,
        mass_kg * radius_z * radius_z,
    )
    for value in inertia:
        _require_finite_positive(value, f"inertia of {name} at length {length_m!r}")
    return SegmentParameters(
        length_m=length_m,
        mass_kg=mass_kg,
        com_from_proximal_m=row.com_fraction * length_m,
        inertia_principal_kg_m2=inertia,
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
        base[name] = _fitted_segment(name, base[name].mass_kg, length)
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
    mass_ratio = _require_finite_positive(mass_ratio, "mass_ratio")
    length_ratio = _require_finite_positive(length_ratio, "length_ratio")
    if not reference:
        raise PreconditionError("reference must list at least one segment")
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
            expected = _require_finite_positive(
                base * factor, f"scaled reference inertia of {name}"
            )
            _require_finite_positive(got, f"inertia of {name}")
            worst = max(worst, abs(got - expected) / expected)
    return worst
