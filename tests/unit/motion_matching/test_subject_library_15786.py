"""Subject-profile registry for multi-subject C3D matching (#15786 WP-1).

Red-first contract tests for the seam that binds a registered capture to an
immutable ``SubjectProfile`` and checks that the de Leva segment set scaled to
that profile closes on the subject's own body mass.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from src.motion_capture.capture_registry import CaptureDataUnavailable, capture_info
from src.shared.python.contracts import PreconditionError
from src.shared.python.core.handedness import HANDEDNESS_CHOICES
from src.shared.python.motion_matching.anthropometry import (
    DE_LEVA_MALE,
    REFERENCE_STATURE_M,
    SegmentParameters,
    whole_body,
)
from src.shared.python.motion_matching.model_library_contracts import (
    ModelLibraryManifest,
    ModelLibraryResolver,
    SubjectProfile,
    validate_immutable_ref,
)
from src.shared.python.motion_matching.subject_library import (
    BILATERAL_SEGMENTS,
    CAPTURE_O_MASS_KG,
    CAPTURE_O_STATURE_M,
    TRUNK_PART_SEGMENTS,
    SubjectLibraryError,
    SubjectMassClosureError,
    SubjectProfileUnavailable,
    UnknownSubjectError,
    body_mass_closure_kg,
    capture_o_profile,
    register_subject_profile,
    require_body_mass_closure,
    segment_set,
    subject_profile_for_capture,
)

pytestmark = pytest.mark.unit


def test_capture_o_profile_matches_the_owner_directive() -> None:
    """The capture-O profile carries the 2026-11-25 owner values, not a placeholder."""
    profile = capture_o_profile()
    assert isinstance(profile, SubjectProfile)
    assert profile.subject_id == "capture-O"
    assert profile.height_m == pytest.approx(CAPTURE_O_STATURE_M)
    assert profile.mass_kg == pytest.approx(CAPTURE_O_MASS_KG)
    assert profile.handedness in HANDEDNESS_CHOICES


def test_capture_o_profile_is_bound_to_the_pinned_capture_digest() -> None:
    """source_ref is the registry's pinned SHA-256 for capture-O, not a loose tag."""
    profile = capture_o_profile()
    assert profile.source_ref == capture_info("capture-O").sha256
    assert validate_immutable_ref(str(profile.source_ref), label="source_ref")


def test_profile_is_content_addressed_and_deterministic() -> None:
    """Two constructions agree, so downstream manifests stay reproducible."""
    first = capture_o_profile()
    validate_immutable_ref(first.content_sha256, label="content_sha256")
    assert first.content_sha256 == capture_o_profile().content_sha256


def test_unknown_capture_is_refused_rather_than_defaulted() -> None:
    """An unregistered capture id fails closed; no unscaled default golfer is handed back."""
    with pytest.raises(UnknownSubjectError):
        subject_profile_for_capture("capture-nope")


def test_registered_capture_without_a_pinned_profile_is_refused() -> None:
    """capture-B is registered but unpinned here, so the seam refuses instead of guessing."""
    with pytest.raises(SubjectProfileUnavailable):
        subject_profile_for_capture("capture-B")


def test_private_profile_can_require_the_private_data_dir(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With require_data, missing private data fails closed before a profile is handed out."""
    monkeypatch.delenv("CAPTURE_DATA_DIR", raising=False)
    with pytest.raises(CaptureDataUnavailable):
        subject_profile_for_capture("capture-O", require_data=True)
    monkeypatch.setenv("CAPTURE_DATA_DIR", str(tmp_path / "absent-checkout"))
    with pytest.raises(CaptureDataUnavailable):
        subject_profile_for_capture("capture-O", require_data=True)


def test_data_free_profile_lookup_works_without_private_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The profile is public metadata: reading it never needs CAPTURE_DATA_DIR."""
    monkeypatch.delenv("CAPTURE_DATA_DIR", raising=False)
    assert subject_profile_for_capture("capture-O").subject_id == "capture-O"


def test_segment_lengths_scale_with_subject_stature() -> None:
    """Every segment length is the table ratio applied to the subject's own stature."""
    profile = capture_o_profile()
    segments = segment_set(profile)
    assert set(segments) == set(DE_LEVA_MALE)
    for name, params in segments.items():
        ratio = DE_LEVA_MALE[name].length_m / REFERENCE_STATURE_M
        assert params.length_m == pytest.approx(ratio * profile.height_m, rel=1e-9)


def test_segment_masses_scale_with_subject_mass() -> None:
    """Each segment mass is the table fraction of the subject's body mass."""
    profile = capture_o_profile()
    for name, params in segment_set(profile).items():
        assert params.mass_kg == pytest.approx(
            DE_LEVA_MALE[name].mass_fraction * profile.mass_kg, rel=1e-9
        )


def test_bilateral_and_trunk_part_names_are_disjoint() -> None:
    """Trunk parts are single-midline rows; they must never also be counted twice."""
    assert BILATERAL_SEGMENTS.isdisjoint(TRUNK_PART_SEGMENTS)
    for name in ("thigh", "shank", "foot", "upper_arm", "forearm", "hand"):
        assert name in BILATERAL_SEGMENTS
    assert len(BILATERAL_SEGMENTS) == 6
    assert TRUNK_PART_SEGMENTS.issuperset(
        {"upper_trunk", "middle_trunk", "lower_trunk"}
    )


def test_naive_sum_over_all_rows_misses_but_the_closure_set_closes() -> None:
    """whole_body() mixes one-sided trunk parts with half-counted limbs.

    Measured on capture-O: summing every row gives 1.1866 body masses (the
    three trunk subdivisions re-add the trunk) while the anatomically correct
    total needs each limb counted twice. Neither is obvious from the mapping,
    which is why the closure is computed rather than assumed.
    """
    profile = capture_o_profile()
    segments = segment_set(profile)
    naive = sum(p.mass_kg for p in segments.values())
    assert naive > profile.mass_kg
    assert naive == pytest.approx(profile.mass_kg * 1.1866, rel=1e-3)
    assert body_mass_closure_kg(segments) == pytest.approx(profile.mass_kg, rel=2e-4)


def test_require_body_mass_closure_accepts_a_closing_segment_set() -> None:
    """A profile-scaled set returns the subject mass unchanged."""
    profile = capture_o_profile()
    closed = require_body_mass_closure(segment_set(profile), profile.mass_kg)
    assert math.isclose(closed, profile.mass_kg, rel_tol=2e-4)


def test_require_body_mass_closure_names_a_missing_limb() -> None:
    """Dropping one bilateral limb breaks closure and the error reports the deficit."""
    profile = capture_o_profile()
    broken: dict[str, SegmentParameters] = dict(
        whole_body(profile.height_m, profile.mass_kg)
    )
    dropped = broken.pop("shank")
    deficit = body_mass_closure_kg(broken) - profile.mass_kg
    assert deficit < 0.0
    with pytest.raises(SubjectMassClosureError) as excinfo:
        require_body_mass_closure(broken, profile.mass_kg)
    assert f"{deficit:+.3f}" in str(excinfo.value)
    assert str(profile.mass_kg) in str(excinfo.value)
    assert dropped.mass_kg > 0.0


def test_require_body_mass_closure_rejects_an_empty_segment_map() -> None:
    """An empty model is a caller bug, so the DbC precondition fires before closure."""
    with pytest.raises(PreconditionError):
        require_body_mass_closure({}, CAPTURE_O_MASS_KG)


def test_error_hierarchy_has_one_catchable_base() -> None:
    """Callers catch SubjectLibraryError for every refusal in this seam."""
    assert issubclass(UnknownSubjectError, SubjectLibraryError)
    assert issubclass(SubjectProfileUnavailable, SubjectLibraryError)
    assert issubclass(SubjectMassClosureError, SubjectLibraryError)
    assert issubclass(SubjectLibraryError, ValueError)


def test_register_subject_profile_verifies_closure_and_persists_manifest(
    tmp_path: Path,
) -> None:
    """register_subject_profile checks mass closure, writes manifest, and resolves."""
    profile = capture_o_profile()
    saved, manifest = register_subject_profile(tmp_path, profile)
    assert saved == profile
    assert isinstance(manifest, ModelLibraryManifest)
    assert profile.content_sha256 in manifest.entries

    resolved = ModelLibraryResolver.from_directory(tmp_path).resolve(
        profile.content_sha256, expected_kind="subject_profile"
    )
    assert resolved == profile


def test_register_subject_profile_rejects_bad_type_and_failed_closure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalid profile type or failed mass closure prevents manifest write."""
    with pytest.raises(SubjectLibraryError):
        register_subject_profile(tmp_path, "not-a-profile")  # type: ignore[arg-type]
    profile = capture_o_profile()
    broken = dict(segment_set(profile))
    broken.pop("shank")
    monkeypatch.setattr(
        "src.shared.python.motion_matching.subject_library.segment_set",
        lambda _p: broken,
    )
    with pytest.raises(SubjectMassClosureError):
        register_subject_profile(tmp_path, profile)
    assert not (tmp_path / "manifest.json").exists()
