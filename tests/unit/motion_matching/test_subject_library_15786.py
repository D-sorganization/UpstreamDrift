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
    ArtifactIntegrityError,
    ModelLibraryManifest,
    ModelLibraryResolver,
    SubjectProfile,
    save_artifact,
    validate_immutable_ref,
)
from src.shared.python.motion_matching.subject_library import (
    BILATERAL_SEGMENTS,
    CAPTURE_O_MASS_KG,
    MASS_CLOSURE_MAX_REL_TOL,
    MASS_CLOSURE_REL_TOL,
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


_BAD_REL_TOLS = (
    float("nan"),
    float("inf"),
    float("-inf"),
    True,
    False,
    -1.0,
    0.0,
    1e9,
    10**400,
    "x",
    None,
)


def _files_under(root: Path) -> list[str]:
    return sorted(
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
    )


def _short_one_limb(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make segment_set drop a shank so the closure gate has something to refuse."""
    broken = dict(segment_set(capture_o_profile()))
    broken.pop("shank")
    monkeypatch.setattr(
        "src.shared.python.motion_matching.subject_library.segment_set",
        lambda _p: broken,
    )


@pytest.mark.parametrize("bad", _BAD_REL_TOLS, ids=repr)
def test_register_rejects_invalid_rel_tol_before_writing(
    tmp_path: Path, bad: Any
) -> None:
    """A NaN, inf, bool, non-positive, oversized or non-numeric rel_tol fails closed."""
    with pytest.raises(SubjectLibraryError):
        register_subject_profile(tmp_path, capture_o_profile(), rel_tol=bad)
    assert _files_under(tmp_path) == []


@pytest.mark.parametrize("bad", _BAD_REL_TOLS, ids=repr)
def test_require_body_mass_closure_rejects_invalid_rel_tol(bad: Any) -> None:
    """The closure gate itself cannot be switched off by a degenerate tolerance."""
    profile = capture_o_profile()
    with pytest.raises(SubjectLibraryError):
        require_body_mass_closure(segment_set(profile), profile.mass_kg, rel_tol=bad)


@pytest.mark.parametrize("bad", (float("nan"), float("inf"), True, 1e9))
def test_degenerate_rel_tol_cannot_admit_a_short_segment_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: Any
) -> None:
    """With a limb missing, no degenerate tolerance lets the profile register."""
    _short_one_limb(monkeypatch)
    with pytest.raises(SubjectLibraryError):
        register_subject_profile(tmp_path, capture_o_profile(), rel_tol=bad)
    assert _files_under(tmp_path) == []


def test_rel_tol_bounds_are_the_named_settings() -> None:
    """The accepted range is (0, MASS_CLOSURE_MAX_REL_TOL] and includes the default."""
    assert 0.0 < MASS_CLOSURE_REL_TOL <= MASS_CLOSURE_MAX_REL_TOL
    profile = capture_o_profile()
    for tol in (MASS_CLOSURE_REL_TOL, MASS_CLOSURE_MAX_REL_TOL):
        require_body_mass_closure(segment_set(profile), profile.mass_kg, rel_tol=tol)
    with pytest.raises(SubjectLibraryError):
        require_body_mass_closure(
            segment_set(profile),
            profile.mass_kg,
            rel_tol=MASS_CLOSURE_MAX_REL_TOL * 1.0001,
        )


@pytest.mark.parametrize("bad", ("a-string", None, 3))
def test_register_rejects_non_path_library_root(bad: Any) -> None:
    """A str root is a SubjectLibraryError, not a raw TypeError from save_artifact."""
    with pytest.raises(SubjectLibraryError):
        register_subject_profile(bad, capture_o_profile())


def test_failed_closure_writes_no_profile_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused closure leaves the directory exactly as it was found."""
    _short_one_limb(monkeypatch)
    with pytest.raises(SubjectMassClosureError):
        register_subject_profile(tmp_path, capture_o_profile())
    assert _files_under(tmp_path) == []


def test_register_is_idempotent(tmp_path: Path) -> None:
    """Registering the same profile twice yields the same manifest and files."""
    profile = capture_o_profile()
    _, first = register_subject_profile(tmp_path, profile)
    files = _files_under(tmp_path)
    manifest_bytes = (tmp_path / "manifest.json").read_bytes()
    _, second = register_subject_profile(tmp_path, profile)
    assert second.manifest_sha256 == first.manifest_sha256
    assert _files_under(tmp_path) == files
    assert (tmp_path / "manifest.json").read_bytes() == manifest_bytes


def test_corrupt_neighbour_leaves_no_orphan_profile_or_manifest(tmp_path: Path) -> None:
    """A bad neighbouring artifact makes the rebuild fail; nothing new may be left behind."""
    stray = tmp_path / "stray.json"
    stray.write_text("{not json", encoding="utf-8")
    before = _files_under(tmp_path)
    with pytest.raises(ArtifactIntegrityError, match="stray.json"):
        register_subject_profile(tmp_path, capture_o_profile())
    assert _files_under(tmp_path) == before


def test_manifest_failure_after_write_rolls_back_the_profile_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If manifest persistence fails after the profile is written, the profile is removed."""

    def _boom(self: ModelLibraryManifest, root: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(ModelLibraryManifest, "save", _boom)
    with pytest.raises(OSError, match="disk full"):
        register_subject_profile(tmp_path, capture_o_profile())
    assert _files_under(tmp_path) == []


def test_failed_reregister_keeps_the_existing_library_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure on a re-register never deletes the previously registered profile."""
    profile = capture_o_profile()
    register_subject_profile(tmp_path, profile)
    before = {p: (tmp_path / p).read_bytes() for p in _files_under(tmp_path)}

    def _boom(self: ModelLibraryManifest, root: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(ModelLibraryManifest, "save", _boom)
    with pytest.raises(OSError, match="disk full"):
        register_subject_profile(tmp_path, profile)
    assert {p: (tmp_path / p).read_bytes() for p in _files_under(tmp_path)} == before


@pytest.mark.parametrize(
    "bad",
    (float("nan"), float("inf"), 0.0, -5.0, True, "80", None, [80.0], 10**400),
)
def test_require_body_mass_closure_rejects_degenerate_body_mass(bad: Any) -> None:
    """A NaN, infinite, bool, non-numeric, overflowing or non-positive mass fails closed.

    Every case is a ``PreconditionError`` (never a raw ``TypeError`` or
    ``OverflowError``), also under ``python -O``.
    """
    segments = segment_set(capture_o_profile())
    with pytest.raises(PreconditionError):
        require_body_mass_closure(segments, bad)


def test_rollback_keeps_only_files_it_did_not_write_when_a_copy_lives_elsewhere(
    tmp_path: Path,
) -> None:
    """A same-digest copy outside ``subjects/`` must not stop the rollback.

    The copy at ``archive/<sha>.json`` is a valid library member, so the
    pre-write rebuild accepts it, but writing ``subjects/<sha>.json`` makes the
    digest a duplicate and the second rebuild fails. The file this call wrote
    is its own to remove, so the directory ends up exactly as it started.
    """
    profile = capture_o_profile()
    staging = tmp_path / "staging"
    written = save_artifact(staging, profile)
    library = tmp_path / "library"
    copy = library / "archive" / f"{profile.content_sha256}.json"
    copy.parent.mkdir(parents=True)
    copy.write_bytes(written.read_bytes())
    before = {p: (library / p).read_bytes() for p in _files_under(library)}
    assert before == {f"archive/{profile.content_sha256}.json": copy.read_bytes()}

    with pytest.raises(ArtifactIntegrityError, match="duplicate"):
        register_subject_profile(library, profile)

    assert {p: (library / p).read_bytes() for p in _files_under(library)} == before
    assert not (library / "subjects" / f"{profile.content_sha256}.json").exists()


def test_rollback_does_not_remove_a_profile_that_was_already_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The profile at ``subjects/<sha>.json`` that existed before stays on failure."""
    profile = capture_o_profile()
    register_subject_profile(tmp_path, profile)
    target = tmp_path / "subjects" / f"{profile.content_sha256}.json"
    kept = target.read_bytes()

    def _boom(self: ModelLibraryManifest, root: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(ModelLibraryManifest, "save", _boom)
    with pytest.raises(OSError, match="disk full"):
        register_subject_profile(tmp_path, profile)
    assert target.read_bytes() == kept
