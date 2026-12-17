"""Subject-profile registry for multi-subject C3D matching (#15786 WP-1).

Red-first contract tests for the seam that binds a registered capture to an
immutable ``SubjectProfile`` and checks that the de Leva segment set scaled to
that profile closes on the subject's own body mass.
"""

from __future__ import annotations

import json
import math
import os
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
    artifact_path,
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
    _restore_library,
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
    """Every file and directory under ``root``; directories end in ``/``.

    Directories are listed too, so a rollback that leaves an empty ``subjects/``
    behind is visible to the "directory ends up as it started" assertions.
    """
    return sorted(
        p.relative_to(root).as_posix() + ("/" if p.is_dir() else "")
        for p in root.rglob("*")
    )


def _snapshot(root: Path) -> dict[str, bytes | None]:
    """Map every entry under ``root`` to its bytes (``None`` for a directory)."""
    return {
        name: None if name.endswith("/") else (root / name).read_bytes()
        for name in _files_under(root)
    }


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
    before = _snapshot(tmp_path)

    def _boom(self: ModelLibraryManifest, root: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(ModelLibraryManifest, "save", _boom)
    with pytest.raises(OSError, match="disk full"):
        register_subject_profile(tmp_path, profile)
    assert _snapshot(tmp_path) == before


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
    before = _snapshot(library)
    assert before == {
        "archive/": None,
        f"archive/{profile.content_sha256}.json": copy.read_bytes(),
    }

    with pytest.raises(ArtifactIntegrityError, match="duplicate"):
        register_subject_profile(library, profile)

    assert _snapshot(library) == before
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


def _fail_writes_partway_under(
    directory_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Make every atomic promotion into a ``directory_name`` folder fail (disk full).

    The write itself goes through the shared atomic helper, so the failure is
    injected at the promotion step: the data is staged, then the rename fails.
    """
    real_replace = os.replace

    def _replace(src: Any, dst: Any) -> None:
        if Path(dst).parent.name == directory_name:
            raise OSError("disk full mid-write")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _replace)


def test_a_write_that_fails_partway_leaves_the_library_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A disk-full error mid-write leaves no truncated profile, and a retry works."""
    profile = capture_o_profile()
    with monkeypatch.context() as patch:
        _fail_writes_partway_under("subjects", patch)
        with pytest.raises(OSError, match="mid-write"):
            register_subject_profile(tmp_path, profile)
    assert _files_under(tmp_path) == []
    register_subject_profile(tmp_path, profile)
    ModelLibraryResolver.from_directory(tmp_path).resolve(
        profile.content_sha256, expected_kind="subject_profile"
    )


def test_reregister_does_not_rewrite_an_identical_registered_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-registering never rewrites the verified file, so it cannot corrupt it."""
    profile = capture_o_profile()
    register_subject_profile(tmp_path, profile)
    before = _snapshot(tmp_path)
    _fail_writes_partway_under("subjects", monkeypatch)
    register_subject_profile(tmp_path, profile)
    assert _snapshot(tmp_path) == before
    ModelLibraryResolver.from_directory(tmp_path).resolve(
        profile.content_sha256, expected_kind="subject_profile"
    )


def test_failed_rewrite_of_a_differently_formatted_profile_restores_its_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A same-digest file with other bytes is rewritten, and restored on failure."""
    profile = capture_o_profile()
    target = save_artifact(tmp_path, profile)
    reformatted = json.dumps(json.loads(target.read_bytes()), indent=None).encode()
    target.write_bytes(reformatted)
    before = _snapshot(tmp_path)

    def _boom(self: ModelLibraryManifest, root: Path) -> Path:
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(ModelLibraryManifest, "save", _boom)
        with pytest.raises(OSError, match="disk full"):
            register_subject_profile(tmp_path, profile)
    assert _snapshot(tmp_path) == before
    register_subject_profile(tmp_path, profile)
    assert target.read_bytes() != reformatted
    assert (
        target.read_bytes() == save_artifact(tmp_path / "fresh", profile).read_bytes()
    )


def test_rollback_removes_a_library_root_this_call_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A root (and its parents) that did not exist before are gone after a rollback."""

    def _boom(self: ModelLibraryManifest, root: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(ModelLibraryManifest, "save", _boom)
    root = tmp_path / "new" / "library"
    with pytest.raises(OSError, match="disk full"):
        register_subject_profile(root, capture_o_profile())
    assert _files_under(tmp_path) == []


def test_rollback_keeps_directories_that_already_existed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An existing, empty ``subjects/`` is not removed by a rollback."""
    (tmp_path / "subjects").mkdir()

    def _boom(self: ModelLibraryManifest, root: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(ModelLibraryManifest, "save", _boom)
    with pytest.raises(OSError, match="disk full"):
        register_subject_profile(tmp_path, capture_o_profile())
    assert _files_under(tmp_path) == ["subjects/"]


@pytest.mark.parametrize(
    "layout", ("root_is_file", "parent_is_file", "subjects_is_file")
)
def test_register_rejects_a_library_root_that_is_not_a_directory(
    tmp_path: Path, layout: str
) -> None:
    """A regular file where a directory must be is a SubjectLibraryError."""
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    root = {
        "root_is_file": blocker,
        "parent_is_file": blocker / "library",
        "subjects_is_file": tmp_path,
    }[layout]
    if layout == "subjects_is_file":
        blocker.rename(tmp_path / "subjects")
    before = _snapshot(tmp_path)
    with pytest.raises(SubjectLibraryError, match="directory"):
        register_subject_profile(root, capture_o_profile())
    assert _snapshot(tmp_path) == before


def test_register_rejects_a_directory_at_the_profile_path(tmp_path: Path) -> None:
    """A directory squatting on ``subjects/<sha>.json`` is refused before writing."""
    profile = capture_o_profile()
    artifact_path(tmp_path, profile).mkdir(parents=True)
    before = _snapshot(tmp_path)
    with pytest.raises(SubjectLibraryError, match="file"):
        register_subject_profile(tmp_path, profile)
    assert _snapshot(tmp_path) == before


def test_register_rejects_a_directory_at_the_manifest_path(tmp_path: Path) -> None:
    """A directory squatting on ``manifest.json`` is refused before writing.

    Otherwise the profile is written first and the manifest save fails with a
    raw ``IsADirectoryError``, leaving an unindexed artifact behind.
    """
    (tmp_path / "manifest.json").mkdir()
    before = _snapshot(tmp_path)
    with pytest.raises(SubjectLibraryError, match="file"):
        register_subject_profile(tmp_path, capture_o_profile())
    assert _snapshot(tmp_path) == before


def test_rollback_continues_after_one_restore_step_fails(tmp_path: Path) -> None:
    """One failing restore step must not skip the remaining restore steps.

    A directory squatting on a file to restore makes ``unlink`` raise; the
    directories this call created still have to be removed.
    """
    profile = tmp_path / "subjects" / "a.json"
    profile.parent.mkdir()
    profile.write_bytes(b"{}")
    blocker = tmp_path / "manifest.json"
    blocker.mkdir()
    created = (tmp_path / "extra",)
    created[0].mkdir()

    with pytest.raises(IsADirectoryError):
        _restore_library({profile: None, blocker: None}, created)

    assert not profile.exists()
    assert not created[0].exists()


def test_rollback_reraises_the_first_failure_after_running_every_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a file step and a directory step both failing, the first error wins."""
    blocker = tmp_path / "manifest.json"
    blocker.mkdir()
    created = tmp_path / "extra"
    created.mkdir()
    calls: list[Path] = []

    def _rmdir(self: Path) -> None:
        calls.append(self)
        raise PermissionError("rmdir denied")

    monkeypatch.setattr(Path, "rmdir", _rmdir)
    with pytest.raises(IsADirectoryError):
        _restore_library({blocker: None}, (created,))
    assert calls == [created]
