"""WP-1 (#15786): one canonical subject-profile contract, failing closed.

Subject profiles live on ``model_library_contracts.SubjectProfile`` and are
resolved through ``subject_library.subject_profile_for_capture``. These tests
pin that there is no parallel profile type, and that the canonical record
rejects non-measurements (bool, strings, NaN, infinity) before they can be
content-addressed into a ``ModelLibraryManifest``.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_matching.model_library_contracts import (
    ArtifactIntegrityError,
    ModelLibraryResolver,
    SubjectProfile,
    artifact_path,
    save_artifact,
)
from src.shared.python.motion_matching.subject_library import (
    SubjectLibraryError,
    UnknownSubjectError,
    capture_o_profile,
    subject_profile_for_capture,
)

pytestmark = pytest.mark.unit

_GOOD = {
    "subject_id": "probe",
    "handedness": "right",
    "height_m": 1.9,
    "mass_kg": 100.0,
}


def test_there_is_no_parallel_subject_profile_module() -> None:
    """A second ``SubjectProfile`` would split the manifest contract (#15786)."""
    assert importlib.util.find_spec("src.motion_capture.subject_profiles") is None


def test_capture_o_resolves_to_the_canonical_manifest_type() -> None:
    profile = subject_profile_for_capture("capture-O")
    assert isinstance(profile, SubjectProfile)
    assert profile == capture_o_profile()
    assert (profile.height_m, profile.mass_kg) == (1.949, 106.6)


@pytest.mark.parametrize(
    "capture_id", ["no-such-capture", "cmu-subject-64/64_01", "cmu-subject-64/64_15"]
)
def test_unregistered_captures_fail_closed_on_the_canonical_seam(
    capture_id: str,
) -> None:
    """CMU Subject 64 is not in the capture registry, so it is refused, not guessed."""
    with pytest.raises(UnknownSubjectError):
        subject_profile_for_capture(capture_id)
    assert issubclass(UnknownSubjectError, SubjectLibraryError)


@pytest.mark.parametrize("field", ["height_m", "mass_kg"])
@pytest.mark.parametrize("bad", [True, False, "1.9", None, float("nan"), float("inf")])
def test_canonical_profile_rejects_non_measurements(field: str, bad: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        SubjectProfile(**{**_GOOD, field: bad})


def test_canonical_profile_accepts_integer_measurements() -> None:
    profile = SubjectProfile(**{**_GOOD, "height_m": 2, "mass_kg": 100})
    assert (profile.height_m, profile.mass_kg) == (2.0, 100.0)


def test_forged_mass_in_a_saved_profile_is_refused(tmp_path: Path) -> None:
    profile = capture_o_profile()
    save_artifact(tmp_path, profile)
    path = artifact_path(tmp_path, profile)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["mass_kg"] = 70.0
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError):
        ModelLibraryResolver.from_directory(tmp_path).resolve(
            profile.content_sha256, expected_kind="subject_profile"
        )
