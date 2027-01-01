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
@pytest.mark.parametrize("bad", [True, False, "1.9", None, [1.9], 1.9 + 0j])
def test_canonical_profile_rejects_wrong_types_specifically(
    field: str, bad: Any
) -> None:
    with pytest.raises(TypeError):
        SubjectProfile(**{**_GOOD, field: bad})


@pytest.mark.parametrize("field", ["height_m", "mass_kg"])
@pytest.mark.parametrize(
    "bad", [0.0, -0.0, -1.949, float("nan"), float("inf"), float("-inf")]
)
def test_canonical_profile_rejects_non_positive_and_non_finite_specifically(
    field: str, bad: float
) -> None:
    with pytest.raises(ValueError, match=field):
        SubjectProfile(**{**_GOOD, field: bad})


@pytest.mark.parametrize(
    ("field", "out_of_range"),
    [
        ("height_m", 1e-160),
        ("height_m", 0.30),
        ("height_m", 1.19),
        ("height_m", 2.31),
        ("height_m", 194.9),
        ("mass_kg", 1e-160),
        ("mass_kg", 5.0),
        ("mass_kg", 34.9),
        ("mass_kg", 180.1),
        ("mass_kg", 106600.0),
    ],
)
def test_canonical_profile_rejects_unphysical_or_unit_corrupted_biometrics(
    field: str, out_of_range: float
) -> None:
    with pytest.raises(ValueError, match=field):
        SubjectProfile(**{**_GOOD, field: out_of_range})


def test_canonical_profile_accepts_integer_measurements() -> None:
    profile = SubjectProfile(**{**_GOOD, "height_m": 2, "mass_kg": 100})
    assert (profile.height_m, profile.mass_kg) == (2.0, 100.0)
    assert type(profile.height_m) is float
    assert type(profile.mass_kg) is float


def test_integer_and_float_measurements_produce_identical_canonical_digest() -> None:
    p_int = SubjectProfile(**{**_GOOD, "height_m": 2, "mass_kg": 100})
    p_flt = SubjectProfile(**{**_GOOD, "height_m": 2.0, "mass_kg": 100.0})
    assert p_int.content_sha256 == p_flt.content_sha256
    assert p_int == p_flt


def test_numpy_real_scalars_normalize_to_float_and_numpy_bool_fails_closed() -> None:
    np = pytest.importorskip("numpy")
    profile = SubjectProfile(
        **{**_GOOD, "height_m": np.float32(1.95), "mass_kg": np.int64(100)}
    )
    assert type(profile.height_m) is float
    assert type(profile.mass_kg) is float
    assert profile.height_m == float(np.float32(1.95))
    assert profile.mass_kg == 100.0
    profile64 = SubjectProfile(
        **{**_GOOD, "height_m": np.float64(1.95), "mass_kg": np.float64(100.0)}
    )
    assert type(profile64.height_m) is float
    assert type(profile64.mass_kg) is float
    for bad_bool in (np.bool_(True), np.bool_(False)):
        with pytest.raises(TypeError):
            SubjectProfile(**{**_GOOD, "height_m": bad_bool})


@pytest.mark.parametrize(
    ("height_m", "mass_kg"),
    [(1.20, 35.0), (2.30, 180.0), (1.20, 180.0), (2.30, 35.0)],
)
def test_canonical_profile_accepts_inclusive_physiological_boundaries(
    height_m: float, mass_kg: float
) -> None:
    profile = SubjectProfile(
        subject_id="probe", handedness="right", height_m=height_m, mass_kg=mass_kg
    )
    assert (profile.height_m, profile.mass_kg) == (height_m, mass_kg)


@pytest.mark.parametrize("field", ["height_m", "mass_kg"])
@pytest.mark.parametrize("bad", [10**400, -(10**400), 1e308 * 2])
def test_canonical_profile_rejects_overflowing_measurements_as_value_error(
    field: str, bad: Any
) -> None:
    with pytest.raises(ValueError, match=field):
        SubjectProfile(**{**_GOOD, field: bad})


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
