"""WP-1 (#15786): subject anthropometric profiles fail closed (#15786)."""

from __future__ import annotations

import pytest

from src.motion_capture.capture_registry import CaptureDataUnavailable
from src.motion_capture.subject_profiles import (
    CAPTURE_O_PROFILE,
    CMU_SUBJECT_64_CAPTURE_IDS,
    SubjectProfile,
    subject_profile_for_capture,
    verify_subject_profile_record,
)

pytestmark = pytest.mark.unit


def test_capture_o_profile_matches_issue_anthropometrics() -> None:
    assert CAPTURE_O_PROFILE.profile_id == "capture-O"
    assert CAPTURE_O_PROFILE.height_m == pytest.approx(1.949)
    assert CAPTURE_O_PROFILE.mass_kg == pytest.approx(106.6)
    assert "capture-O" in CAPTURE_O_PROFILE.capture_ids
    assert subject_profile_for_capture("capture-O") is CAPTURE_O_PROFILE


def test_cmu_subject_64_ids_cover_all_15_trials() -> None:
    assert len(CMU_SUBJECT_64_CAPTURE_IDS) == 15
    assert CMU_SUBJECT_64_CAPTURE_IDS[0].endswith("64_01")
    assert CMU_SUBJECT_64_CAPTURE_IDS[-1].endswith("64_15")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"profile_id": "", "height_m": 1.9, "mass_kg": 100.0},
        {"profile_id": "x", "height_m": True, "mass_kg": 100.0},
        {"profile_id": "x", "height_m": float("nan"), "mass_kg": 100.0},
        {"profile_id": "x", "height_m": float("inf"), "mass_kg": 100.0},
        {"profile_id": "x", "height_m": 0.4, "mass_kg": 100.0},
        {"profile_id": "x", "height_m": "1.9", "mass_kg": 100.0},
        {"profile_id": "x", "height_m": 1.9, "mass_kg": False},
        {"profile_id": "x", "height_m": 1.9, "mass_kg": float("nan")},
        {"profile_id": "x", "height_m": 1.9, "mass_kg": -1.0},
        {"profile_id": "x", "height_m": 1.9, "mass_kg": 1000.0},
    ],
)
def test_profile_rejects_bool_nan_inf_wrong_type_and_range(kwargs) -> None:
    with pytest.raises((TypeError, ValueError)):
        SubjectProfile(
            capture_ids=("capture-O",),
            provenance="test",
            **kwargs,
        )


def test_profile_rejects_empty_or_duplicate_capture_ids() -> None:
    with pytest.raises(ValueError):
        SubjectProfile("x", 1.9, 100.0, (), "test")
    with pytest.raises(ValueError):
        SubjectProfile("x", 1.9, 100.0, ("a", "a"), "test")
    with pytest.raises((TypeError, ValueError)):
        SubjectProfile("x", 1.9, 100.0, "capture-O", "test")  # type: ignore[arg-type]


def test_scaling_conserves_mass_and_scales_lengths() -> None:
    scale = CAPTURE_O_PROFILE.linear_scale(1.80)
    assert scale == pytest.approx(1.949 / 1.80)
    lengths = CAPTURE_O_PROFILE.scaled_segment_lengths(
        {"thigh": 0.40, "shank": 0.40}, reference_height_m=1.80
    )
    assert lengths["thigh"] == pytest.approx(0.40 * scale)
    masses = CAPTURE_O_PROFILE.scaled_segment_masses({"a": 30.0, "b": 30.0})
    assert sum(masses.values()) == pytest.approx(106.6, rel=1e-12)
    assert masses["a"] == pytest.approx(masses["b"])


@pytest.mark.parametrize(
    "bad", [{"a": float("nan")}, {"a": -1.0}, {"a": True}, {"a": "1"}, {}]
)
def test_scaling_rejects_bad_segment_tables(bad) -> None:
    with pytest.raises((TypeError, ValueError)):
        CAPTURE_O_PROFILE.scaled_segment_lengths(bad, reference_height_m=1.80)
    with pytest.raises((TypeError, ValueError)):
        CAPTURE_O_PROFILE.scaled_segment_masses(bad)


def test_unknown_and_unqualified_captures_fail_closed(monkeypatch) -> None:
    monkeypatch.delenv("CAPTURE_DATA_DIR", raising=False)
    with pytest.raises(KeyError):
        subject_profile_for_capture("no-such-capture")
    with pytest.raises(ValueError, match="not yet qualified"):
        subject_profile_for_capture(CMU_SUBJECT_64_CAPTURE_IDS[0])
    with pytest.raises(CaptureDataUnavailable):
        CAPTURE_O_PROFILE.resolve_capture("capture-O")
    with pytest.raises(ValueError, match="not registered"):
        CAPTURE_O_PROFILE.resolve_capture("capture-A")


def test_record_roundtrip_and_forged_record_verifier() -> None:
    record = CAPTURE_O_PROFILE.to_dict()
    assert SubjectProfile.from_dict(record) == CAPTURE_O_PROFILE
    assert verify_subject_profile_record(record, CAPTURE_O_PROFILE) is True
    forged = {**record, "mass_kg": 70.0}
    assert verify_subject_profile_record(forged, CAPTURE_O_PROFILE) is False
    forged_type = {**record, "height_m": "1.949"}
    assert verify_subject_profile_record(forged_type, CAPTURE_O_PROFILE) is False
    with pytest.raises((TypeError, ValueError)):
        SubjectProfile.from_dict(forged_type)
