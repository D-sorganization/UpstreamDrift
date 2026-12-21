from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_matching import c3d_privacy_metadata_schema as mod
from src.shared.python.motion_matching.c3d_privacy_metadata_schema import (
    C3DMetadataContractError,
    C3DMetadataTypeError,
    CaptureDataDirError,
    MarkerSchemaError,
    NumericBoundsError,
    resolve_private_capture_dir,
    sanitize_and_normalize_c3d_metadata,
)

REQUIRED_GOLF_MARKERS: tuple[str, ...] = (
    "LASI",
    "RASI",
    "LPSI",
    "RPSI",
    "C7",
    "CLAV",
    "LSHO",
    "RSHO",
    "LELB",
    "RELB",
    "LWRA",
    "RWRA",
    "LKNE",
    "RKNE",
    "LANK",
    "RANK",
)
SYNTHETIC_SALT = "synthetic_unit_test_salt_0123456789"
pytestmark = pytest.mark.unit


def _raw_fixture(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "raw_subject_token": "Synthetic Golfer Alpha",
        "capture_cohort": "cmu_subject_64",
        "baseline_id": "capture-A",
        "trial_id": "64_07",
        "height_m": 1.82,
        "mass_kg": 82.5,
        "frame_rate_hz": 120.0,
        "marker_labels": tuple(
            f"Synthetic Golfer Alpha:{m}" for m in REQUIRED_GOLF_MARKERS
        ),
        "required_markers": REQUIRED_GOLF_MARKERS,
        "raw_c3d_headers": {
            "SUBJECTS:NAMES": ["Synthetic Golfer Alpha"],
            "email": "golfer.alpha@example.invalid",
            "source_path": "/Users/researcher/private_captures/alpha_driver_01.c3d",
            "win_path": r"C:\Captures\alpha_driver_01.c3d",
        },
        "anon_salt": SYNTHETIC_SALT,
    }
    base.update(overrides)
    return base


def test_pii_stripping_and_tour_baseline_normalization() -> None:
    out_a = sanitize_and_normalize_c3d_metadata(**_raw_fixture(baseline_id="capture-A"))
    out_b = sanitize_and_normalize_c3d_metadata(
        **_raw_fixture(baseline_id="capture-B", height_m=182 / 100, mass_kg=82.5)
    )
    payload = out_a.to_canonical_json()
    for leaked in (
        "Synthetic Golfer",
        "example.invalid",
        "@",
        "/Users/",
        "C:\\",
        ".c3d",
        SYNTHETIC_SALT,
    ):
        if leaked in payload:
            raise AssertionError(f"Leaked token in canonical JSON: {leaked}")
    if out_a.marker_labels != REQUIRED_GOLF_MARKERS:
        raise AssertionError("Vendor subject prefixes were not stripped cleanly")
    if not (out_a.subject_hash.startswith("anon_") and len(out_a.subject_hash) == 69):
        raise AssertionError(f"Invalid subject_hash: {out_a.subject_hash}")
    if not np.isclose(out_a.stature_scale, 1.82 / 1.80, atol=1e-12):
        raise AssertionError(
            "Unexpected stature_scale against capture-A driver baseline"
        )
    if out_a.baseline_id != "capture-A" or out_b.baseline_id != "capture-B":
        raise AssertionError("Tour baseline_id mismatch")
    anthro = out_a.normalized_anthropometry()
    if anthro.segment_masses_kg and abs(sum(anthro.segment_masses_kg) - 82.5) > 1e-9:
        raise AssertionError("Segment masses do not sum to mass_kg")


@pytest.mark.parametrize(
    ("field", "bad_val", "exc_cls"),
    [
        ("height_m", True, C3DMetadataTypeError),
        ("mass_kg", np.bool_(True), C3DMetadataTypeError),
        ("frame_rate_hz", False, C3DMetadataTypeError),
        ("height_m", "1.80", C3DMetadataTypeError),
        ("mass_kg", None, C3DMetadataTypeError),
        ("height_m", 0.0, NumericBoundsError),
        ("height_m", -1.75, NumericBoundsError),
        ("height_m", 175.0, NumericBoundsError),
        ("height_m", 0.45, NumericBoundsError),
        ("mass_kg", 0.0, NumericBoundsError),
        ("mass_kg", -80.0, NumericBoundsError),
        ("mass_kg", 12.0, NumericBoundsError),
        ("mass_kg", 80000.0, NumericBoundsError),
        ("height_m", float("nan"), NumericBoundsError),
        ("mass_kg", float("inf"), NumericBoundsError),
        ("frame_rate_hz", float("-inf"), NumericBoundsError),
        ("frame_rate_hz", 0.0, NumericBoundsError),
        ("frame_rate_hz", 5000.0, NumericBoundsError),
    ],
)
def test_rejects_invalid_numeric_types_and_bounds(
    field: str, bad_val: object, exc_cls: type[Exception]
) -> None:
    with pytest.raises(exc_cls):
        sanitize_and_normalize_c3d_metadata(**_raw_fixture(**{field: bad_val}))


def test_rejects_missing_duplicate_and_malformed_markers() -> None:
    with pytest.raises(MarkerSchemaError):
        sanitize_and_normalize_c3d_metadata(
            **_raw_fixture(marker_labels=REQUIRED_GOLF_MARKERS[:-1])
        )
    duped = (*REQUIRED_GOLF_MARKERS, "OtherPrefix:LASI")
    with pytest.raises(MarkerSchemaError):
        sanitize_and_normalize_c3d_metadata(**_raw_fixture(marker_labels=duped))
    with pytest.raises(C3DMetadataTypeError):
        sanitize_and_normalize_c3d_metadata(**_raw_fixture(marker_labels="LASI,RASI"))


def test_private_capture_dir_fails_closed_when_unset_or_in_repo(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    in_repo_dir = repo_root / "data"
    ext_dir = tmp_path / "external_captures"
    in_repo_dir.mkdir(parents=True)
    ext_dir.mkdir(parents=True)
    with pytest.raises(CaptureDataDirError):
        resolve_private_capture_dir(env={}, repo_root=repo_root)
    with pytest.raises(CaptureDataDirError):
        resolve_private_capture_dir(
            env={"CAPTURE_DATA_DIR": str(in_repo_dir)}, repo_root=repo_root
        )
    assert (
        resolve_private_capture_dir(
            env={"CAPTURE_DATA_DIR": str(ext_dir)}, repo_root=repo_root
        )
        == ext_dir.resolve()
    )


def test_cmu_gate_forged_digest_and_cyclic_headers() -> None:
    with pytest.raises(C3DMetadataContractError):
        sanitize_and_normalize_c3d_metadata(**_raw_fixture(frame_rate_hz=240.0))
    with pytest.raises(C3DMetadataContractError):
        sanitize_and_normalize_c3d_metadata(**_raw_fixture(trial_id="64_99"))
    out = sanitize_and_normalize_c3d_metadata(**_raw_fixture())
    with pytest.raises(C3DMetadataContractError):
        dataclasses.replace(out, metadata_sha256="0" * 64)
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    with pytest.raises(C3DMetadataContractError):
        sanitize_and_normalize_c3d_metadata(**_raw_fixture(raw_c3d_headers=cyclic))


BACKSLASH_MARKER_FIXTURES: tuple[tuple[str, str], ...] = (
    (r"Synthetic Golfer Alpha\LASI", "LASI"),
    (r"\\capture-host\private-share\Synthetic Golfer Alpha\RASI", "RASI"),
    (r"D:\Captures\Synthetic Golfer Alpha\C7", "C7"),
)


def test_windows_backslash_prefixes_are_stripped_and_never_leak() -> None:
    raw_labels = tuple(raw for raw, _ in BACKSLASH_MARKER_FIXTURES)
    expected = tuple(cleaned for _, cleaned in BACKSLASH_MARKER_FIXTURES)
    out = sanitize_and_normalize_c3d_metadata(
        **_raw_fixture(marker_labels=raw_labels, required_markers=expected)
    )
    assert out.marker_labels == expected
    payload = out.to_canonical_json()
    for leaked in ("\\", "Synthetic Golfer", "capture-host", "private-share"):
        assert leaked not in payload


def test_marker_labels_with_backslash_home_or_user_prefixes_are_rejected() -> None:
    for raw in (r"\\host\users\golfer\LASI", r"\\host\home\golfer\LASI"):
        with pytest.raises(MarkerSchemaError):
            mod._clean_marker(raw)


def _anthropometry(**overrides: object) -> mod.NormalizedAnthropometryV1:
    base = mod.normalize_anthropometry(1.82, 82.5, "capture-A")
    return dataclasses.replace(base, **overrides)


def test_normalized_anthropometry_rejects_non_finite_segments() -> None:
    base = mod.normalize_anthropometry(1.82, 82.5, "capture-A")
    for bad in (float("nan"), float("inf"), float("-inf")):
        segments = (bad,) + base.segment_masses_kg[1:]
        with pytest.raises(NumericBoundsError):
            _anthropometry(segment_masses_kg=segments)


def test_normalized_anthropometry_rejects_negative_segments() -> None:
    base = mod.normalize_anthropometry(1.82, 82.5, "capture-A")
    segments = list(base.segment_masses_kg)
    segments[0] = -1.0
    segments[1] = base.segment_masses_kg[0] + base.segment_masses_kg[1] + 1.0
    assert abs(sum(segments) - base.mass_kg) <= 1e-9
    with pytest.raises(NumericBoundsError):
        _anthropometry(segment_masses_kg=tuple(segments))


def test_module_contains_zero_bare_asserts_or_prints() -> None:
    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert not [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "print"
    ]
