from __future__ import annotations

import ast
import dataclasses
import math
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
    resolved = resolve_private_capture_dir(
        env={"CAPTURE_DATA_DIR": str(ext_dir)}, repo_root=repo_root
    )
    if resolved != ext_dir.resolve():
        raise AssertionError(f"unexpected resolved capture dir: {resolved}")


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


def test_segment_set_is_non_overlapping_with_de_leva_forearm_mass() -> None:
    names = mod.SEGMENT_NAMES_16
    if "left_forearm_hand" in names or "left_shank_foot" in names:
        raise AssertionError(
            "segment names must be non-overlapping: forearm and hand (and "
            "shank and foot) are separate segments, not combined ones"
        )
    fractions = dict(zip(names, mod.SEGMENT_MASS_FRACTIONS_16, strict=True))
    ratio = fractions["left_forearm"] / fractions["left_hand"]
    expected_ratio = 0.0162 / 0.0061
    if not math.isclose(ratio, expected_ratio, rel_tol=1e-12):
        raise AssertionError(
            f"left_forearm/left_hand ratio {ratio} != de Leva forearm/hand "
            f"ratio {expected_ratio} (hand must not be counted twice)"
        )


def test_segment_mass_fractions_are_mirror_symmetric_and_unit_sum() -> None:
    fractions = dict(
        zip(mod.SEGMENT_NAMES_16, mod.SEGMENT_MASS_FRACTIONS_16, strict=True)
    )
    if abs(sum(mod.SEGMENT_MASS_FRACTIONS_16) - 1.0) > 1e-12:
        raise AssertionError("segment mass fractions must sum to 1")
    for left, right in (
        ("left_upper_arm", "right_upper_arm"),
        ("left_forearm", "right_forearm"),
        ("left_thigh", "right_thigh"),
        ("left_shank", "right_shank"),
        ("left_hand", "right_hand"),
        ("left_foot", "right_foot"),
    ):
        if fractions[left] != pytest.approx(fractions[right], rel=1e-12):
            raise AssertionError(
                f"segment mass fractions are not mirror symmetric: "
                f"{left}={fractions[left]} {right}={fractions[right]}"
            )


FREETEXT_MARKER_LABELS: tuple[str, ...] = (
    "Synthetic Golfer Alpha LASI",
    "SyntheticGolferAlpha_LASI",
    "Synthetic Golfer Alpha|LASI",
    "golfer.alpha%40example.invalid",
    "LASI\nINJECT",
)


@pytest.mark.parametrize("label", FREETEXT_MARKER_LABELS)
def test_free_text_or_subject_named_marker_labels_are_rejected(label: str) -> None:
    with pytest.raises(MarkerSchemaError):
        sanitize_and_normalize_c3d_metadata(
            **_raw_fixture(
                marker_labels=(label,),
                required_markers=(label,),
            )
        )


@pytest.mark.parametrize(
    "label",
    (
        "Synthetic Golfer Alpha LASI",
        "Synthetic Golfer Alpha|LASI",
        "golfer.alpha%40example.invalid",
        "LASI\nINJECT",
    ),
)
def test_direct_sealed_record_rejects_free_text_marker_labels(label: str) -> None:
    with pytest.raises(MarkerSchemaError):
        mod.SanitizedC3DMetadataV1(
            subject_hash="anon_" + "a" * 64,
            capture_cohort="private_optical",
            baseline_id="capture-A",
            trial_tag="trial_12345678",
            height_m=1.8,
            mass_kg=80.0,
            frame_rate_hz=120.0,
            marker_labels=(label,),
            stature_scale=1.0,
            mass_scale=1.0,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"capture_cohort": ["cmu_subject_64"]},
        {"baseline_id": ["capture-A"]},
        {"baseline_id": {"x": 1}},
    ],
)
def test_container_types_at_public_boundary_raise_contract_error(
    overrides: dict[str, object],
) -> None:
    with pytest.raises(C3DMetadataTypeError):
        sanitize_and_normalize_c3d_metadata(**_raw_fixture(**overrides))


def test_non_request_object_without_overrides_raises_contract_error() -> None:
    with pytest.raises(C3DMetadataTypeError):
        sanitize_and_normalize_c3d_metadata({"raw_subject_token": "a"})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("cohort", "baseline"),
    [
        ("tour_baseline_capture_a_driver", "capture-B"),
        ("tour_baseline_capture_b_iron", "capture-A"),
    ],
)
def test_tour_cohort_requires_matching_baseline(cohort: str, baseline: str) -> None:
    with pytest.raises(C3DMetadataContractError):
        sanitize_and_normalize_c3d_metadata(
            **_raw_fixture(capture_cohort=cohort, baseline_id=baseline)
        )
    with pytest.raises(C3DMetadataContractError):
        mod.SanitizedC3DMetadataV1(
            subject_hash="anon_" + "a" * 64,
            capture_cohort=cohort,  # type: ignore[arg-type]
            baseline_id=baseline,  # type: ignore[arg-type]
            trial_tag="trial_12345678",
            height_m=1.8,
            mass_kg=80.0,
            frame_rate_hz=120.0,
            marker_labels=("LASI",),
            stature_scale=1.0,
            mass_scale=1.0,
        )


def test_normalized_anthropometry_rejects_out_of_range_and_non_finite_scales() -> None:
    base = mod.normalize_anthropometry(1.82, 82.5, "capture-A")
    with pytest.raises(NumericBoundsError):
        dataclasses.replace(base, height_m=99.0, stature_scale=99.0 / 1.80)
    with pytest.raises(NumericBoundsError):
        dataclasses.replace(base, stature_scale=float("inf"))
    with pytest.raises(NumericBoundsError):
        dataclasses.replace(base, mass_scale=float("nan"))


def test_private_capture_dir_rejects_relative_and_repo_containing_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = tmp_path / "repo"
    (repo_root / "data").mkdir(parents=True)
    (tmp_path / "relative_captures").mkdir()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(CaptureDataDirError):
        resolve_private_capture_dir(
            env={"CAPTURE_DATA_DIR": "relative_captures"}, repo_root=repo_root
        )
    with pytest.raises(CaptureDataDirError):
        resolve_private_capture_dir(
            env={"CAPTURE_DATA_DIR": str(tmp_path)}, repo_root=repo_root
        )


def test_module_contains_zero_bare_asserts_or_prints() -> None:
    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    if [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]:
        raise AssertionError("module must not contain bare assert statements")
    if [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "print"
    ]:
        raise AssertionError("module must not contain print calls")


def test_shared_reference_header_graph_is_bounded() -> None:
    node: object = [0] * 30
    for _ in range(6):
        node = [node] * 30
    with pytest.raises(C3DMetadataContractError):
        mod._scrub_headers(node)


def test_bytes_metadata_sha256_raises_contract_error() -> None:
    out = sanitize_and_normalize_c3d_metadata(**_raw_fixture())
    with pytest.raises(C3DMetadataTypeError):
        dataclasses.replace(out, metadata_sha256=b"0" * 64)  # type: ignore[arg-type]


def test_conflicting_trial_tag_and_trial_id_are_rejected() -> None:
    with pytest.raises(C3DMetadataContractError):
        sanitize_and_normalize_c3d_metadata(
            **_raw_fixture(trial_id="64_07", trial_tag="64_08")
        )
    out = sanitize_and_normalize_c3d_metadata(
        **_raw_fixture(trial_id="64_07", trial_tag="64_07")
    )
    if out.trial_tag != "64_07":
        raise AssertionError(f"unexpected trial_tag: {out.trial_tag}")


def test_oversized_raw_subject_token_is_rejected() -> None:
    with pytest.raises(C3DMetadataContractError):
        sanitize_and_normalize_c3d_metadata(**_raw_fixture(raw_subject_token="A" * 257))
    out = sanitize_and_normalize_c3d_metadata(
        **_raw_fixture(raw_subject_token="A" * 256)
    )
    if not out.subject_hash.startswith("anon_"):
        raise AssertionError("boundary-length subject token was not hashed")
