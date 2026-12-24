from __future__ import annotations

import ast
import dataclasses
import logging
import math
import os
import stat
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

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


def _raw_fixture(**overrides: object) -> dict[str, Any]:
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
    if out.marker_labels != expected:
        raise AssertionError(
            f"vendor prefixes not stripped cleanly: {out.marker_labels}"
        )
    payload = out.to_canonical_json()
    for leaked in ("\\", "Synthetic Golfer", "capture-host", "private-share"):
        if leaked in payload:
            raise AssertionError(f"canonical JSON leaked {leaked!r}: {payload}")


def test_marker_labels_with_backslash_home_or_user_prefixes_are_rejected() -> None:
    for raw in (r"\\host\users\golfer\LASI", r"\\host\home\golfer\LASI"):
        with pytest.raises(MarkerSchemaError):
            mod._clean_marker(raw)


def _anthropometry(**overrides: Any) -> mod.NormalizedAnthropometryV1:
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
    if not abs(sum(segments) - base.mass_kg) <= 1e-9:
        raise AssertionError(
            "the probe must keep the mass closure to isolate positivity"
        )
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


# --- #15786 privacy-integrity lane -------------------------------------------
# Synthetic sentinels are planted in every rejected input below; the assertions
# then require the identifier to be absent from the whole diagnostic surface
# (message, repr, args, ``value``, traceback and exception chain) while the
# failing field and rule stay readable. Never inline a sentinel literal in a
# probe body: traceback frames quote source lines.

SENTINEL_SUBJECT = "Zzztqx Sentinelbrook"
SENTINEL_SUBJECT_MARKER = "ZzztqxSentinel_LASI"
SENTINEL_TRIAL = "ZzztqxSentinelTrial"
SENTINEL_PATH = "/Volumes/ud-captures/ZzztqxSentinelbrook/alpha_driver_01.c3d"
SENTINEL_FORBIDDEN_MARKER = f"/home/{SENTINEL_SUBJECT}/LASI"
SENTINEL_FORGED_MARKER = "ZzztqxForgedMarker"
# A caller-chosen keyword name: never a schema field, so it can only reach a
# diagnostic through the resolver's own string interpolation.
SENTINEL_FIELD_NAME = "ZzztqxSentinelbrookField"
SENTINEL_NEEDLES: tuple[str, ...] = ("Zzztqx", "Sentinelbrook", "Sentinel")


class _OpaqueWireReading:
    """Numeric-looking wire object that names the sentinel when unparsable."""

    def __float__(self) -> float:
        raise ValueError(f"unparsable wire reading {SENTINEL_TRIAL}")

    def __repr__(self) -> str:
        return SENTINEL_TRIAL


def _diagnostic_text(exc: BaseException) -> str:
    """Every string an operator log could obtain from one failure."""
    parts: list[str] = [str(exc), repr(exc), repr(exc.args)]
    parts.extend(traceback.format_exception(type(exc), exc, exc.__traceback__))
    chain: list[BaseException] = []
    seen: set[int] = set()
    link: BaseException | None = exc
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        for attribute in ("value", "detail"):
            parts.append(repr(getattr(link, attribute, None)))
        link = link.__cause__ or link.__context__
        if link is not None:
            chain.append(link)
    for cause in chain:
        parts.append(str(cause))
        parts.extend(
            traceback.format_exception(type(cause), cause, cause.__traceback__)
        )
    return "\n".join(parts)


def _probe_marker_holding_the_subject_token() -> None:
    sanitize_and_normalize_c3d_metadata(
        **_raw_fixture(
            raw_subject_token=SENTINEL_SUBJECT,
            marker_labels=(SENTINEL_SUBJECT_MARKER,),
            required_markers=(SENTINEL_SUBJECT_MARKER,),
        )
    )


def _probe_forbidden_path_marker() -> None:
    sanitize_and_normalize_c3d_metadata(
        **_raw_fixture(
            marker_labels=(SENTINEL_FORBIDDEN_MARKER,),
            required_markers=(SENTINEL_FORBIDDEN_MARKER,),
        )
    )


def _probe_unknown_cohort() -> None:
    sanitize_and_normalize_c3d_metadata(
        **_raw_fixture(capture_cohort=SENTINEL_SUBJECT_MARKER)
    )


def _probe_disagreeing_trial() -> None:
    sanitize_and_normalize_c3d_metadata(
        **_raw_fixture(trial_id="64_07", trial_tag=SENTINEL_TRIAL)
    )


def _probe_unparsable_wire_reading() -> None:
    sanitize_and_normalize_c3d_metadata(**_raw_fixture(height_m=_OpaqueWireReading()))


def _probe_generated_type_name() -> None:
    carrier = type(f"{SENTINEL_TRIAL} {SENTINEL_TRIAL}", (object,), {})
    mod._finite_float(carrier(), "mass_kg")


def _probe_non_string_request() -> None:
    sanitize_and_normalize_c3d_metadata(
        {  # type: ignore[arg-type]
            "raw_subject_token": SENTINEL_SUBJECT,
            "anon_salt": SENTINEL_SUBJECT * 2,
        }
    )


def _probe_receipt_subject_hash() -> None:
    _receipt(subject_hash="anon_zzztqx_sentinelbrook")


def _caller_key_kwargs() -> dict[str, Any]:
    """Carrier for the caller-chosen keyword name.

    Built here rather than inline at the call site: a traceback quotes the
    source line of every frame it shows, so the sentinel must not be a literal
    in the probe body.
    """
    return {SENTINEL_FIELD_NAME: "Synthetic Golfer Alpha"}


def _probe_unknown_request_field_name() -> None:
    sanitize_and_normalize_c3d_metadata(**_raw_fixture(), **_caller_key_kwargs())


def _probe_incomplete_request_fields() -> None:
    sanitize_and_normalize_c3d_metadata(height_m=1.82, mass_kg=82.5)


REDACTION_PROBES: tuple[tuple[str, Callable[[], None], str], ...] = (
    (
        "marker_holding_subject_token",
        _probe_marker_holding_the_subject_token,
        "marker label",
    ),
    ("forbidden_path_marker", _probe_forbidden_path_marker, "marker label"),
    ("unknown_cohort", _probe_unknown_cohort, "capture_cohort"),
    ("disagreeing_trial", _probe_disagreeing_trial, "trial_tag"),
    ("unparsable_wire_reading", _probe_unparsable_wire_reading, "height_m"),
    ("generated_type_name", _probe_generated_type_name, "mass_kg"),
    ("non_string_request", _probe_non_string_request, "C3DMetadataRequest"),
    (
        "unknown_request_field_name",
        _probe_unknown_request_field_name,
        "request_unknown_fields",
    ),
    (
        "incomplete_request_fields",
        _probe_incomplete_request_fields,
        "request_field_mismatch",
    ),
    ("receipt_subject_hash", _probe_receipt_subject_hash, "subject_hash"),
)


@pytest.mark.parametrize(("name", "probe", "expected"), REDACTION_PROBES)
def test_rejected_values_never_reach_diagnostic_text(
    name: str, probe: Callable[[], None], expected: str
) -> None:
    with pytest.raises(C3DMetadataContractError) as info:
        probe()
    text = _diagnostic_text(info.value)
    for needle in SENTINEL_NEEDLES:
        if needle in text:
            raise AssertionError(f"{name}: diagnostics leaked {needle!r}: {text}")
    if expected not in str(info.value):
        raise AssertionError(
            f"{name}: diagnostic no longer names the failing field/rule "
            f"{expected!r}: {str(info.value)}"
        )
    detail = info.value.detail
    if not isinstance(detail, mod.RedactedValueDetail):
        raise AssertionError(
            f"{name}: expected typed RedactedValueDetail, got {detail!r}"
        )
    if not detail.kind or not detail.token:
        raise AssertionError(f"{name}: typed detail lost kind/token: {detail!r}")
    if info.value.value is not detail:
        raise AssertionError(f"{name}: stored value is not the redacted detail")


def _operator_log_text(exc: BaseException) -> str:
    """The exact line an operator log receives when this failure is logged."""
    record = logging.LogRecord(
        name="ud.c3d_intake",
        level=logging.ERROR,
        pathname=__file__,
        lineno=0,
        msg="c3d metadata intake rejected",
        args=(),
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    return logging.Formatter("%(levelname)s %(name)s %(message)s").format(record)


def test_resolver_reports_codes_and_counts_never_caller_keyword_names() -> None:
    """#15786 echo residual: the resolver reproduces no caller keyword name.

    Synthetic inputs only: the distinctive name is a caller-chosen keyword that
    is not a schema field, so it can only surface through interpolation.
    """
    with pytest.raises(C3DMetadataTypeError) as unknown_info:
        sanitize_and_normalize_c3d_metadata(**_raw_fixture(), **_caller_key_kwargs())
    with pytest.raises(C3DMetadataTypeError) as mismatch_info:
        sanitize_and_normalize_c3d_metadata(height_m=1.82, mass_kg=82.5)

    for info in (unknown_info, mismatch_info):
        exc = info.value
        surfaces = (
            str(exc),
            repr(exc),
            repr(exc.args),
            repr(exc.value),
            repr(exc.detail),
            _diagnostic_text(exc),
            _operator_log_text(exc),
        )
        for needle in (*SENTINEL_NEEDLES, SENTINEL_FIELD_NAME):
            for text in surfaces:
                if needle in text:
                    raise AssertionError(
                        f"resolver echoed caller keyword text {needle!r} into {text}"
                    )
        message = str(exc)
        if "count:" not in message:
            raise AssertionError(f"resolver message lost its count: {message}")

    unknown_message = str(unknown_info.value)
    if "request_unknown_fields" not in unknown_message:
        raise AssertionError(f"unknown-field rule not identifiable: {unknown_message}")
    if "count: 1" not in unknown_message:
        raise AssertionError(f"unknown-field count wrong: {unknown_message}")
    mismatch_message = str(mismatch_info.value)
    if "request_field_mismatch" not in mismatch_message:
        raise AssertionError(f"mismatch rule not identifiable: {mismatch_message}")
    expected_missing = len(_required_request_field_names() - {"height_m", "mass_kg"})
    if f"count: {expected_missing}" not in mismatch_message:
        raise AssertionError(f"mismatch count wrong: {mismatch_message}")
    if "height_m" in mismatch_message or "mass_kg" in mismatch_message:
        raise AssertionError(
            f"resolver echoed supplied field names: {mismatch_message}"
        )


def _required_request_field_names() -> frozenset[str]:
    """Names of the C3DMetadataRequest fields the dataclass makes mandatory."""
    return frozenset(
        field.name
        for field in dataclasses.fields(mod.C3DMetadataRequest)
        if field.default is dataclasses.MISSING
        and field.default_factory is dataclasses.MISSING
    )


def _reported_mismatch_count(message: str) -> int:
    marker = "count: "
    if marker not in message:
        raise AssertionError(f"resolver message lost its count: {message}")
    return int(message.split(marker, 1)[1].split(")", 1)[0])


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"raw_subject_token": "x"},
        {"raw_subject_token": "x", "height_m": 1.8},
        {"height_m": 1.82, "mass_kg": 82.5},
    ],
)
def test_rejected_mismatch_count_is_missing_required_fields_never_zero(
    overrides: dict[str, object],
) -> None:
    """Exact-head review blocker: the mismatch count counts rejections.

    It previously reported len(overrides) — the number of keywords the caller
    supplied — so a no-argument rejection could print count: 0. The count must
    be the number of required C3DMetadataRequest fields the call lacked,
    computed from the dataclass field names, never from caller input.
    Synthetic values only.
    """
    with pytest.raises(C3DMetadataTypeError) as info:
        sanitize_and_normalize_c3d_metadata(**overrides)
    message = str(info.value)
    if "request_field_mismatch" not in message:
        raise AssertionError(f"mismatch rule not identifiable: {message}")
    count = _reported_mismatch_count(message)
    if count < 1:
        raise AssertionError(f"rejected call reported count {count}: {message}")
    expected_missing = len(_required_request_field_names() - set(overrides))
    if count != expected_missing:
        raise AssertionError(
            f"mismatch count {count} is not the missing-required-field count "
            f"{expected_missing}: {message}"
        )


def test_capture_dir_errors_do_not_echo_the_raw_path(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    missing = SENTINEL_PATH + "-missing"
    with pytest.raises(CaptureDataDirError) as missing_info:
        resolve_private_capture_dir(
            env={"CAPTURE_DATA_DIR": missing}, repo_root=repo_root
        )
    with pytest.raises(CaptureDataDirError) as uri_info:
        resolve_private_capture_dir(
            env={"CAPTURE_DATA_DIR": f"file://{SENTINEL_PATH}"}, repo_root=repo_root
        )
    for info in (missing_info, uri_info):
        text = _diagnostic_text(info.value)
        for needle in SENTINEL_NEEDLES:
            if needle in text:
                raise AssertionError(f"resolver diagnostics leaked {needle!r}: {text}")
        if "CAPTURE_DATA_DIR" not in str(info.value):
            raise AssertionError("resolver diagnostic lost the variable name")
        detail = info.value.detail
        if not isinstance(detail, mod.RedactedValueDetail):
            raise AssertionError(f"expected typed value detail, got {detail!r}")
        if detail.kind not in ("str", type(tmp_path).__name__):
            raise AssertionError(f"expected typed kind for the raw value: {detail!r}")
    uri_detail = uri_info.value.detail
    if not isinstance(uri_detail, mod.RedactedValueDetail):
        raise AssertionError(f"expected typed value detail, got {uri_detail!r}")
    if uri_detail.kind != "str":
        raise AssertionError("the file:// branch lost its typed value detail")


def test_exported_record_and_repr_do_not_carry_the_subject_token() -> None:
    out = sanitize_and_normalize_c3d_metadata(
        **_raw_fixture(
            raw_subject_token=SENTINEL_SUBJECT,
            marker_labels=tuple(
                f"{SENTINEL_SUBJECT}:{m}" for m in REQUIRED_GOLF_MARKERS
            ),
        )
    )
    for text in (out.to_canonical_json(), repr(out), str(out)):
        for needle in SENTINEL_NEEDLES:
            if needle in text:
                raise AssertionError(f"exportable string leaked {needle!r}")
    if out.marker_labels != REQUIRED_GOLF_MARKERS:
        raise AssertionError("subject-prefixed vendor labels were not stripped")


def _receipt(**overrides: object) -> mod.SanitizedC3DMetadataV1:
    base: dict[str, object] = {
        "subject_hash": "anon_" + "a" * 64,
        "capture_cohort": "private_optical",
        "baseline_id": "capture-A",
        "trial_tag": "trial_12345678",
        "height_m": 1.8,
        "mass_kg": 80.0,
        "frame_rate_hz": 120.0,
        "marker_labels": ("LASI", "RASI"),
        "stature_scale": 1.0,
        "mass_scale": 1.0,
    }
    base.update(overrides)
    return mod.SanitizedC3DMetadataV1(**base)  # type: ignore[arg-type]


DIRECT_RECEIPT_TYPE_BYPASSES: tuple[tuple[str, object], ...] = (
    ("subject_hash", b"anon_" + b"a" * 64),
    ("subject_hash", None),
    ("trial_tag", 6407),
    ("trial_tag", None),
    ("stature_scale", "1.0"),
    ("mass_scale", np.bool_(True)),
    ("frame_id", ["z_up_rh"]),
    ("units", {"SI"}),
    ("marker_labels", {"LASI", "RASI"}),
    ("marker_labels", "LASI,RASI"),
)


@pytest.mark.parametrize(("field", "bad"), DIRECT_RECEIPT_TYPE_BYPASSES)
def test_direct_receipt_construction_is_type_guarded(field: str, bad: object) -> None:
    with pytest.raises(C3DMetadataTypeError):
        _receipt(**{field: bad})


def test_direct_receipt_rejects_bool_and_non_finite_scalars() -> None:
    for field, bad in (
        ("height_m", True),
        ("mass_kg", float("nan")),
        ("frame_rate_hz", float("inf")),
    ):
        with pytest.raises(C3DMetadataContractError):
            _receipt(**{field: bad})


def _resealed(record: mod.SanitizedC3DMetadataV1, **fields: object) -> object:
    """Rewrite sealed fields and re-sign, isolating the export-boundary guard."""
    for name, value in fields.items():
        object.__setattr__(record, name, value)
    object.__setattr__(record, "metadata_sha256", record._compute_digest())
    return record


def test_forged_marker_cannot_be_sealed_through_the_sanitizer() -> None:
    with pytest.raises(MarkerSchemaError):
        sanitize_and_normalize_c3d_metadata(
            **_raw_fixture(
                marker_labels=(SENTINEL_FORGED_MARKER,),
                required_markers=(SENTINEL_FORGED_MARKER,),
            )
        )


def test_direct_receipt_rejects_marker_outside_the_approved_vocabulary() -> None:
    with pytest.raises(MarkerSchemaError):
        _receipt(marker_labels=(SENTINEL_FORGED_MARKER,))


def test_export_boundary_refuses_a_forged_capture_profile_marker() -> None:
    out = sanitize_and_normalize_c3d_metadata(**_raw_fixture())
    tampered = _resealed(
        out, marker_labels=(SENTINEL_FORGED_MARKER, *out.marker_labels[1:])
    )
    with pytest.raises(MarkerSchemaError):
        tampered.to_canonical_json()  # type: ignore[attr-defined]


def test_export_boundary_refuses_a_record_without_capture_profile_markers() -> None:
    out = sanitize_and_normalize_c3d_metadata(**_raw_fixture())
    tampered = _resealed(out, marker_labels=())
    with pytest.raises(MarkerSchemaError):
        tampered.to_canonical_json()  # type: ignore[attr-defined]


def _ast_literal_strings(
    module_path: Path, *, target: str, keyword: str | None = None
) -> list[str]:
    """Read a module-level string list from a shared source file, no import."""
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    found: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        names = {t.id for t in node.targets if isinstance(t, ast.Name)}
        if target not in names:
            continue
        value: ast.expr = node.value
        if keyword is not None:
            if not isinstance(value, ast.Call):
                continue
            payload = [
                kw.value
                for kw in value.keywords
                if kw.arg == keyword and isinstance(kw.value, (ast.List, ast.Tuple))
            ]
            if not payload:
                continue
            value = payload[0]
        if isinstance(value, (ast.List, ast.Tuple)):
            found = [
                element.value
                for element in value.elts
                if isinstance(element, ast.Constant) and isinstance(element.value, str)
            ]
    return found


def test_approved_vocabulary_is_well_formed_and_tracks_the_shared_marker_maps() -> None:
    approved = mod.TRUSTED_CAPTURE_MARKERS
    if not isinstance(approved, frozenset):
        raise AssertionError("approved marker vocabulary must be a frozen set")
    for label in approved:
        if not mod._MARKER_LABEL_RE.match(label):
            raise AssertionError(f"approved label {label!r} is not a marker name")
    repo_root = Path(mod.__file__).resolve().parents[4]
    plug_in_gait = _ast_literal_strings(
        repo_root / "src/shared/python/motion_pipeline/scaling/marker_maps.py",
        target="PLUG_IN_GAIT",
        keyword="markers",
    )
    golf_protocol = _ast_literal_strings(
        repo_root / "src/shared/python/data_io/swing_capture_import.py",
        target="DEFAULT_MARKER_NAMES",
    )
    if not plug_in_gait or not golf_protocol:
        raise AssertionError(
            "shared marker sources were not located for the drift check"
        )
    drifted = {*plug_in_gait, *golf_protocol} - set(approved)
    if drifted:
        raise AssertionError(
            f"approved vocabulary drifted from the shared sets: {drifted}"
        )


def test_segment_partition_provenance_is_declared_and_guarded() -> None:
    base = mod.normalize_anthropometry(1.82, 82.5, "capture-A")
    if base.segment_partition_id != mod.SEGMENT_PARTITION_ID:
        raise AssertionError("normalizer did not tag the segment partition it used")
    provenance = mod.SEGMENT_PARTITION_PROVENANCE[base.segment_partition_id]
    if not (provenance.source and provenance.method and provenance.caveats):
        raise AssertionError("segment partition provenance is incomplete")
    if provenance.segment_count != len(base.segment_masses_kg):
        raise AssertionError("provenance segment count disagrees with the masses")
    if not math.isclose(
        provenance.raw_fraction_total,
        math.fsum(mod._raw_fractions),
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise AssertionError(
            "declared raw fraction total disagrees with the mirrored table"
        )
    with pytest.raises(C3DMetadataContractError):
        dataclasses.replace(base, segment_partition_id="invented_partition_v99")
    with pytest.raises(C3DMetadataTypeError):
        untyped_none: Any = None
        dataclasses.replace(base, segment_partition_id=untyped_none)


def test_named_partition_rejects_masses_it_did_not_produce() -> None:
    base = mod.normalize_anthropometry(1.82, 82.5, "capture-A")
    masses = list(base.segment_masses_kg)
    moved = masses[0] * 0.5
    masses[0] -= moved
    masses[1] += moved
    foreign = tuple(masses)
    if not math.isclose(math.fsum(foreign), base.mass_kg, rel_tol=0.0, abs_tol=1e-9):
        raise AssertionError("the probe must keep the mass closure")
    # Same check on both entry points: dataclasses.replace runs the record
    # constructor, so the factory-produced base and a direct call must agree.
    with pytest.raises(C3DMetadataContractError):
        _anthropometry(segment_masses_kg=foreign)
    with pytest.raises(C3DMetadataContractError):
        mod.NormalizedAnthropometryV1(
            baseline_id=base.baseline_id,
            height_m=base.height_m,
            mass_kg=base.mass_kg,
            stature_scale=base.stature_scale,
            mass_scale=base.mass_scale,
            segment_masses_kg=foreign,
            segment_partition_id=mod.SEGMENT_PARTITION_ID,
        )


def test_named_partition_accepts_masses_derived_from_its_fractions() -> None:
    mass = 82.5
    first = tuple(fraction * mass for fraction in mod.SEGMENT_MASS_FRACTIONS_16[:-1])
    masses = first + (mass - math.fsum(first),)
    record = mod.NormalizedAnthropometryV1(
        baseline_id="capture-A",
        height_m=1.82,
        mass_kg=mass,
        stature_scale=1.82 / 1.80,
        mass_scale=mass / 80.0,
        segment_masses_kg=masses,
    )
    if record.segment_partition.partition_id != mod.SEGMENT_PARTITION_ID:
        raise AssertionError("a declared-fraction record lost its partition id")


@pytest.mark.parametrize(
    "bad_segments",
    (
        None,
        dict.fromkeys(range(16), 1.0),
        "0123456789abcdef",
        b"0123456789abcdef",
    ),
)
def test_segment_container_is_type_checked_before_use(bad_segments: object) -> None:
    base = mod.normalize_anthropometry(1.82, 82.5, "capture-A")
    with pytest.raises(C3DMetadataTypeError):
        dataclasses.replace(base, segment_masses_kg=bad_segments)  # type: ignore[arg-type]


def test_capture_dir_resolution_failure_is_typed_and_redacted(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    captures = tmp_path / "captures"
    captures.mkdir()
    loop = tmp_path / "capture_loop"
    loop.symlink_to(loop)
    with pytest.raises(CaptureDataDirError) as loop_info:
        resolve_private_capture_dir(
            env={"CAPTURE_DATA_DIR": str(loop)}, repo_root=repo_root
        )
    with pytest.raises(CaptureDataDirError) as root_info:
        resolve_private_capture_dir(
            env={"CAPTURE_DATA_DIR": str(captures)}, repo_root=loop
        )
    for info in (loop_info, root_info):
        text = _diagnostic_text(info.value)
        for needle in ("capture_loop", str(tmp_path)):
            if needle in text:
                raise AssertionError(
                    f"resolution failure leaked the path {needle!r}: {text}"
                )
        if info.value.detail is None:
            raise AssertionError("resolution failure lost its typed value detail")


def test_capture_dir_type_probe_is_typed_and_redacted(tmp_path: Path) -> None:
    """The existence/type probe shares the resolver's redaction seam.

    ``Path.is_dir`` only returns False for ignored errnos; EACCES and
    ENAMETOOLONG escape as raw OSError text that quotes the absolute path.
    Every un-stat-able or wrong-type probe must therefore surface only the
    typed :class:`CaptureDataDirError` with a redacted detail (DBC-15786).
    """
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    def expect_refusal(value: str) -> CaptureDataDirError:
        with pytest.raises(CaptureDataDirError) as info:
            resolve_private_capture_dir(
                env={"CAPTURE_DATA_DIR": value}, repo_root=repo_root
            )
        return info.value

    refusals: list[CaptureDataDirError] = []
    # Wrong type: the path exists but is a regular file.
    plain_file = tmp_path / "ZzztqxSentinelbrook_file"
    plain_file.write_text("not a directory", encoding="utf-8")
    refusals.append(expect_refusal(str(plain_file)))
    # Cannot be stat'ed: the component exceeds the per-name filesystem limit,
    # so pathlib re-raises OSError instead of answering False.
    too_long = tmp_path / ("ZzztqxSentinelbrook" + "x" * 240)
    refusals.append(expect_refusal(str(too_long)))
    # Broken symlink: the existence probe fails inside the wrapper.
    broken = tmp_path / "ZzztqxSentinelbrook_broken"
    broken.symlink_to(tmp_path / "ZzztqxSentinelbrook_nowhere")
    refusals.append(expect_refusal(str(broken)))
    # Permission denied on the parent: only asserted where an unprivileged
    # chmod actually blocks stat (the fleet runners are non-root). The probe
    # call stays outside the inner handler so the test's own PermissionError
    # cannot become the captured error's __context__.
    locked = tmp_path / "ZzztqxSentinelbrook_locked"
    hidden = locked / "captures"
    hidden.mkdir(parents=True)
    os.chmod(locked, 0o000)
    try:
        stat_blocked = False
        try:
            hidden.stat()
        except PermissionError:
            stat_blocked = True
        if stat_blocked:
            refusals.append(expect_refusal(str(hidden)))
    finally:
        # Restore owner-only rwx: locked lives inside the private pytest
        # tmp_path, so traversal and teardown need no group/world bits
        # (the permissive 0o755 literal tripped the security scan).
        os.chmod(locked, stat.S_IRWXU)

    for error in refusals:
        text = _diagnostic_text(error)
        for needle in (*SENTINEL_NEEDLES, str(tmp_path)):
            if needle in text:
                raise AssertionError(
                    f"probe failure leaked {needle!r} via {error!r}: {text}"
                )
        detail = error.detail
        if not isinstance(detail, mod.RedactedValueDetail):
            raise AssertionError(
                f"probe failure lost its typed value detail: {detail!r}"
            )
        if detail.kind != type(tmp_path).__name__:
            raise AssertionError(f"probe failure lost its typed kind: {detail!r}")
        if "CAPTURE_DATA_DIR" not in str(error):
            raise AssertionError("probe failure diagnostic lost the variable name")


def test_validated_segment_storage_stays_immutable() -> None:
    mass = 82.5
    fractions = mod.SEGMENT_MASS_FRACTIONS_16
    segments = [fraction * mass for fraction in fractions]
    segments[15] = mass - sum(segments[:15])
    record = mod.NormalizedAnthropometryV1(
        baseline_id="capture-A",
        height_m=1.82,
        mass_kg=mass,
        stature_scale=1.82 / 1.80,
        mass_scale=mass / 80.0,
        segment_masses_kg=segments,  # type: ignore[arg-type]
    )
    if not isinstance(record.segment_masses_kg, tuple):
        raise AssertionError("validated segment storage must not stay caller-mutable")
    before = record.segment_masses_kg
    segments[0] = 0.0
    segments[1] += 1.0
    if record.segment_masses_kg != before:
        raise AssertionError("mutating the caller list changed a validated record")
    if abs(sum(record.segment_masses_kg) - mass) > 1e-9:
        raise AssertionError("validated segment masses no longer sum to mass_kg")


def test_receipt_partition_reaches_the_caller_through_normalized_anthropometry() -> (
    None
):
    out = sanitize_and_normalize_c3d_metadata(**_raw_fixture())
    anthro = out.normalized_anthropometry()
    if anthro.segment_partition_id != mod.SEGMENT_PARTITION_ID:
        raise AssertionError("receipt anthropometry lost its partition provenance")
