"""Failing-first zero-mock TDD suite for UpstreamDrift#12726 receipt provenance gate."""

from __future__ import annotations

import ast
from collections.abc import Callable
import copy
import importlib
import inspect
import json
from pathlib import Path
import pkgutil
from typing import cast
import pytest

from src.shared.python.pose_estimation.video_files import VIDEO_SUFFIXES
import src.shared.python.motion_pipeline.sources as motion_sources
from scripts.ci.verify_12726_receipt_provenance import (
    ALLOWED_DERIVED_EXTS,
    EMPTY_SHA256,
    FORBIDDEN_RAW_EXTS,
    LeakageAuditError,
    NonCircularityError,
    ProvenanceHashError,
    ReceiptProvenanceError,
    SessionSplitIntegrityError,
    compute_receipt_sha256,
    main,
    verify_receipt_file,
    verify_receipt_payload,
)

pytestmark = pytest.mark.unit

SHA_A = "a" * 64
SHA_B = "b" * 64


def _valid_receipt() -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": "nsx97-private-capture-receipt/1",
        "issue_ref": "UpstreamDrift#12726",
        "data_origin": "private_anonymous_capture",
        "is_synthetic": False,
        "capture_epoch_utc": "2026-11-15T18:00:00Z",
        "subject_ids": ["anon_s001", "anon_s002"],
        "capture_artifacts": [
            {
                "artifact_id": "cap_001",
                "session_id": "sess_cal_01",
                "subject_id": "anon_s001",
                "external_ref": "private_vault/cohort_2026_q4/cap_001.sha256_ref",
                "sha256": SHA_A,
                "size_bytes": 245760,
            },
            {
                "artifact_id": "cap_002",
                "session_id": "sess_eval_01",
                "subject_id": "anon_s002",
                "external_ref": "private_vault/cohort_2026_q4/cap_002.sha256_ref",
                "sha256": SHA_B,
                "size_bytes": 311296,
            },
        ],
        "session_split": {
            "calibration_session_ids": ["sess_cal_01"],
            "evaluation_session_ids": ["sess_eval_01"],
        },
        "non_circularity": {
            "non_circular_fit": True,
            "manifold_fit_session_ids": ["sess_cal_01"],
            "reference_basis": "calibration_split_jacobian_v1",
        },
    }
    payload["receipt_sha256"] = compute_receipt_sha256(payload)
    return payload


def test_ac01_valid_receipt_passes_and_tamper_fails_closed() -> None:
    receipt = _valid_receipt()
    verdict = verify_receipt_payload(receipt)
    assert verdict.passed is True
    assert verdict.artifact_count == 2
    assert verdict.receipt_sha256 == receipt["receipt_sha256"]

    tampered = copy.deepcopy(receipt)
    tampered["capture_artifacts"][0]["size_bytes"] = 245761  # type: ignore[index]
    with pytest.raises(ProvenanceHashError, match="receipt_sha256"):
        verify_receipt_payload(tampered)


@pytest.mark.parametrize(
    "bad_sha,bad_size",
    [
        (EMPTY_SHA256, 1024),
        ("A" * 64, 1024),
        ("not-hex", 1024),
        (SHA_A, 0),
        (SHA_A, True),
    ],
)
def test_ac01_rejects_empty_sha_malformed_hash_and_invalid_size(
    bad_sha: str, bad_size: object
) -> None:
    receipt = _valid_receipt()
    receipt["capture_artifacts"][0]["sha256"] = bad_sha  # type: ignore[index]
    receipt["capture_artifacts"][0]["size_bytes"] = bad_size  # type: ignore[index]
    receipt["receipt_sha256"] = compute_receipt_sha256(receipt)
    with pytest.raises(ProvenanceHashError):
        verify_receipt_payload(receipt)


def test_ac02_rejects_empty_overlapping_or_orphan_session_splits() -> None:
    overlap = _valid_receipt()
    overlap["session_split"] = {
        "calibration_session_ids": ["sess_cal_01", "sess_eval_01"],
        "evaluation_session_ids": ["sess_eval_01"],
    }
    overlap["receipt_sha256"] = compute_receipt_sha256(overlap)
    with pytest.raises(SessionSplitIntegrityError, match="disjoint"):
        verify_receipt_payload(overlap)

    empty_eval = _valid_receipt()
    empty_eval["session_split"] = {
        "calibration_session_ids": ["sess_cal_01", "sess_eval_01"],
        "evaluation_session_ids": [],
    }
    empty_eval["receipt_sha256"] = compute_receipt_sha256(empty_eval)
    with pytest.raises(SessionSplitIntegrityError, match="non-empty"):
        verify_receipt_payload(empty_eval)


@pytest.mark.parametrize(
    "field_mut",
    [
        ("external_ref", "data/raw/swing_01.c3d"),
        ("external_ref", "captures/session_01.mat"),
        ("external_ref", "/Users/athlete/captures/cap_001.json"),
        ("external_ref", r"C:\Users\dev\captures\cap_001.json"),
        ("external_ref", "file:///home/user/cap_001.json"),
        ("external_ref", "../outside/cap_001.json"),
        ("external_ref", "~/captures/cap.json"),
        ("external_ref", "raw/swing_01.c3d.gz"),
        ("external_ref", "raw/swing_01.c3d.zip"),
        ("external_ref", "raw/swing.trc.bz2"),
        ("external_ref", "raw/swing_01.c3d."),
        ("external_ref", "private_vault/cap_001.tar"),
        ("external_ref", "file:/etc/cap.json"),
        ("external_ref", "file:C:/cap.json"),
        ("external_ref", "raw/swing.c3d "),
        ("external_ref", "raw/swing.c3d\t"),
        ("external_ref", "raw/swing.c3d?dl=1"),
        ("external_ref", "raw/swing.c3d#x"),
        ("external_ref", "raw/bundle.tgz"),
        ("external_ref", "raw/bundle.rar"),
        ("external_ref", "raw/bundle.zst"),
        ("external_ref", "raw/swing.c3d::$DATA"),
        ("external_ref", "raw/swing.mp4:Zone.Identifier"),
        ("external_ref", "raw/cap.zip::$DATA"),
        ("external_ref", "raw/swing.c3d\u200b"),
        ("external_ref", "raw/swing.c3d\u200d"),
        ("external_ref", "raw/swing.c3d\ufeff"),
        ("external_ref", "raw/bundle.cab"),
        ("external_ref", "raw/disk.iso"),
        ("external_ref", "raw/disk.dmg"),
        ("external_ref", "raw/SWING~1.HDF"),
        ("subject_id", "john.doe @example.com"),
        ("subject_id", "Tiger_Woods_01"),
    ],
)
def test_ac03_rejects_raw_capture_local_paths_and_pii(
    field_mut: tuple[str, str],
) -> None:
    key, bad_val = field_mut
    receipt = _valid_receipt()
    receipt["capture_artifacts"][0][key] = bad_val  # type: ignore[index]
    if key == "subject_id":
        receipt["subject_ids"] = [bad_val, "anon_s002"]
    receipt["receipt_sha256"] = compute_receipt_sha256(receipt)
    with pytest.raises(LeakageAuditError):
        verify_receipt_payload(receipt)


@pytest.mark.parametrize(
    "short_name",
    [
        "raw/SWING~1.HDF",  # 8.3 alias of swing.hdf5 (raw capture)
        "raw/BUNDLE~1.LZM",  # 8.3 alias of bundle.lzma (archive)
        "raw/BUNDLE~1.TBZ",  # 8.3 alias of bundle.tbz2 (archive)
        "raw/swing~2.json",  # any mid-ref tilde, whatever the suffix
        "raw~1/cap.json",  # a short-named directory segment
    ],
)
def test_ac03_rejects_ntfs_short_name_tilde_anywhere(short_name: str) -> None:
    """An 8.3 short name hides the real suffix; a tilde anywhere is refused."""
    receipt = _valid_receipt()
    receipt["capture_artifacts"][0]["external_ref"] = short_name  # type: ignore[index]
    receipt["receipt_sha256"] = compute_receipt_sha256(receipt)
    with pytest.raises(LeakageAuditError, match="'~'"):
        verify_receipt_payload(receipt)


@pytest.mark.parametrize(
    "mut_kind",
    [
        "synthetic_flag",
        "wrong_origin",
        "circular_eval_fit",
        "epoch_zero",
        "epoch_offset",
        "epoch_future",
    ],
)
def test_ac04_ac05_rejects_synthetic_substitution_circularity_and_epoch_zero(
    mut_kind: str,
) -> None:
    receipt = _valid_receipt()
    if mut_kind == "synthetic_flag":
        receipt["is_synthetic"] = True
    elif mut_kind == "wrong_origin":
        receipt["data_origin"] = "model_scenario"
    elif mut_kind == "circular_eval_fit":
        receipt["non_circularity"]["manifold_fit_session_ids"] = ["sess_eval_01"]  # type: ignore[index]
    elif mut_kind == "epoch_offset":
        receipt["capture_epoch_utc"] = "2026-11-15T18:00:00+05:00"
    elif mut_kind == "epoch_future":
        receipt["capture_epoch_utc"] = "9999-12-31T23:59:59Z"
    else:
        receipt["capture_epoch_utc"] = "1970-01-01T00:00:00Z"
    receipt["receipt_sha256"] = compute_receipt_sha256(receipt)
    with pytest.raises(NonCircularityError):
        verify_receipt_payload(receipt)


@pytest.mark.parametrize(
    "mut_kind",
    [
        "empty_subjects",
        "duplicate_subjects",
        "unlisted_subject",
        "duplicate_artifact",
        "duplicate_sha",
    ],
)
def test_ac01_rejects_inconsistent_subject_and_artifact_inventory(
    mut_kind: str,
) -> None:
    receipt = _valid_receipt()
    artifacts = receipt["capture_artifacts"]  # type: ignore[assignment]
    if mut_kind == "empty_subjects":
        receipt["subject_ids"] = []
    elif mut_kind == "duplicate_subjects":
        receipt["subject_ids"] = ["anon_s001", "anon_s001"]
    elif mut_kind == "unlisted_subject":
        receipt["subject_ids"] = ["anon_zzzz", "anon_s002"]
    elif mut_kind == "duplicate_artifact":
        artifacts.append(copy.deepcopy(artifacts[0]))  # type: ignore[attr-defined,index]
    else:
        artifacts[1]["sha256"] = SHA_A  # type: ignore[index]
    receipt["receipt_sha256"] = compute_receipt_sha256(receipt)
    with pytest.raises(ReceiptProvenanceError):
        verify_receipt_payload(receipt)


def test_ac01_accepts_real_digest_sharing_empty_prefix() -> None:
    receipt = _valid_receipt()
    receipt["capture_artifacts"][0]["sha256"] = "e3b0c442" + "1" * 56  # type: ignore[index]
    receipt["receipt_sha256"] = compute_receipt_sha256(receipt)
    assert verify_receipt_payload(receipt).passed is True


def test_ac06_cli_exits_zero_on_valid_and_nonzero_on_invalid(tmp_path: Path) -> None:
    good_file = tmp_path / "valid_receipt.json"
    good_file.write_text(json.dumps(_valid_receipt(), sort_keys=True), encoding="utf-8")
    assert main([str(good_file)]) == 0

    bad = _valid_receipt()
    bad["is_synthetic"] = True
    bad["receipt_sha256"] = compute_receipt_sha256(bad)
    bad_file = tmp_path / "bad_receipt.json"
    bad_file.write_text(json.dumps(bad, sort_keys=True), encoding="utf-8")
    assert main([str(bad_file)]) == 2


def test_ac06_cli_exits_two_on_undecodable_or_deeply_nested_input(
    tmp_path: Path,
) -> None:
    non_utf8 = tmp_path / "non_utf8.json"
    non_utf8.write_bytes(b"\xff\xfe{}")
    assert main([str(non_utf8)]) == 2

    nested = tmp_path / "nested.json"
    nested.write_text("[" * 100_000, encoding="utf-8")
    assert main([str(nested)]) == 2


def test_ac06_cli_exits_two_on_oversized_integer_and_nul_path(tmp_path: Path) -> None:
    oversized = tmp_path / "oversized_int.json"
    oversized.write_text('{"n": ' + "9" * 5001 + "}", encoding="utf-8")
    assert main([str(oversized)]) == 2

    assert main(["a\x00b"]) == 2


def test_ac06_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    dup = tmp_path / "duplicate.json"
    text = json.dumps(_valid_receipt())
    dup.write_text(
        text.replace(
            '"is_synthetic": false',
            '"is_synthetic": true, "is_synthetic": false',
        ),
        encoding="utf-8",
    )
    with pytest.raises(ReceiptProvenanceError, match="duplicate"):
        verify_receipt_file(dup)


def test_ac06_loader_rejects_non_path_argument() -> None:
    with pytest.raises(ReceiptProvenanceError, match="Path"):
        verify_receipt_file("receipt.json")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "video_ref",
    [
        "raw/swing_01.mkv",  # the capture rig records MJPEG in Matroska
        "raw/swing_01.webm",
        "raw/swing_01.m4v",
        "raw/swing_01.MKV",
    ],
)
def test_ac03_rejects_every_repo_video_container(video_ref: str) -> None:
    """Raw subject video in any container the pose pipeline ingests is refused."""
    receipt = _valid_receipt()
    artifacts = cast("list[dict[str, object]]", receipt["capture_artifacts"])
    artifacts[0]["external_ref"] = video_ref
    receipt["receipt_sha256"] = compute_receipt_sha256(receipt)
    with pytest.raises(LeakageAuditError, match="raw capture"):
        verify_receipt_payload(receipt)


def test_forbidden_raw_exts_cover_the_repo_video_suffixes() -> None:
    """VIDEO_SUFFIXES is the single definition of a video file; pin the gate to it."""
    assert set(VIDEO_SUFFIXES) <= FORBIDDEN_RAW_EXTS


REPO_ROOT = Path(__file__).resolve().parents[3]
ORCHESTRATOR_SOURCE = REPO_ROOT / "src/shared/python/motion_pipeline/orchestrator.py"
FORMAT_MATRIX_DOC = REPO_ROOT / "docs/motion_pipeline/formats.md"


def _adapter_file_extensions() -> set[str]:
    """Every suffix a motion-pipeline source adapter declares, registered or not."""
    found: set[str] = set()
    for module_info in pkgutil.iter_modules(motion_sources.__path__):
        module = importlib.import_module(
            f"{motion_sources.__name__}.{module_info.name}"
        )
        for _, cls in inspect.getmembers(module, inspect.isclass):
            declared = cls.__dict__.get("file_extensions")
            if cls.__module__ == module.__name__ and isinstance(declared, tuple):
                found.update(ext.lower() for ext in declared)
    return found


def _orchestrator_capture_extensions() -> set[str]:
    """The suffix keys of the orchestrator's ``_detect_format`` map, read without importing it."""
    tree = ast.parse(ORCHESTRATOR_SOURCE.read_text(encoding="utf-8"))
    detect = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_detect_format"
    )
    keys = (
        key.value
        for node in ast.walk(detect)
        if isinstance(node, ast.Dict)
        for key in node.keys
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    )
    return {key.lower() for key in keys}


def _documented_format_extensions() -> set[str]:
    """The Extension column of the hand-maintained format matrix."""
    found: set[str] = set()
    for line in FORMAT_MATRIX_DOC.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 2 or not cells[0].startswith("**"):
            continue
        found.update(tok.lower() for tok in cells[1].split("`") if tok.startswith("."))
    return found


@pytest.mark.parametrize(
    "capture_ref",
    [
        "raw/swing_01.bvh",  # BVHAdapter input
        "raw/swing_01.qtm",  # native Qualisys capture
        "raw/swing_01.fbx",  # orchestrator capture source
        "raw/swing_01.sto",  # OpenSimSTOMOTAdapter input
        "raw/swing_01.mot",
        "raw/swing_01.BVH",
    ],
)
def test_ac03_rejects_every_repo_motion_capture_format(capture_ref: str) -> None:
    """A raw capture in any format the motion pipeline ingests is refused."""
    receipt = _valid_receipt()
    artifacts = cast("list[dict[str, object]]", receipt["capture_artifacts"])
    artifacts[0]["external_ref"] = capture_ref
    receipt["receipt_sha256"] = compute_receipt_sha256(receipt)
    with pytest.raises(LeakageAuditError, match="raw capture"):
        verify_receipt_payload(receipt)


@pytest.mark.parametrize(
    "source,anchor",
    [
        (_adapter_file_extensions, ".bvh"),
        (_orchestrator_capture_extensions, ".fbx"),
        (_documented_format_extensions, ".qtm"),
    ],
)
def test_forbidden_raw_exts_cover_the_repo_motion_capture_formats(
    source: Callable[[], set[str]], anchor: str
) -> None:
    """Pin the gate to every motion-capture input format; only derived tables are allowed."""
    extensions = source()
    assert anchor in extensions, f"{anchor} missing: the format source moved"
    assert extensions - ALLOWED_DERIVED_EXTS <= FORBIDDEN_RAW_EXTS


def test_allowed_derived_exts_are_explicit_and_disjoint() -> None:
    """Only derived keypoint tables may be referenced; widening this needs a test change."""
    assert frozenset({".json", ".csv"}) == ALLOWED_DERIVED_EXTS
    assert not ALLOWED_DERIVED_EXTS & FORBIDDEN_RAW_EXTS
