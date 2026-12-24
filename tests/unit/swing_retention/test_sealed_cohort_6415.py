"""Failing-first tests for sealed cohort provenance binding (band2 6415)."""

import hashlib

import pytest

from swing_retention.sealed_cohort import (
    CrossBindingError,
    DigestMismatchError,
    DuplicateSealError,
    InvalidRecordError,
    MissingArtifactError,
    SealedCohortError,
    TruncatedArtifactError,
    seal_cohort,
    verify_seal,
)

pytestmark = pytest.mark.unit


def make(tmp_path, cohort="cohort_a", outcome="out_1", value=42):
    art = tmp_path / f"{outcome}.bin"
    art.write_bytes(f"{cohort}|{outcome}|{value}".encode())
    digest = hashlib.sha256(art.read_bytes()).hexdigest()
    return {
        "cohort_id": cohort,
        "outcome_id": outcome,
        "artifact_relpath": f"{outcome}.bin",
        "provenance_sha256": digest,
        "outcome_value": value,
        "sealed": True,
    }


def recompute(path):
    return int(path.read_text().split("|")[2])


def test_valid_seal_verifies(tmp_path):
    rec = seal_cohort(tmp_path, make(tmp_path), recompute)
    assert verify_seal(rec, tmp_path, recompute) is True
    assert rec["cohort_id"] == "cohort_a" and dict(rec)["outcome_value"] == 42
    with pytest.raises((AttributeError, TypeError)):
        rec.cohort_id = "other"  # type: ignore[misc]


def test_forged_value_with_unrelated_valid_digest(tmp_path):
    (tmp_path / "out_1.bin").write_bytes(b"cohort_a|out_1|999")
    rec = {
        "cohort_id": "cohort_a",
        "outcome_id": "out_1",
        "artifact_relpath": "out_1.bin",
        "provenance_sha256": hashlib.sha256(b"unrelated").hexdigest(),
        "outcome_value": 42,
        "sealed": True,
    }
    with pytest.raises(SealedCohortError):
        verify_seal(rec, tmp_path, recompute)


def test_swapped_cohort_and_mutated_after_seal(tmp_path):
    rec = seal_cohort(tmp_path, make(tmp_path), recompute)
    (tmp_path / "out_1.bin").write_bytes(b"cohort_b|out_1|42")
    with pytest.raises(SealedCohortError):
        verify_seal(rec, tmp_path, recompute)
    with pytest.raises(CrossBindingError):
        seal_cohort(tmp_path, {**make(tmp_path), "cohort_id": "cohort_b"}, recompute)


def test_duplicate_seal_and_typed_inputs(tmp_path):
    rec = seal_cohort(tmp_path, make(tmp_path), recompute)
    with pytest.raises(DuplicateSealError):
        seal_cohort(tmp_path, make(tmp_path), recompute, prior_seals=[rec])
    with pytest.raises(InvalidRecordError):
        seal_cohort(
            tmp_path, {**make(tmp_path), "outcome_value": float("nan")}, recompute
        )
    cyclic: dict = {}
    cyclic["self"] = cyclic
    with pytest.raises(InvalidRecordError):
        seal_cohort(tmp_path, cyclic, recompute)
    with pytest.raises(InvalidRecordError):
        seal_cohort(tmp_path, {**make(tmp_path), "outcome_value": True}, recompute)


def test_missing_empty_escape_and_truncated(tmp_path):
    rec = make(tmp_path)
    (tmp_path / "out_1.bin").unlink()
    with pytest.raises(MissingArtifactError):
        verify_seal(rec, tmp_path, recompute)
    (tmp_path / "out_1.bin").write_bytes(b"")
    with pytest.raises(MissingArtifactError):
        verify_seal(rec, tmp_path, recompute)
    with pytest.raises(SealedCohortError):
        seal_cohort(
            tmp_path, {**make(tmp_path), "artifact_relpath": "../x.bin"}, recompute
        )
    (tmp_path / "out_1.bin").write_bytes(b"cohort_a|out_1")
    trunc = {**rec, "provenance_sha256": hashlib.sha256(b"cohort_a|out_1").hexdigest()}
    with pytest.raises(TruncatedArtifactError):
        seal_cohort(tmp_path, trunc, recompute)


def test_digest_mismatch_typed_and_tuple_recompute(tmp_path):
    rec = seal_cohort(tmp_path, make(tmp_path), recompute)
    (tmp_path / "out_1.bin").write_bytes(b"cohort_a|out_1|999")
    with pytest.raises(DigestMismatchError):
        verify_seal(rec, tmp_path, recompute)

    def recompute_tuple(path):
        c, o, v = path.read_text().split("|")
        return c, o, int(v)

    rec2 = seal_cohort(tmp_path, make(tmp_path), recompute_tuple)
    assert verify_seal(rec2, tmp_path, recompute_tuple) is True
    with pytest.raises(CrossBindingError):
        seal_cohort(
            tmp_path, {**make(tmp_path), "outcome_id": "out_2"}, recompute_tuple
        )


@pytest.mark.parametrize(
    "patch",
    [
        {"outcome_value": float("inf")},
        {"outcome_value": float("-inf")},
        {"outcome_value": 10**400},
        {"outcome_value": "42"},
        {"outcome_value": None},
        {"cohort_id": ""},
        {"cohort_id": 123},
        {"outcome_id": "  "},
        {"provenance_sha256": "XYZ"},
        {"provenance_sha256": "A" * 64},
        {"provenance_sha256": 42},
        {"artifact_relpath": ""},
        {"artifact_relpath": "/abs.bin"},
        {"artifact_relpath": "C:/abs.bin"},
        {"sealed": False},
        {"sealed": 1},
    ],
)
def test_invalid_records_rejected(tmp_path, patch):
    with pytest.raises(InvalidRecordError):
        seal_cohort(tmp_path, {**make(tmp_path), **patch}, recompute)


@pytest.mark.parametrize("claimed", [42, 42.0])
def test_value_disagreeing_with_recompute_is_rejected(tmp_path, claimed):
    # Digest matches the artifact, so only the value guard can reject it.
    rec = {**make(tmp_path, value=999), "outcome_value": claimed}
    with pytest.raises(CrossBindingError):
        seal_cohort(tmp_path, rec, recompute)


def test_symlink_escaping_root_is_rejected(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    rec = make(outside)
    try:
        (root / "link").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")
    rec["artifact_relpath"] = "link/out_1.bin"
    with pytest.raises(SealedCohortError, match="escapes root"):
        verify_seal(rec, root, recompute)


def sealed_bytes(tmp_path, data, cohort="cohort_a", outcome="out_1"):
    """Record whose digest matches ``data``, so only ID binding can refuse it."""
    (tmp_path / "art.bin").write_bytes(data)
    return {
        "cohort_id": cohort,
        "outcome_id": outcome,
        "artifact_relpath": "art.bin",
        "provenance_sha256": hashlib.sha256(data).hexdigest(),
        "outcome_value": 42,
        "sealed": True,
    }


def value_only(path):
    return 42


@pytest.mark.parametrize(
    "claimed", [{"cohort": "cohort_b"}, {"outcome": "out_2"}], ids=["cohort", "outcome"]
)
def test_json_artifact_recording_other_ids_is_refused(tmp_path, claimed):
    data = b'{"cohort_id": "cohort_a", "outcome_id": "out_1", "value": 42}'
    assert seal_cohort(tmp_path, sealed_bytes(tmp_path, data), value_only)
    with pytest.raises(CrossBindingError):
        seal_cohort(tmp_path, sealed_bytes(tmp_path, data, **claimed), value_only)


@pytest.mark.parametrize(
    "data",
    [
        b"\x89BIN\x00\xffcohort_a|out_1|42",
        b"measured cohort_a out_1 42",
        b'["cohort_a", "out_1", 42]',
        b'{"value": 42}',
    ],
    ids=["binary", "free-text", "json-array", "json-without-ids"],
)
def test_artifact_without_readable_ids_is_refused(tmp_path, data):
    with pytest.raises(CrossBindingError, match="cannot be read"):
        seal_cohort(tmp_path, sealed_bytes(tmp_path, data), value_only)


def test_header_id_with_space_is_read_whole(tmp_path):
    data = b"cohort a|out 1|42"
    whole = sealed_bytes(tmp_path, data, "cohort a", "out 1")
    assert seal_cohort(tmp_path, whole, value_only)["cohort_id"] == "cohort a"
    with pytest.raises(CrossBindingError):
        seal_cohort(tmp_path, sealed_bytes(tmp_path, data, "cohort", "out"), value_only)


def test_cohort_only_callable_with_wrong_outcome_is_refused(tmp_path):
    def cohort_only(path):
        return {"cohort_id": "cohort_a", "value": 42}

    data = b"cohort_a|out_1|42"
    assert seal_cohort(tmp_path, sealed_bytes(tmp_path, data), cohort_only)
    with pytest.raises(CrossBindingError):
        seal_cohort(
            tmp_path, sealed_bytes(tmp_path, data, outcome="out_2"), cohort_only
        )
