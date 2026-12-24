"""Seal and unblinding log (epic #17175, MPL-12)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.schema_validation import load_schema
from src.shared.python.prediction_validation.sealing import (
    SEALING_SCHEMA_NAME,
    UNBLINDING_LOG_NAME,
    EvidenceUse,
    SealedPredictions,
    UnblindingRecord,
    current_log_digest,
    read_unblinding_log,
    record_unblinding,
    require_consistent_log,
)

pytestmark = pytest.mark.unit

A, B, C = "aa" * 32, "bb" * 32, "cc" * 32


def seal(**changes: Any) -> SealedPredictions:
    """Return a seal over placeholder digests."""
    fields: dict[str, Any] = {
        "study_id": "study",
        "plan_digest": A,
        "preregistration_digest": A,
        "software_rung_digest": A,
        "data_manifest_digest": A,
        "calibration_digest": A,
        "receipt_digests": (A, B),
        "prior_unblinding_digest": None,
    }
    return SealedPredictions.seal(**(fields | changes))


def test_round_trip_and_schema(tmp_path: Path) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator.check_schema(load_schema(SEALING_SCHEMA_NAME))
    manifest = seal()
    document = json.loads(json.dumps(manifest.to_dict()))
    assert SealedPredictions.from_dict(document) == manifest
    entry = record_unblinding(tmp_path, manifest, B, (C,))
    assert UnblindingRecord.from_dict(entry.to_dict()) == entry
    log = read_unblinding_log(tmp_path)
    assert log is not None and log.records == (entry,)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("plan_digest", B),
        ("receipt_digests", [B, A]),
        ("receipt_digests", [A]),
        ("receipt_digests", []),
        ("prior_unblinding_digest", B),
        ("study_id", "other"),
        ("manifest_digest", B),
        ("extra", 1),
    ],
)
def test_any_edit_breaks_the_seal(name: str, value: Any) -> None:
    with pytest.raises(ContractError):
        SealedPredictions.from_dict(seal().to_dict() | {name: value})


def test_the_first_reading_is_confirmatory_and_repeatable(tmp_path: Path) -> None:
    first = record_unblinding(tmp_path, seal(), B, (C,))
    before = (tmp_path / UNBLINDING_LOG_NAME).read_bytes()
    assert first.evidence_use is EvidenceUse.CONFIRMATORY
    assert record_unblinding(tmp_path, seal(), B, (C,)) == first
    assert (tmp_path / UNBLINDING_LOG_NAME).read_bytes() == before


@pytest.mark.parametrize(
    ("changes", "held_out", "sources"),
    [
        ({"preregistration_digest": B}, B, (C,)),
        ({"receipt_digests": (B,)}, B, (C,)),
        # Renamed study, but the same content or one of the same raw exports.
        ({"study_id": "renamed"}, B, ()),
        ({"study_id": "renamed"}, A, (A, C)),
        # The same seal with other data: the first reading may have led to it.
        ({}, A, (A,)),
    ],
)
def test_data_seen_before_is_exploratory(
    tmp_path: Path, changes: dict[str, Any], held_out: str, sources: tuple[str, ...]
) -> None:
    record_unblinding(tmp_path, seal(), B, (C,))
    second = record_unblinding(tmp_path, seal(**changes), held_out, sources)
    assert second.evidence_use is EvidenceUse.EXPLORATORY
    log = read_unblinding_log(tmp_path)
    assert log is not None
    assert [r.evidence_use.value for r in log.records] == [
        "confirmatory",
        "exploratory",
    ]


def test_an_unrelated_study_stays_confirmatory(tmp_path: Path) -> None:
    record_unblinding(tmp_path, seal(), B, (C,))
    other = record_unblinding(tmp_path, seal(study_id="other"), A, (A,))
    assert other.evidence_use is EvidenceUse.CONFIRMATORY


def test_a_missing_or_shortened_log_is_refused(tmp_path: Path) -> None:
    assert current_log_digest(tmp_path) is None
    record_unblinding(tmp_path, seal(), B, (C,))
    later = seal(prior_unblinding_digest=current_log_digest(tmp_path))
    require_consistent_log(tmp_path, later)
    record_unblinding(tmp_path, later, A, (A,))
    require_consistent_log(tmp_path, later)
    path = tmp_path / UNBLINDING_LOG_NAME
    path.unlink()
    with pytest.raises(ScoringRefusedError, match="there is no"):
        require_consistent_log(tmp_path, later)
    with pytest.raises(ScoringRefusedError, match="there is no"):
        record_unblinding(tmp_path, later, A, (A,))
    record_unblinding(tmp_path, seal(study_id="other"), A, (A,))
    with pytest.raises(ScoringRefusedError, match="does not contain"):
        require_consistent_log(tmp_path, later)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ScoringRefusedError, match="cannot read"):
        current_log_digest(tmp_path)


def test_a_failed_write_keeps_the_old_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_unblinding(tmp_path, seal(), B, (C,))
    before = (tmp_path / UNBLINDING_LOG_NAME).read_bytes()

    def broken(*_: object) -> None:
        """Fail like a full disk."""
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        record_unblinding(tmp_path, seal(study_id="other"), A, (A,))
    assert (tmp_path / UNBLINDING_LOG_NAME).read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == [UNBLINDING_LOG_NAME]
