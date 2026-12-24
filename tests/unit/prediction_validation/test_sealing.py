"""Seal and unblinding log (epic #17175, MPL-12)."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.baselines import KinematicRegression
from src.shared.python.prediction_validation.noise_ceilings import NoiseCeilingBasis
from src.shared.python.prediction_validation.schema_validation import load_schema
from src.shared.python.prediction_validation.sealed_rules import SealEntry
from src.shared.python.prediction_validation.sealing import (
    SEALING_SCHEMA_NAME,
    UNBLINDING_LOG_NAME,
    EvidenceUse,
    SealedPredictions,
    UnblindingRecord,
    current_log_digest,
    open_unblinding,
    read_unblinding_log,
    record_seal,
    record_unblinding,
    require_consistent_log,
    require_logged,
)

pytestmark = pytest.mark.unit

A, B, C = "aa" * 32, "bb" * 32, "cc" * 32
REGRESSION = KinematicRegression.fit(
    [[0.0], [1.0], [2.0]], [0.0, 1.0, 3.0], 1.0, ("peak_hand_speed_mps",)
)


def seal(**changes: Any) -> SealedPredictions:
    """Return a seal over placeholder digests."""
    fields: dict[str, Any] = {
        "study_id": "study",
        "plan_digest": A,
        "preregistration_digest": A,
        "software_rung_digest": A,
        "data_manifest_digest": A,
        "calibration_digest": A,
        "plant_identity": A,
        "conditions_digest": A,
        "settings_digest": A,
        "plant_rules_digest": A,
        "software_versions": {"python": "3.12.0", "numpy": "2.0.0", "scipy": "1.14.0"},
        "baseline_regressions": {"club_speed": REGRESSION},
        "receipt_digests": (A, B),
        "prior_unblinding_digest": None,
    }
    return SealedPredictions.seal(**(fields | changes))


def logged(
    directory: Path, manifest: SealedPredictions, exports: tuple[str, ...] = (C,)
) -> SealedPredictions:
    """Write the log entry of a seal once, as sealing does, and return the seal."""
    log = read_unblinding_log(directory)
    known = () if log is None else log.seals
    if all(item.manifest_digest != manifest.manifest_digest for item in known):
        entry = SealEntry(
            study_id=manifest.study_id,
            manifest_digest=manifest.manifest_digest,
            preregistration_digest=manifest.preregistration_digest,
            export_digests=exports,
            max_noise_sd={"club_speed": 0.3},
            noise_ceiling_basis=NoiseCeilingBasis.without_pilot(decided=True),
            kinematic_features=("peak_hand_speed_mps",),
        )
        record_seal(directory, entry)
    return manifest


def read(
    directory: Path, manifest: SealedPredictions, held_out: str, sources: Any
) -> UnblindingRecord:
    """Log the seal, open the log and complete the reading, as the driver does."""
    logged(directory, manifest, sources or (held_out,))
    open_unblinding(directory, manifest, sources or (held_out,))
    return record_unblinding(directory, manifest, held_out, sources)


def test_round_trip_and_schema(tmp_path: Path) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator.check_schema(load_schema(SEALING_SCHEMA_NAME))
    manifest = seal()
    document = json.loads(json.dumps(manifest.to_dict()))
    assert SealedPredictions.from_dict(document) == manifest
    entry = read(tmp_path, manifest, B, (C,))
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
        ("software_versions", {"python": "3.12.0", "numpy": "2.0.0"}),
        (
            "software_versions",
            {"python": "3.12.1", "numpy": "2.0.0", "scipy": "1.14.0"},
        ),
        ("baseline_regressions", {}),
        ("baseline_regressions", {"ball_speed": REGRESSION.to_dict()}),
        ("baseline_regressions", {"club_speed": {}}),
    ],
)
def test_any_edit_breaks_the_seal(name: str, value: Any) -> None:
    with pytest.raises(ContractError):
        SealedPredictions.from_dict(seal().to_dict() | {name: value})


def test_the_first_reading_is_confirmatory_and_repeatable(tmp_path: Path) -> None:
    first = read(tmp_path, seal(), B, (C,))
    before = (tmp_path / UNBLINDING_LOG_NAME).read_bytes()
    assert first.evidence_use is EvidenceUse.CONFIRMATORY
    assert read(tmp_path, seal(), B, (C,)) == first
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
    read(tmp_path, seal(), B, (C,))
    second = read(tmp_path, seal(**changes), held_out, sources)
    assert second.evidence_use is EvidenceUse.EXPLORATORY
    log = read_unblinding_log(tmp_path)
    assert log is not None
    assert [r.evidence_use.value for r in log.records] == [
        "confirmatory",
        "exploratory",
    ]


def test_an_unrelated_study_stays_confirmatory(tmp_path: Path) -> None:
    read(tmp_path, seal(), B, (C,))
    unrelated = seal(study_id="other", data_manifest_digest=B)
    other = read(tmp_path, unrelated, A, (A,))
    assert other.evidence_use is EvidenceUse.CONFIRMATORY


def test_a_missing_or_shortened_log_is_refused(tmp_path: Path) -> None:
    assert current_log_digest(tmp_path) is None
    read(tmp_path, seal(), B, (C,))
    later = seal(prior_unblinding_digest=current_log_digest(tmp_path))
    with pytest.raises(ScoringRefusedError, match="no entry of this seal"):
        require_consistent_log(tmp_path, later)
    require_consistent_log(tmp_path, logged(tmp_path, later))
    read(tmp_path, later, A, (A,))
    require_consistent_log(tmp_path, later)
    path = tmp_path / UNBLINDING_LOG_NAME
    path.unlink()
    with pytest.raises(ScoringRefusedError, match="there is no"):
        require_consistent_log(tmp_path, later)
    with pytest.raises(ScoringRefusedError, match="there is no"):
        open_unblinding(tmp_path, later, (A,))
    assert not path.exists()
    read(tmp_path, seal(study_id="other"), A, (A,))
    with pytest.raises(ScoringRefusedError, match="does not contain"):
        require_consistent_log(tmp_path, later)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ScoringRefusedError, match="cannot read"):
        current_log_digest(tmp_path)


def test_a_failed_write_keeps_the_old_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read(tmp_path, seal(), B, (C,))
    before = (tmp_path / UNBLINDING_LOG_NAME).read_bytes()

    def broken(*_: object) -> None:
        """Fail like a full disk."""
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        read(tmp_path, seal(study_id="other"), A, (A,))
    assert (tmp_path / UNBLINDING_LOG_NAME).read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == [UNBLINDING_LOG_NAME]


@pytest.mark.parametrize("text", ["[" * 100_000, '{"a":' * 100_000, "{", "", "null"])
def test_a_damaged_log_is_refused_and_not_a_traceback(
    tmp_path: Path, text: str
) -> None:
    (tmp_path / UNBLINDING_LOG_NAME).write_text(text, encoding="utf-8")
    with pytest.raises(ScoringRefusedError, match="cannot read"):
        read_unblinding_log(tmp_path)


def test_a_load_that_fails_makes_later_seals_exploratory(tmp_path: Path) -> None:
    # Review R3, finding 5: the loader raised, and nothing was on disk.
    open_unblinding(tmp_path, logged(tmp_path, seal()), (C,))
    log = read_unblinding_log(tmp_path)
    assert log is not None and log.records == ()
    assert log.failed_openings(seal().manifest_digest) == 1
    for changes, sources in (
        ({"preregistration_digest": B}, (C,)),
        ({"study_id": "renamed", "data_manifest_digest": B}, (A, C)),
        ({"study_id": "renamed"}, (A,)),
    ):
        entry = read(tmp_path, seal(**changes), B, sources)
        assert entry.evidence_use is EvidenceUse.EXPLORATORY


def test_a_failed_load_may_be_repeated_under_the_same_seal(tmp_path: Path) -> None:
    open_unblinding(tmp_path, logged(tmp_path, seal()), (C,))
    assert read(tmp_path, seal(), B, (C,)).evidence_use is EvidenceUse.CONFIRMATORY
    log = read_unblinding_log(tmp_path)
    assert log is not None
    assert log.failed_openings(seal().manifest_digest) == 1


def test_a_reading_without_an_opening_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ScoringRefusedError, match="there is no"):
        record_unblinding(tmp_path, seal(), B, (C,))
    logged(tmp_path, seal())
    with pytest.raises(ScoringRefusedError, match="without opening"):
        record_unblinding(tmp_path, seal(), B, (C,))
    other = seal(study_id="other")
    open_unblinding(tmp_path, logged(tmp_path, other), (A,))
    with pytest.raises(ContractError, match="never opened"):
        record_unblinding(tmp_path, seal(), B, (C,))


def test_a_seal_made_after_an_opening_names_it(tmp_path: Path) -> None:
    open_unblinding(tmp_path, logged(tmp_path, seal()), (C,))
    later = seal(prior_unblinding_digest=current_log_digest(tmp_path))
    read(tmp_path, later, B, (C,))
    require_consistent_log(tmp_path, later)


def test_an_edited_evidence_use_is_refused(tmp_path: Path) -> None:
    read(tmp_path, seal(), B, (C,))
    read(tmp_path, seal(preregistration_digest=B), B, (C,))
    path = tmp_path / UNBLINDING_LOG_NAME
    path.write_text(
        path.read_text(encoding="utf-8").replace("exploratory", "confirmatory"),
        encoding="utf-8",
    )
    with pytest.raises(ScoringRefusedError, match="by the entries before it"):
        read_unblinding_log(tmp_path)


def test_only_a_record_in_the_log_counts(tmp_path: Path) -> None:
    entry = read(tmp_path, seal(), B, (C,))
    require_logged(tmp_path, seal(), entry, (C,))
    for changes in (
        {"manifest_digest": B},
        {"study_id": "other"},
        {"plan_digest": B},
        {"preregistration_digest": B},
        {"held_out_digest": A},
        {"held_out_sources": (A,)},
        {"evidence_use": EvidenceUse.EXPLORATORY},
    ):
        with pytest.raises(ScoringRefusedError):
            require_logged(tmp_path, seal(), replace(entry, **changes), (C,))
    with pytest.raises(ScoringRefusedError, match="raw exports"):
        require_logged(tmp_path, seal(), entry, (A,))
    (tmp_path / UNBLINDING_LOG_NAME).unlink()
    with pytest.raises(ScoringRefusedError, match="there is no"):
        require_logged(tmp_path, seal(), entry, (C,))
