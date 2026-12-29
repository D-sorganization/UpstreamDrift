"""The paired study examines no measured record before the self-check (#17181).

Every study here is generated, see ``paired_study_fixtures.py``. Each input below is
refused by itself, so the refusal of the self-check shows which check came first.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from src.shared.python.prediction_validation import (
    study_predictions,
    synthetic_validation,
)
from src.shared.python.prediction_validation.errors import (
    PredictionValidationError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.sealing import UNBLINDING_LOG_NAME
from tests.unit.prediction_validation.paired_study_fixtures import (
    BENCH,
    ForgedStudy,
    forged_study,
    rules,
)
from tests.unit.prediction_validation.software_rung_fixtures import (
    fail_software_rung,
    share_software_rung,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("forged_plant_ledger")]


@pytest.fixture(autouse=True)
def _shared_software_rung(monkeypatch: pytest.MonkeyPatch) -> None:
    """Share the self-check between tests."""
    share_software_rung(monkeypatch)


def _drop_a_bench_record(study: ForgedStudy) -> None:
    study.bench = BENCH[1:]


def _drop_a_calibration_value(study: ForgedStudy) -> None:
    calibration = study.inputs.calibration
    shots = calibration.measurements[1:]
    study.change(calibration=replace(calibration, measurements=shots))


def _name_another_plan(study: ForgedStudy) -> None:
    manifest = replace(study.inputs.data_manifest, plan_digest="ab" * 32)
    study.change(data_manifest=manifest)


@pytest.mark.parametrize(
    ("spoil", "reason"),
    [
        (_drop_a_bench_record, "bench records and planned shafts differ"),
        (_drop_a_calibration_value, "1 planned values are missing"),
        (_name_another_plan, "plan"),
    ],
)
def test_sealing_runs_the_self_check_before_it_examines_a_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spoil: Callable[[ForgedStudy], None],
    reason: str,
) -> None:
    study = forged_study(tmp_path)
    spoil(study)
    with pytest.raises(PredictionValidationError, match=reason):
        study.seal()
    seen = fail_software_rung(monkeypatch)
    with pytest.raises(ScoringRefusedError, match="software rung is failed"):
        study.seal()
    assert seen == [rules()]
    assert not (tmp_path / UNBLINDING_LOG_NAME).exists()


def test_scoring_runs_the_self_check_before_it_compares_the_calibration_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = forged_study(tmp_path)
    sealed = study.seal()
    log = (tmp_path / UNBLINDING_LOG_NAME).read_bytes()
    _drop_a_calibration_value(study)
    with pytest.raises(ScoringRefusedError, match="calibration_digest"):
        study.score(sealed)
    seen = fail_software_rung(monkeypatch)
    with pytest.raises(ScoringRefusedError, match="software rung is failed"):
        study.score(sealed)
    assert seen == [rules()]
    assert study.loads == 0
    assert (tmp_path / UNBLINDING_LOG_NAME).read_bytes() == log


def test_the_earlier_import_path_still_gives_the_same_function() -> None:
    assert "software_rung_digest" in study_predictions.__all__
    assert (
        study_predictions.software_rung_digest
        is synthetic_validation.software_rung_digest
    )
