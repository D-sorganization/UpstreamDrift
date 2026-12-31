"""``ud-sim predict study`` opens no measured shot before the self-check (#17181).

Every study here is generated, see ``test_predict_study_command.py``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.sim_run.cli import main
from tests.unit.prediction_validation.software_rung_fixtures import fail_software_rung
from tests.unit.sim_run import test_predict_study_command as base
from tests.unit.sim_run.test_predict_study_command import (  # noqa: F401
    _cached_software_rung,
    _forged_plant_ledger,
    files,
    opened,
    sealed,
    sealed_template,
)

pytestmark = pytest.mark.unit


def _noise_floor(study: base.Files) -> list[str]:
    return [
        "predict",
        "study",
        "noise-floor",
        f"--plan={study.plan}",
        f"--preregistration={study.preregistration}",
        f"--data-manifest={study.data_manifest}",
        f"--calibration={study.calibration}",
    ]


def _assert_refused_unread(
    arguments: list[str],
    study: base.Files,
    paths: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Run the command and check that it opened no file of measured values.

    The conditions and the bench records count: both hold what was measured on the
    shafts.
    """
    paths.clear()
    assert main(arguments) == 2
    assert "software rung is failed" in capsys.readouterr().err
    assert os.path.realpath(study.plan) in paths
    measured: tuple[Path, ...] = (
        study.calibration,
        study.held_out,
        study.conditions,
        *study.bench,
    )
    assert not {os.path.realpath(path) for path in measured} & set(paths)


@pytest.mark.parametrize("command", ["seal", "noise-floor"])
def test_a_failed_self_check_leaves_the_calibration_file_closed(
    command: str,
    files: base.Files,  # noqa: F811
    opened: list[str],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = files.seal_args() if command == "seal" else _noise_floor(files)
    fail_software_rung(monkeypatch)
    _assert_refused_unread(arguments, files, opened, capsys)
    assert not files.seal.exists()


def test_a_failed_self_check_leaves_the_files_of_a_sealed_study_closed(
    sealed: base.Files,  # noqa: F811
    opened: list[str],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fail_software_rung(monkeypatch)
    _assert_refused_unread(sealed.score_args(), sealed, opened, capsys)
