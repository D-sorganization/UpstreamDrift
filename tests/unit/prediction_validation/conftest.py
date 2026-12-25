"""Shared fixtures of the prediction-validation tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit.prediction_validation.paired_study_fixtures import (
    install_forged_ledger,
)


@pytest.fixture
def forged_plant_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the manufactured plant through, see ``install_forged_ledger``."""
    install_forged_ledger(tmp_path, monkeypatch)
