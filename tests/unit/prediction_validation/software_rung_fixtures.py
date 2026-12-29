"""Run the software self-check once per document, or make it fail (#17181)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from src.shared.python.prediction_validation import synthetic_validation
from src.shared.python.prediction_validation.manufactured_plant import (
    AdaptingGolferPlant,
)
from src.shared.python.prediction_validation.preregistration import PreRegistration

_RUNS: dict[tuple[str, str], Any] = {}
_run = synthetic_validation.run_synthetic_validation


def _run_once(config: Any) -> Any:
    """Run the real self-check once per truth and document; it is deterministic."""
    truth = config.truth_plant
    key = (type(truth).__name__, config.preregistration.body_digest())
    if key not in _RUNS:
        _RUNS[key] = _run(config)
    return _RUNS[key]


def share_software_rung(monkeypatch: pytest.MonkeyPatch) -> None:
    """Share the results of the real self-check between tests."""
    monkeypatch.setattr(synthetic_validation, "run_synthetic_validation", _run_once)


def fail_software_rung(monkeypatch: pytest.MonkeyPatch) -> list[PreRegistration]:
    """Run every later self-check against a golfer who adapts, which must fail.

    Returns:
        The rules of every self-check that was run, filled as they run.
    """
    seen: list[PreRegistration] = []

    def failing(config: Any) -> Any:
        """Note the rules and run with the other truth."""
        seen.append(config.preregistration)
        truth = AdaptingGolferPlant(length_sensitivity=1.5, head_mass_sensitivity=0.5)
        return _run_once(replace(config, truth_plant=truth))

    synthetic_validation._software_rung.cache_clear()
    monkeypatch.setattr(synthetic_validation, "run_synthetic_validation", failing)
    return seen
