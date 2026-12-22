"""A solve shared by the processes of a test run is made once and unchanged."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.unit.model_appearance.hand_backends import _run_shared

pytestmark = pytest.mark.unit


def test_a_solve_is_made_once_and_read_back_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_run_shared, "_DIRECTORY", [tmp_path])
    values = np.random.default_rng(1).normal(size=(50, 3))
    made: list[int] = []

    def solve() -> dict[str, np.ndarray]:
        made.append(1)
        return {"lead": values}

    first = _run_shared.run_shared("pair", solve)
    again = _run_shared.run_shared("pair", solve)
    assert len(made) == 1
    assert first["lead"] is values
    assert again["lead"].tobytes() == values.tobytes()
    _run_shared.run_shared("other", solve)
    assert len(made) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "other.pickle",
        "pair.pickle",
    ]


def test_a_failed_solve_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_run_shared, "_DIRECTORY", [tmp_path])

    def fail() -> None:
        raise ValueError("no pose")

    with pytest.raises(ValueError, match="no pose"):
        _run_shared.run_shared("pair", fail)
    assert list(tmp_path.iterdir()) == []


def test_without_a_run_directory_every_call_solves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_run_shared, "_DIRECTORY", [])
    made: list[int] = []
    for _ in range(2):
        _run_shared.run_shared("pair", lambda: made.append(1))
    assert len(made) == 2
