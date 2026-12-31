"""A solve shared by the processes of a test run is made once and unchanged."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.grip_spec.types import GripSpec
from src.shared.python.model_appearance.hand_backends.skinned_human import (
    build_hand_visual,
)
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
        "other.npz",
        "pair.npz",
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


def _same(one: object, two: object) -> None:
    assert type(one) is type(two)
    if isinstance(one, np.ndarray):
        assert one.dtype == two.dtype and one.shape == two.shape
        assert one.tobytes() == two.tobytes()
    elif dataclasses.is_dataclass(one):
        for part in dataclasses.fields(one):
            _same(getattr(one, part.name), getattr(two, part.name))
    elif isinstance(one, dict):
        assert list(one) == list(two)
        for key, value in one.items():
            _same(value, two[key])
    else:
        assert one == two


def test_a_solved_hand_is_read_back_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_run_shared, "_DIRECTORY", [tmp_path])
    hand = build_hand_visual(GripSpec.legacy(), "trail", grip_radius_m=0.0114)
    solved = _run_shared.run_shared("hand", lambda: {"trail": hand})
    _same(solved, _run_shared.run_shared("hand", lambda: None))


def test_what_cannot_be_read_back_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_run_shared, "_DIRECTORY", [tmp_path])
    with pytest.raises(TypeError, match="cannot share a set"):
        _run_shared.run_shared("odd", lambda: {"a": {1, 2}})
    assert list(tmp_path.iterdir()) == []
