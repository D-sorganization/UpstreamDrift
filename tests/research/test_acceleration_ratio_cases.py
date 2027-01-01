"""Closed-form checks for the six fixed-state examples (#18158)."""

from __future__ import annotations

import json
from math import hypot, sqrt

import pytest

from scripts.research.acceleration_ratio_cases import cases

pytestmark = pytest.mark.unit


def test_normalized_disk_and_unweighted_accelerations() -> None:
    rows = cases()
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows
    commands: dict[str, list[float]] = {
        "example": [-0.5, 0.5],
        "light": [-0.125, 0.125],
        "limit": [-1, 0],
        "idle": [0, 0],
        "unavailable": [0, 0],
        "weighted": [-0.5, 0.5],
    }
    assert [row["id"] for row in rows] == list(commands)
    for row in rows:
        name = row["id"]
        assert row["drift"] == [2, 0.5] and row["gain"] == [1, 0.5]
        assert row["weights"] == ([1, 3] if name == "weighted" else [1, 1])
        assert row["radius"] == (0 if name == "unavailable" else 1)
        assert row["command"] == commands[name]
        x, y = commands[name]
        assert hypot(x, y) <= row["radius"]
        assert row["effect"] == [x, y / 2]
        assert row["total"] == [2 + x, 0.5 + y / 2]
        assert 0 <= row["r"] <= row["c"]
        if row["dir"] is not None:
            assert row["dir"] >= row["dcr"]


def test_used_input_changes_the_ratio_gap_at_fixed_capacity() -> None:
    example, light, limit, idle, _, _ = cases()
    for row in (example, light, limit, idle):
        assert row["d"] == pytest.approx(sqrt(17) / 2)
        assert row["c"] == 1
        assert row["dcr"] == pytest.approx(sqrt(17) / 2)
        assert row["zero_capacity"] is False
    assert example["r"] == pytest.approx(sqrt(5) / 4)
    assert example["dir"] == pytest.approx(2 * sqrt(17 / 5))
    assert light["r"] == pytest.approx(sqrt(5) / 16)
    assert light["dir"] == pytest.approx(4 * example["dir"])
    assert limit["r"] == limit["c"]
    assert limit["dir"] == limit["dcr"]


def test_weighting_changes_the_maximizing_axis() -> None:
    weighted = cases()[-1]
    assert weighted["d"] == 2.5
    assert weighted["c"] == 1.5
    assert weighted["r"] == pytest.approx(sqrt(13) / 4)
    assert weighted["dcr"] == pytest.approx(5 / 3)
    assert weighted["dir"] == pytest.approx(10 / sqrt(13))


def test_zero_input_and_zero_capacity_are_distinct() -> None:
    for row in cases():
        assert row["zero_capacity"] is (row["id"] == "unavailable")
        assert row["zero_input"] is (row["id"] in ("idle", "unavailable"))
        assert (row["dir"] is None) == row["zero_input"] == (row["r"] == 0)
        assert (row["dcr"] is None) == row["zero_capacity"] == (row["c"] == 0)
