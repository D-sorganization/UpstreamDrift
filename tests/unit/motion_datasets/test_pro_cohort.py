"""Synthetic normalized MultiSenseGolf rows, no participant data."""

import json
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_datasets.cli import main

pytestmark = pytest.mark.unit


def trial(
    key: str, speed: float, golfer: str = "P17", **changes: Any
) -> dict[str, Any]:
    return {
        "golfer": golfer,
        "trial_id": key,
        "events_s": [0, 0.1, 0.2, 0.3],
        "time_s": [0, 0.1, 0.2, 0.3],
        "wrists_rad": [[0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.4, 0.5]],
        "club_speed": speed,
        "ball_speed": 60,
        "launch_angle": 13,
        "launch_direction": -2,
        **changes,
    }


def run(root: Path, rows: list[dict[str, Any]], expected: int = 0) -> Path:
    source = root / "rows.json"
    source.write_text(json.dumps(rows), encoding="utf-8")
    dest = root / "receipt.json"
    assert (
        main(
            [
                "cohort",
                str(source),
                str(dest),
                "--max-gap-s",
                "0.11",
                "--max-wrist-rate",
                "5",
            ]
        )
        == expected
    )
    return dest


def test_screen_and_persist(tmp_path: Path) -> None:
    rows = [
        trial("a", 41, events_s=[0, 0.1, 0.2, 0.31]),
        trial("b", 42, ball_speed=None),
        trial("c", 43, wrists_rad=[[0, 0]] * 3 + [[0, 1]]),
        trial("d", 44, time_s=[0, 0.05, 0.2, 0.3]),
        trial("e", 45, launch_angle=float("inf")),
        trial("f", 46, wrists_rad=[[0, float("nan")]] * 4),
        trial("g", 47),
    ]
    receipt = json.loads(run(tmp_path, rows).read_text(encoding="utf-8"))
    assert receipt["selected"] == {"P17": "g"}
    assert receipt["rejected"]["P17"] == {
        "a": ["window"],
        "b": ["launch"],
        "c": ["wrists"],
        "d": ["window"],
        "e": ["launch"],
        "f": ["wrists"],
    }


def test_rank_and_break_ties(tmp_path: Path) -> None:
    rows = [
        trial("z", 30),
        trial("b", 39),
        trial("a", 41),
        trial("c", 55),
        trial("x", 10, wrists_rad=[]),
        trial("z", 52, "P18"),
    ]
    first = run(tmp_path, rows).read_bytes()
    assert first == run(tmp_path, rows[::-1]).read_bytes()
    result = json.loads(first)
    assert result["selected"] == {"P17": "a", "P18": "z"}
    assert result["ranked"]["P17"] == ["a", "b", "z", "c"]
    assert result["median_club_speed"]["P17"] == 40


def test_separate_coverage(tmp_path: Path) -> None:
    rows = [
        trial("a", 41, body="pass", overlay="fail"),
        trial("b", 42, body="pass", overlay="pass"),
        trial("c", 43, "P18", body="fail", overlay="fail"),
        trial("d", 44, "P19"),
    ]
    receipt = json.loads(run(tmp_path, rows).read_bytes())
    assert receipt["coverage"] == {
        "body_golfers": 1,
        "target_golfers": 8,
        "overlay_eligible_trials": 1,
        "completed_trials": 3,
        "target_trials": 833,
    }


def test_duplicate_cannot_replace_receipt(tmp_path: Path) -> None:
    row = trial("a", 40)
    original = run(tmp_path, [row]).read_bytes()
    assert run(tmp_path, [row, row], expected=1).read_bytes() == original


def test_decimal_tie_uses_trial_id(tmp_path: Path) -> None:
    result = json.loads(
        run(tmp_path, [trial("a", 39.1), trial("z", 39.2)]).read_bytes()
    )
    assert result["selected"] == {"P17": "a"}
