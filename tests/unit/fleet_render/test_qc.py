"""Synthetic fleet-render geometry and quarantine contracts."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.fleet_render.qc import read_quarantine, write_receipt

pytestmark = pytest.mark.unit
TODAY = date(2026, 1, 1)
FRAME = {"ball_pos_m": [0, 0, 0], "shaft_deflection_m": 0}
BASE: dict[str, Any] = {
    "preset_id": "demo",
    "qc_profile": "small",
    "frame_count": 3,
    "keyframes": {"start": FRAME, "end": FRAME},
    "asset_locks": {"scene": "a" * 64},
    "dependency_locks": {"renderer": "b" * 64},
}
PROFILE = BASE | {
    "status": "canonical",
    "ball_tolerance_m": 0.01,
    "shaft_tolerance_m": 0.01,
}
OK = BASE | {"run_id": "one", "commit": "c" * 40, "qc_visual": True}
BAD = OK | {"frame_count": 4}
AGAIN = BAD | {"run_id": "two"}


def _night(root: Path, first: dict[str, Any], replay: dict[str, Any]) -> dict[str, Any]:
    return write_receipt(
        root, PROFILE, first, today=TODAY, scheduled=True, replay=replay
    )


def test_receipt_replacement_and_advisory(tmp_path: Path) -> None:
    write_receipt(tmp_path, PROFILE, BAD, today=TODAY)
    first = OK | {"qc_visual": False}
    result = write_receipt(tmp_path, PROFILE, first, today=TODAY)
    path = tmp_path / "demo.json"
    assert list(tmp_path.iterdir()) == [path]
    assert json.loads(path.read_text()) == result
    assert result["status"] == "pass" and result["qc_visual"] == "warn"
    assert result["profile"] == PROFILE and result["attempts"][0]["run_id"] == "one"


def test_prior_quarantine_requires_matching_receipt(tmp_path: Path) -> None:
    assert read_quarantine(tmp_path, "demo") is None
    prior = _night(tmp_path, BAD, AGAIN)
    assert read_quarantine(tmp_path, "demo") == "2026-01-08"
    for edit in (
        {"preset_id": "other"},
        {"schema_version": "old"},
        {"quarantine_until": "invalid"},
        {"quarantine_until": None},
    ):
        (tmp_path / "demo.json").write_text(json.dumps(prior | edit))
        with pytest.raises(ValueError):
            read_quarantine(tmp_path, "demo")


@pytest.mark.parametrize("delta", [0.01, 0.011])
def test_tolerances_at_each_keyframe(tmp_path: Path, delta: float) -> None:
    for field in ({"ball_pos_m": [0, 0, delta]}, {"shaft_deflection_m": -delta}):
        first = OK | {"keyframes": {"start": FRAME, "end": FRAME | field}}
        result = write_receipt(tmp_path, PROFILE, first, today=TODAY)
        assert result["failures"] == (["qc_geometry"] if delta > 0.01 else [])


@pytest.mark.parametrize("change", [BAD, {"keyframes": {"end": FRAME}}])
def test_blocking_geometry(tmp_path: Path, change: dict[str, Any]) -> None:
    result = write_receipt(tmp_path, PROFILE, OK | change, today=TODAY, scheduled=True)
    assert result["status"] == "fail" and result["failures"] == ["qc_geometry"]
    assert result["effective_status"] == "canonical"


@pytest.mark.parametrize("key", ["asset_locks", "dependency_locks"])
def test_drift_is_not_a_geometry_failure(tmp_path: Path, key: str) -> None:
    stale = BAD | {key: {"scene": "f" * 64}}
    result = _night(tmp_path, stale, stale | {"run_id": "two"})
    assert result["failures"] == ["stale_lock"] and result["status"] == "fail"
    assert result["quarantine_until"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"commit": "d" * 40},
        {"run_id": "one"},
        {"qc_profile": "other"},
        {"preset_id": "different"},
        {"frame_count": 3},
        {"asset_locks": {}},
    ],
)
def test_unconfirmed_failure(tmp_path: Path, change: dict[str, Any]) -> None:
    result = _night(tmp_path, BAD, AGAIN | change)
    assert result["effective_status"] == "canonical" and result["status"] == "fail"


def test_two_passes_and_nonmatching_failures(tmp_path: Path) -> None:
    replay = OK | {"run_id": "two"}
    assert _night(tmp_path, OK, replay)["status"] == "pass"
    result = _night(tmp_path, BAD, replay | {"keyframes": {}})
    assert result["status"] == "fail" and result["quarantine_until"] is None


def test_nightly_only_and_expiry_ratchet(tmp_path: Path) -> None:
    for scheduled in (False, True):
        result = write_receipt(
            tmp_path, PROFILE, BAD, today=TODAY, scheduled=scheduled, replay=AGAIN
        )
        assert result["effective_status"] == ("glitchy" if scheduled else "canonical")
    until = result["quarantine_until"]
    assert until == "2026-01-08"
    for day, first in [(2, BAD), (3, OK), (8, OK), (9, BAD)]:
        result = write_receipt(
            tmp_path,
            PROFILE,
            first,
            today=date(2026, 1, day),
            scheduled=True,
            replay=first | {"run_id": "two"},
            quarantine_until=until,
        )
        assert result["quarantine_until"] == until
        assert result["effective_status"] == "glitchy"
        assert result["expired"] == (day >= 8)
        assert ("quarantine_expired" in result["failures"]) == (day >= 8)


@pytest.mark.parametrize(
    "change",
    [
        {"frame_count": True},
        {"keyframes": {"end": FRAME | {"shaft_deflection_m": float("nan")}}},
        {"keyframes": {"end": FRAME | {"ball_pos_m": [1, 2, float("inf")]}}},
    ],
)
def test_invalid_values(tmp_path: Path, change: dict[str, Any]) -> None:
    for profile, first in ((PROFILE | change, OK), (PROFILE, OK | change)):
        with pytest.raises(ValueError):
            write_receipt(tmp_path, profile, first, today=TODAY)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "change",
    [
        {"ball_tolerance_m": -1},
        {"shaft_tolerance_m": float("inf")},
        {"preset_id": "../demo"},
        {"dependency_locks": {}},
        {"keyframes": {}},
    ],
)
def test_invalid_pins(tmp_path: Path, change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        write_receipt(tmp_path, PROFILE | change, OK, today=TODAY)
