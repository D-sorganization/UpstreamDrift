"""``shooting_fit`` leaves the architecture-budget waiver (#16441).

The 2027-01-01 waiver for ``pipeline/dynamics.py::shooting_fit`` (#10591) was
the earliest-expiring exception. The ILC loop is split into small helpers so
the function meets the 100-line budget without changing its behaviour; the
characterization test below pins one full refit iteration.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from scripts.ci import check_architecture_budget as budget
from src.shared.python.motion_matching.pipeline import dynamics
from src.shared.python.motion_matching.pipeline.constants import SHOOTING_LOCKED

_REPO_ROOT = Path(__file__).resolve().parents[4]
_CONFIG = _REPO_ROOT / "scripts" / "config" / "architecture_budget.json"
_REL = "src/shared/python/motion_matching/pipeline/dynamics.py"


def _config() -> dict[str, Any]:
    return json.loads(_CONFIG.read_text(encoding="utf-8"))


@pytest.mark.unit
def test_shooting_fit_meets_the_function_line_budget() -> None:
    config = _config()
    findings = budget.analyze_python_file(
        _REPO_ROOT / _REL,
        max_function_lines=int(config["max_function_lines"]),
        max_parameters=int(config["max_parameters"]),
    )
    assert [f for f in findings if f.symbol.startswith("shooting_fit")] == []


@pytest.mark.unit
def test_shooting_fit_waiver_row_is_removed() -> None:
    rows = [
        row
        for row in _config()["exceptions"]
        if row.get("path") == _REL and row.get("symbol") == "shooting_fit"
    ]
    assert rows == []


@pytest.mark.unit
def test_root_error_m_is_the_pelvis_translation_distance() -> None:
    sim_q = np.array([[3.0, 4.0, 0.0, 9.0], [0.0, 0.0, 2.0, 9.0]])
    q_ref = np.zeros_like(sim_q)
    np.testing.assert_allclose(dynamics._root_error_m(sim_q, q_ref), [5.0, 2.0])


@pytest.mark.unit
def test_root_error_at_returns_none_past_the_end() -> None:
    err = np.arange(10, dtype=float)
    assert dynamics._root_error_at(err, rate_hz=5.0, time_s=1.4) == 7.0
    assert dynamics._root_error_at(err, rate_hz=360.0, time_s=1.4) is None


@pytest.mark.unit
def test_next_pelvis_command_weights_yaw_and_applies_gain() -> None:
    n = len(SHOOTING_LOCKED)
    command = np.zeros((2, n))
    drift = np.ones((2, n))
    config = dynamics.ShootingFitConfig(iterations=1, gain=0.5, root_yaw_weight=0.2)

    out = dynamics._next_pelvis_command(command, drift, config)

    expected = np.full((2, n), -0.5)
    expected[:, SHOOTING_LOCKED.index("HipInputZ")] = -0.1
    np.testing.assert_allclose(out, expected)
    np.testing.assert_allclose(drift, 1.0)  # input is not mutated


@pytest.mark.unit
def test_next_pelvis_command_rejects_a_shape_mismatch() -> None:
    config = dynamics.ShootingFitConfig(iterations=1)
    with pytest.raises((ValueError, TypeError)):
        dynamics._next_pelvis_command(np.zeros((2, 5)), np.zeros((3, 5)), config)


@pytest.mark.unit
def test_shooting_fit_refit_iteration_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One ILC refit: drift is fed back into the pinned pelvis command."""
    from src.shared.python.motion_matching import full_body_forward_dynamics

    frames, n_q = 4, 8
    q = np.zeros((frames, n_q))
    sim_q = q.copy()
    sim_q[:, 0] = 0.02  # replay drifts 20 mm along TranslationInputX
    lane = SimpleNamespace(
        points=np.zeros((frames, 2, 3)),
        valid=np.ones((frames, 2), dtype=bool),
        times=np.arange(frames) / 360.0,
        rate_hz=360.0,
        ground=None,
        bounds=None,
        labels=("WaistLeft", "Other"),
    )
    solved: list[dict[str, Any]] = []

    def solve_trajectory(*args: Any, **kwargs: Any) -> tuple[np.ndarray, None]:
        solved.append(kwargs)
        return q + 1.0, None

    kin = SimpleNamespace(
        coordinate_order=(*SHOOTING_LOCKED, "q5", "q6", "q7"),
        solve_trajectory=solve_trajectory,
    )
    record = SimpleNamespace(time_s=lane.times, weight_fraction=np.full(frames, 0.9))
    monkeypatch.setattr(dynamics, "replay", lambda *a, **k: (record, sim_q))
    monkeypatch.setattr(
        dynamics, "marker_errors", lambda *a: np.full((frames, 2), 0.01)
    )
    monkeypatch.setattr(dynamics, "smooth_lane", lambda q_fit, *a, **k: q_fit)
    monkeypatch.setattr(dynamics, "planted_stance", lambda _lane: {})
    monkeypatch.setattr(dynamics, "lane_axis_targets", lambda _lane: None)
    monkeypatch.setattr(dynamics, "lane_split_weights", lambda _lane: None)
    zmp = {"outside_m": np.zeros(frames), "unloaded": np.zeros(frames, dtype=bool)}
    monkeypatch.setattr(
        full_body_forward_dynamics, "reference_zmp", lambda *a, **k: zmp
    )

    best_q, _, report = dynamics.shooting_fit(
        lane,
        kin,
        object(),
        q,
        q,
        logging.getLogger("test"),
        dynamics.ShootingFitConfig(iterations=1, gain=0.5),
    )

    assert len(solved) == 1
    locked = solved[0]["locked_per_frame"]
    assert len(locked) == frames
    assert locked[0]["TranslationInputX"] == pytest.approx(-0.01)
    assert locked[0]["HipInputZ"] == pytest.approx(0.0)
    assert solved[0]["prior_trajectory"] is q
    assert best_q is q  # equal RMS keeps the first (strictly-better rule)
    rows = report["iterations"]
    assert [r["iteration"] for r in rows] == [0, 1]
    assert rows[0]["pelvis_command_offset_max_m"] == pytest.approx(0.0)
    assert rows[1]["pelvis_command_offset_max_m"] == pytest.approx(0.01)
    assert rows[1]["reference_change_max_rad"] == pytest.approx(1.0)
    assert rows[0]["root_error_max_m"] == pytest.approx(0.02)
    assert rows[0]["root_error_1_4s_m"] is None
    assert report["locked"] == list(SHOOTING_LOCKED)
    assert report["relaxation"] == 0.5
    assert report["best_iteration"] == 0
    assert list(rows[0])[:9] == [
        "iteration",
        "replay_marker_rms_m",
        "replay_segment_rms_m",
        "root_error_max_m",
        "root_error_1_4s_m",
        "weight_fraction_min",
        "reference_marker_rms_m",
        "reference_change_max_rad",
        "pelvis_command_offset_max_m",
    ]
