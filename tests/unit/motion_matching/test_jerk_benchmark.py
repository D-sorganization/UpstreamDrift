"""Synthetic known-truth smoothing benchmark with a frozen baseline (#18309)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.shared.python.contracts import PreconditionError
from src.shared.python.motion_matching.diagnostics import jerk_benchmark as bench

pytestmark = pytest.mark.unit

HEAD = bench.MARKERS.index("club_head")


def _truth_estimator(truth: np.ndarray) -> bench.Estimator:
    return lambda points, rate_hz, impact_index: truth.copy()


def test_truth_peaks_at_impact_then_loses_speed() -> None:
    truth, impact = bench.synthetic_swing()
    speed = np.linalg.norm(np.diff(truth[:, HEAD], axis=0), axis=1) * bench.RATE_HZ
    assert int(np.argmax(speed)) == impact - 1
    assert 35.0 < speed[impact - 1] < 55.0
    assert speed[impact + 1] < 0.8 * speed[impact - 1]


def test_each_fault_is_injected() -> None:
    truth, impact = bench.synthetic_swing()
    cases = {c.name: c for c in bench.cases()}
    assert set(cases) == {
        "clean",
        "noise",
        "swaps",
        "dropouts",
        *(f"impact{e:+d}" for e in (-2, -1, 1, 2)),
    }
    np.testing.assert_array_equal(cases["clean"].points, truth)
    assert 0.002 < np.nanstd(cases["noise"].points - truth) < 0.02
    assert np.nanmax(np.abs(cases["swaps"].points - truth)) > 0.05
    assert np.isnan(cases["dropouts"].points).any()
    assert cases["impact+2"].impact_index == impact + 2
    assert all(c.held_out.any() for c in cases.values() if c.name != "clean")


def test_perfect_estimator_passes_the_gates() -> None:
    truth, impact = bench.synthetic_swing()
    for case in bench.cases():
        m = bench.score(_truth_estimator(truth), case)
        assert m["speed_loss"] == pytest.approx(0.0)
        assert m["impact_shift"] == 0
        assert m["held_out_rmse_m"] == pytest.approx(0.0)
        assert bench.passes_gates(m), impact


def test_smeared_impact_fails_the_gates() -> None:
    truth, _ = bench.synthetic_swing()

    def boxcar(points: np.ndarray, rate_hz: float, impact_index: int) -> np.ndarray:
        padded = np.pad(truth, ((7, 7), (0, 0), (0, 0)), mode="reflect")
        windows = np.lib.stride_tricks.sliding_window_view(padded, 15, axis=0)
        return windows.mean(axis=-1)

    metrics = bench.score(boxcar, bench.cases()[0])
    assert metrics["speed_loss"] > 0.01
    assert not bench.passes_gates(metrics)


def test_benchmark_is_deterministic_and_matches_the_frozen_baseline() -> None:
    first = bench.run_benchmark()
    assert first == bench.run_benchmark()
    frozen = json.loads(bench.FROZEN_BASELINE.read_text(encoding="utf-8"))
    assert first.keys() == frozen.keys()
    for name, metrics in frozen.items():
        assert first[name] == pytest.approx(metrics, rel=1e-6, abs=1e-9), name


def test_cli_writes_the_report(tmp_path) -> None:
    out = tmp_path / "report.json"
    assert bench.main(["--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report["clean"]) >= {"speed_loss", "impact_shift", "sal", "gates_pass"}


def test_estimator_must_return_finite_points_of_the_same_shape() -> None:
    with pytest.raises(PreconditionError):
        bench.score(lambda p, r, i: p[:-1], bench.cases()[0])


def test_public_cli_entry_point_is_documented() -> None:
    """The code-quality gate requires public functions to carry a docstring."""
    assert (bench.main.__doc__ or "").strip()
