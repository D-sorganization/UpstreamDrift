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
        "depth_noise",
        "slow_drift",
        "rate-5%",
        "rate+5%",
        *(f"impact{e:+d}" for e in (-2, -1, 1, 2)),
    }
    np.testing.assert_array_equal(cases["clean"].points, truth)
    assert 0.002 < np.nanstd(cases["noise"].points - truth) < 0.02
    assert np.nanmax(np.abs(cases["swaps"].points - truth)) > 0.05
    assert np.isnan(cases["dropouts"].points).any()
    assert cases["impact+2"].impact_index == impact + 2
    assert all(c.held_out.any() for c in cases.values() if c.name != "clean")


def test_perfect_estimator_passes_the_gates() -> None:
    truth, _ = bench.synthetic_swing()
    for case in bench.cases():
        m = bench.score(_truth_estimator(truth), case)
        assert m["impact_shift"] == 0
        assert m["held_out_rmse_m"] == pytest.approx(0.0)
        # Perfect positions on a wrong time base still give wrong speeds.
        assert bench.passes_gates(m) == (case.rate_hz == bench.RATE_HZ), case.name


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


def _case(name: str) -> bench.Case:
    return next(c for c in bench.cases() if c.name == name)


def _truth_metrics() -> dict[str, float]:
    truth, _ = bench.synthetic_swing()
    return bench.score(_truth_estimator(truth), _case("clean"))


def test_depth_noise_is_correlated_and_only_in_depth() -> None:
    case = _case("depth_noise")
    extra = (case.points - _case("noise").points)[~case.held_out]
    np.testing.assert_allclose(extra[:, :, [0, 2]], 0.0, atol=1e-12)
    depth = extra[:, 0, bench.DEPTH]
    assert 0.005 < depth.std() < 0.03
    assert np.corrcoef(depth[:-1], depth[1:])[0, 1] > 0.7


def test_slow_drift_is_common_to_all_markers_and_slow() -> None:
    case = _case("slow_drift")
    drift = (case.points - _case("noise").points)[~case.held_out]
    np.testing.assert_allclose(drift, drift[:, :1].repeat(drift.shape[1], axis=1))
    assert 0.02 < np.abs(drift).max() < 0.1
    assert np.abs(np.diff(drift, axis=0)).max() < 0.005  # gaps skip samples


def test_rate_error_is_told_to_the_estimator_and_changes_only_the_rate() -> None:
    seen = []

    def spy(points: np.ndarray, rate_hz: float, impact_index: int) -> np.ndarray:
        seen.append(rate_hz)
        return bench.synthetic_swing()[0]

    metrics = [bench.score(spy, _case(n)) for n in ("rate-5%", "rate+5%")]
    assert seen == pytest.approx([0.95 * bench.RATE_HZ, 1.05 * bench.RATE_HZ])
    assert [m["speed_loss"] for m in metrics] == pytest.approx([0.05, -0.05])
    np.testing.assert_array_equal(_case("rate-5%").points, _case("noise").points)


def test_truth_ground_reaction_is_one_smooth_plausible_hump() -> None:
    truth, impact = bench.synthetic_swing()
    height = truth[:, bench.MARKERS.index("body_com"), 2]
    assert int(np.argmin(height)) == impact  # lowest, so pushing hardest
    metrics = _truth_metrics()
    assert 0.5 < metrics["grf_vertical_min_bw"] < 1.0
    assert 1.1 < metrics["grf_vertical_max_bw"] < 2.0
    assert metrics["grf_oscillations"] == 1
    assert metrics["jerk_ratio"] == pytest.approx(1.0)


def test_force_gates_are_reachable_and_catch_what_no_smoother_can_repair() -> None:
    """True club, body from a smooth polynomial fit that distrusts depth."""
    com = bench.MARKERS.index("body_com")

    def fit(points: np.ndarray, rate_hz: float, impact_index: int) -> np.ndarray:
        out, _ = bench.synthetic_swing()
        x = np.linspace(-1.0, 1.0, len(points))
        known = np.isfinite(points[:, com, 0])
        for axis, degree in ((0, 6), (bench.DEPTH, 1), (2, 6)):
            series = points[known, com, axis]
            poly = np.polynomial.Chebyshev.fit(x[known], series, degree)
            out[:, com, axis] = poly(x)
        return out

    failed = [n for n, m in bench.run_benchmark(fit).items() if not m["gates_pass"]]
    assert failed == list(bench.CATCH_ONLY)


def test_frame_to_frame_body_jitter_fails_force_oscillation_and_jerk() -> None:
    truth, impact = bench.synthetic_swing()
    shaken = truth.copy()
    shaken[::2, bench.MARKERS.index("body_com"), 2] += 0.002
    metrics = bench.score(_truth_estimator(shaken), _case("clean"))
    assert metrics["speed_loss"] == pytest.approx(0.0)
    assert metrics["impact_shift"] == 0
    assert metrics["grf_vertical_min_bw"] < 0.0
    assert metrics["grf_oscillations"] > bench.MAX_GRF_OSCILLATIONS
    assert metrics["jerk_ratio"] > bench.MAX_JERK_RATIO
    assert not bench.passes_gates(metrics)


def test_locked_thresholds() -> None:
    """Declared before any fix is tested; changing one is a reviewed decision."""
    assert (
        bench.MAX_SPEED_LOSS,
        bench.MAX_IMPACT_SHIFT,
        bench.MAX_GRF_VERTICAL_BW,
        bench.MAX_FRICTION,
        bench.MAX_GRF_ERROR_BW,
        bench.OSCILLATION_PROMINENCE_BW,
        bench.MAX_GRF_OSCILLATIONS,
        bench.MAX_JERK_RATIO,
    ) == (0.01, 1, 3.0, 1.2, 0.05, 0.05, 3, 1.5)


@pytest.mark.parametrize(
    ("metric", "bad"),
    [
        ("speed_loss", 0.01),
        ("speed_loss", -0.01),
        ("impact_shift", 2),
        ("grf_vertical_min_bw", -0.001),
        ("grf_vertical_max_bw", 3.001),
        ("grf_friction_excess_bw", 0.001),
        ("grf_error_bw", 0.051),
        ("grf_oscillations", 4),
        ("jerk_ratio", 1.501),
        *((m, float("nan")) for m in ("speed_loss", "grf_error_bw", "jerk_ratio")),
    ],
)
def test_each_gate_fails_alone_and_ignores_a_forged_verdict(metric, bad) -> None:
    good = _truth_metrics()
    assert bench.passes_gates(good)
    assert not bench.passes_gates({**good, metric: bad, "gates_pass": True})


def test_horizontal_force_without_vertical_load_breaks_the_friction_limit() -> None:
    truth, _ = bench.synthetic_swing()
    t = np.arange(len(truth)) / bench.RATE_HZ
    falling = truth.copy()
    com = bench.MARKERS.index("body_com")
    falling[:, com, 2] = -0.5 * 9.80665 * t**2
    falling[:, com, 0] = 0.5 * 0.9 * 9.80665 * t**2
    metrics = bench.score(_truth_estimator(falling), _case("clean"))
    assert metrics["grf_friction_excess_bw"] == pytest.approx(0.9, abs=1e-6)


@pytest.mark.parametrize("rate", [True, 0.0, -240.0, float("nan"), float("inf"), "240"])
def test_case_rejects_an_invalid_rate(rate) -> None:
    clean = _case("clean")
    with pytest.raises(PreconditionError):
        bench.Case("bad", clean.points, clean.impact_index, clean.held_out, rate)
