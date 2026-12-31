"""Numerical and sampling contracts for the serial M1 benchmark."""

import math

import numpy as np
import pytest

from src.engines.pendulum_models.python.double_pendulum_model import (
    DoublePendulumParameters,
    DoublePendulumState,
)
from src.engines.pendulum_models.python.double_pendulum_model.m1.benchmark import (
    benchmark,
    distribution,
)
from src.engines.pendulum_models.python.double_pendulum_model.m1.matched import (
    MatchedModel,
)
from src.engines.pendulum_models.python.double_pendulum_model.m1.workload import (
    M1,
    gradient,
    motion,
    rollout,
)

pytestmark = pytest.mark.unit


def test_same_swing_and_gradient() -> None:
    p = DoublePendulumParameters.default()
    engine, mj = M1(p), MatchedModel(p)
    path = rollout(engine, 48)
    assert path.shape == (49, 4)
    assert np.ptp(path[:, 0]) > 0.1
    np.testing.assert_allclose(path, rollout(mj, 48), rtol=1e-9, atol=1e-10)
    sensitivity = gradient(engine, 48)
    assert sensitivity.shape == (2,)
    assert np.all(np.abs(sensitivity) > 1e-4)
    np.testing.assert_allclose(sensitivity, gradient(mj, 48), rtol=1e-6, atol=1e-8)


@pytest.mark.requires_pinocchio
def test_optional_pinocchio_partials_and_integrated_gradient() -> None:
    pytest.importorskip("pinocchio")
    from src.engines.pendulum_models.python.double_pendulum_model.m1.pin_reference import (
        PinModel,
    )
    from src.engines.pendulum_models.python.double_pendulum_model.m1.workload import (
        analytic_gradient,
    )

    p = DoublePendulumParameters.default()
    pin, engine = PinModel(p), M1(p)
    hub = motion(0.23)
    inputs = np.array([0.7, -1.5, -2.2, 1.0, 4.3, -1.2])

    def acceleration(x: np.ndarray) -> np.ndarray:
        return np.array(
            engine.acceleration(DoublePendulumState(*x[:4]), hub, (x[4], x[5]))
        )

    acc, jac, gain = pin.linearized(
        DoublePendulumState(*inputs[:4]), hub, (inputs[4], inputs[5])
    )
    np.testing.assert_allclose(acc, acceleration(inputs), rtol=1e-10, atol=1e-10)
    columns = [
        (acceleration(inputs + d) - acceleration(inputs - d)) / (2e-5)
        for d in np.eye(6) * 1e-5
    ]
    np.testing.assert_allclose(
        np.hstack((jac, gain)), np.column_stack(columns), rtol=1e-7, atol=1e-8
    )
    np.testing.assert_allclose(
        rollout(pin, 48), rollout(engine, 48), rtol=1e-9, atol=1e-10
    )
    np.testing.assert_allclose(
        analytic_gradient(pin, 48), gradient(engine, 48), rtol=1e-6, atol=1e-8
    )


def test_distribution_and_invalid_settings() -> None:
    stats = distribution([1, 2, 10, 20, 100])
    assert stats["median_ms"] == 10
    assert stats["p99_ms"] == pytest.approx(96.8)
    for invalid in ([], [1, math.nan], [-1, 2]):
        with pytest.raises(ValueError):
            distribution(invalid)
    for bad in (0, -2, True):
        with pytest.raises(ValueError):
            benchmark(repeats=bad)
    with pytest.raises(ValueError):
        rollout(M1(DoublePendulumParameters.default()), 0)


def test_smoke_measures_warmup_setup_and_both_operations() -> None:
    report = benchmark(repeats=2, runs=2, steps=64)
    assert report["inertia_status"] == "inertia unqualified"
    assert set(report["engines"]) == {"m1", "mujoco"}
    for row in report["engines"].values():
        assert len(row["setup_ms"]) == len(row["compile_ms"]) == 2
        assert len(row["warmup_ms"]) == 2
        assert row["max_angle_error_rad"] < 1e-5
        assert row["max_rate_error_rad_s"] < 1e-4
        for operation in ("swing", "gradient"):
            stats = row[operation]
            assert len(stats["samples_ms"]) == 2
            assert all(len(batch) == 2 for batch in stats["samples_ms"])
            assert stats["p99_ms"] >= stats["median_ms"] > 0
    with pytest.raises(ValueError, match="accuracy"):
        benchmark(repeats=1, runs=1, steps=2)


def test_published_timings_are_recomputable() -> None:
    from hashlib import sha256
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[5]
    record = json.loads(
        (root / "docs/development/m1_benchmark.json").read_text(encoding="utf-8")
    )
    export = root / "tests/shared_contracts/fixtures/m1_synthetic.json"
    assert (
        record["export_sha256"]
        == sha256(export.read_text(encoding="utf-8").encode()).hexdigest()
    )
    settings = record["workload"]
    assert settings["runs"] * settings["repeats"] >= 100
    assert set(record["engines"]) == {"m1", "mujoco", "pinocchio"}
    expected = record["engines"]["mujoco"]["gradient_rad_per_nm"]
    for row in record["engines"].values():
        assert row["max_angle_error_rad"] <= settings["max_angle_rad"]
        assert row["max_rate_error_rad_s"] <= settings["max_rate_rad_s"]
        np.testing.assert_allclose(
            row["gradient_rad_per_nm"],
            expected,
            rtol=0,
            atol=settings["gradient_tolerance_rad_per_nm"],
        )
        for op in ("swing", "gradient"):
            data = row[op]
            values = np.array(data["samples_ms"])
            assert values.shape == (settings["runs"], settings["repeats"])
            assert np.all(np.isfinite(values)) and np.all(values > 0)
            np.testing.assert_allclose(
                [data["median_ms"], data["p99_ms"]], np.quantile(values, [0.5, 0.99])
            )
            for run, summary in zip(values, data["by_run"], strict=True):
                assert summary == pytest.approx(distribution(run.tolist()))
