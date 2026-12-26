"""Analytic work fixtures for total applied joint torque (#15493)."""

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import ArrayLike

from scripts.audit_optimization_work import audit_joint_work

pytestmark = pytest.mark.unit


def test_braking_does_not_hide_positive_work() -> None:
    result = audit_joint_work([0, 2], [[2, -2], [-2, 2]], [[1, 1], [1, 1]])
    np.testing.assert_allclose(result.signed_work_j, [0, 0])
    np.testing.assert_allclose(result.positive_work_j, [1, 1])
    np.testing.assert_allclose(result.negative_work_j, [-1, -1])
    assert result.total_positive_work_j == pytest.approx(2)


def test_nonuniform_time_and_unequal_crossing() -> None:
    result = audit_joint_work([0, 4, 5], [[3], [-1], [-1]], [[1], [1], [1]])
    np.testing.assert_allclose(result.signed_work_j, [3])
    np.testing.assert_allclose(result.positive_work_j, [4.5])
    np.testing.assert_allclose(result.negative_work_j, [-1.5])


def test_velocity_sign_and_total_applied_torque() -> None:
    # Feedforward is zero; all applied power here could come from feedback.
    result = audit_joint_work([0, 2], [[3, 4], [3, 4]], [[2, -1], [2, -1]])
    np.testing.assert_allclose(result.signed_work_j, [12, -8])
    np.testing.assert_allclose(result.positive_work_j, [12, 0])
    np.testing.assert_allclose(result.negative_work_j, [0, -8])


def test_zero_power_and_zero_endpoint() -> None:
    result = audit_joint_work([0, 1, 2], [[0, 0], [2, 0], [0, 0]], np.ones((3, 2)))
    np.testing.assert_allclose(result.positive_work_j, [2, 0])
    np.testing.assert_allclose(result.negative_work_j, [0, 0])


@pytest.mark.parametrize(
    ("time", "torque", "velocity"),
    [
        ([0], [[1]], [[1]]),
        ([0, 0], [[1], [1]], [[1], [1]]),
        ([1, 0], [[1], [1]], [[1], [1]]),
        ([0, np.inf], [[1], [1]], [[1], [1]]),
        ([[0, 1]], [[1], [1]], [[1], [1]]),
        ([0, 1], [1, 1], [[1], [1]]),
        ([0, 1], [[1], [1]], [[1, 1], [1, 1]]),
        ([0, 1], [[], []], [[], []]),
        ([0, 1], [[np.nan], [1]], [[1], [1]]),
        ([0, 1], [[1], [1]], [[1], [np.inf]]),
    ],
)
def test_rejects_invalid_inputs(
    time: ArrayLike, torque: ArrayLike, velocity: ArrayLike
) -> None:
    with pytest.raises(ValueError):
        audit_joint_work(time, torque, velocity)


def test_rejects_overflow_in_derived_power() -> None:
    with pytest.raises(ValueError, match="finite"):
        audit_joint_work([0, 1], [[1e308], [1e308]], [[2], [2]])


def test_work_is_additive_after_linear_power_refinement() -> None:
    coarse = audit_joint_work([0, 3], [[4], [-2]], [[1], [1]])
    fine = audit_joint_work([0, 1, 2, 3], [[4], [2], [0], [-2]], np.ones((4, 1)))
    np.testing.assert_allclose(coarse.positive_work_j, fine.positive_work_j)
    np.testing.assert_allclose(coarse.negative_work_j, fine.negative_work_j)
    np.testing.assert_allclose(
        fine.signed_work_j, fine.positive_work_j + fine.negative_work_j
    )


def test_rejects_overflow_in_work() -> None:
    with pytest.raises(ValueError, match="finite"):
        audit_joint_work([0, 1e308], [[4], [4]], [[1], [1]])


def test_cli_uses_applied_torque_and_rollout_velocity(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts import audit_optimization_work as cli

    def load(path: Path) -> SimpleNamespace:
        assert path == Path("example-bundle")
        return SimpleNamespace(
            solution_id="example",
            joint_order=("wrist",),
            arrays={
                "time": [0, 2],
                "tau_applied": [[3], [3]],
                "qd_rollout": [[2], [2]],
                "tau_cmd": [[0], [0]],
                "tau_ff_ref": [[0], [0]],
            },
        )

    monkeypatch.setattr(cli, "load_solution_bundle", load)
    monkeypatch.setattr("sys.argv", ["audit", "example-bundle"])
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["solution_id"] == "example"
    assert report["joint_order"] == ["wrist"]
    assert report["positive_work_j"] == [12]
    assert report["total_positive_work_j"] == 12
    assert report["qualification"] == "sampled_work_only"


def test_negative_work_never_positive_under_cancellation_rounding() -> None:
    # signed - positive used to round to +0.125 J for this history.
    result = audit_joint_work([0, 1, 2], [[1e15], [-1.0], [1e15]], np.ones((3, 1)))
    assert np.all(result.positive_work_j >= 0)
    assert np.all(result.negative_work_j <= 0)
    np.testing.assert_allclose(
        result.signed_work_j,
        result.positive_work_j + result.negative_work_j,
        rtol=1e-12,
    )


def test_cli_invalid_bundle_exits_2_without_stdout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts import audit_optimization_work as cli

    def load(path: Path) -> None:
        raise ValueError("bad bundle")

    monkeypatch.setattr(cli, "load_solution_bundle", load)
    monkeypatch.setattr("sys.argv", ["audit", "bad-bundle"])
    with pytest.raises(SystemExit) as excinfo:
        cli.main()
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "bad bundle" in captured.err


@pytest.mark.parametrize(
    "error",
    [zipfile.BadZipFile("not a zip file"), EOFError("truncated npz member")],
)
def test_cli_corrupt_npz_errors_exit_2_without_stdout(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
) -> None:
    from scripts import audit_optimization_work as cli

    def load(path: Path) -> None:
        raise error

    monkeypatch.setattr(cli, "load_solution_bundle", load)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["bad-bundle"])
    assert excinfo.value.code == 2
    assert capsys.readouterr().out == ""


def test_cli_roundtrips_through_real_solution_bundle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts import audit_optimization_work as cli
    from src.shared.python.optimization.solution_bundle import (
        SolutionBundle,
        save_solution_bundle,
    )

    zeros = np.zeros((2, 1))
    bundle = SolutionBundle(
        solution_id="work-audit-roundtrip",
        parent_id=None,
        git_sha="a" * 40,
        model_hash="m" * 64,
        asset_hashes={},
        frame="world_z_up",
        joint_order=("wrist",),
        control={},
        integrator={},
        environment={},
        optimizer_seed=1,
        impact_event={"t": 1.0, "q": [0.0], "qd": [0.0]},
        flight_metrics={},
        feasibility_margins={},
        assumptions=(),
        arrays={
            "time": np.array([0.0, 2.0]),
            "q_ref": zeros.copy(),
            "qd_ref": zeros.copy(),
            "tau_ff_ref": zeros.copy(),
            "q_rollout": zeros.copy(),
            "qd_rollout": np.full((2, 1), 2.0),
            "tau_cmd": zeros.copy(),
            "tau_applied": np.full((2, 1), 3.0),
            "knots": np.array([0.0, 2.0]),
            "delta_tau_coeffs": np.zeros((1, 1)),
            "q0": np.zeros(1),
            "qd0": np.zeros(1),
            "controller_state0": np.zeros(0),
            "kp": np.ones(1),
            "kd": np.ones(1),
        },
    )
    target = save_solution_bundle(bundle, tmp_path / "bundle")
    assert cli.main([str(target)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["solution_id"] == "work-audit-roundtrip"
    assert report["positive_work_j"] == [12.0]
    assert report["signed_work_j"] == [12.0]
