"""Characterization tests for the Pinocchio full-body fit CLI and candidate resume (#15029).

These pin the observable behaviour of ``main`` (argument parsing into the
horizon, weights and solver settings handed to ``load_inputs`` / ``run_fit``)
and of ``resume_from_candidate`` (candidate overlay plus tracking tail), so
that splitting them for the architecture budget cannot change what they do.
Neither path needs Crocoddyl: the solver entry points are replaced by fakes.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.pinocchio.python import full_body_fit as fbf
from src.engines.physics_engines.pinocchio.python import crocoddyl_action as action
from src.engines.physics_engines.pinocchio.python.crocoddyl_action import (
    TrackingOptions,
    TrackReference,
    TrackState,
)
from src.engines.physics_engines.pinocchio.python.crocoddyl_problem import (
    FitHorizon,
    FitWeights,
)
from src.shared.python.contracts import ContractViolationError

pytestmark = pytest.mark.unit


def _receipt() -> dict[str, Any]:
    return {
        "warm_start_ik": {},
        "solver": {},
        "metrics": {},
        "physical_audit": {},
    }


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace ``load_inputs`` and ``run_fit`` with recorders."""
    calls: dict[str, Any] = {}
    sentinel = object()

    def fake_load_inputs(*args: Any) -> object:
        calls["load_inputs"] = args
        return sentinel

    def fake_run_fit(
        inputs: object, settings: fbf.SolverSettings, out_dir: Path, **kwargs: Any
    ) -> dict[str, Any]:
        calls["run_fit"] = (inputs, settings, out_dir, kwargs)
        return _receipt()

    monkeypatch.setattr(fbf, "load_inputs", fake_load_inputs)
    monkeypatch.setattr(fbf, "run_fit", fake_run_fit)
    calls["sentinel"] = sentinel
    return calls


def test_main_defaults_map_to_default_settings(
    captured: dict[str, Any], tmp_path: Path
) -> None:
    """With only the required flags, every setting keeps its documented default."""
    doc = tmp_path / "doc.json"
    out = tmp_path / "out"
    assert fbf.main(["--document", str(doc), "--out", str(out)]) == 0

    document, capture, attachments, horizon, weights, ground = captured["load_inputs"]
    assert document == doc
    assert capture == Path("data/C3D_TA_Driver.c3d")
    assert attachments is None
    assert ground is None
    assert horizon == FitHorizon(0.0, 0.85, 1.0 / 360.0)
    assert weights == FitWeights()

    inputs, settings, out_dir, kwargs = captured["run_fit"]
    assert inputs is captured["sentinel"]
    assert out_dir == out
    assert settings == fbf.SolverSettings()
    assert kwargs["warm_start_candidate"] is None
    assert kwargs["ik_options"].iterations == 15


def test_main_threads_every_flag_into_inputs_and_settings(
    captured: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every CLI flag reaches the field it names, unchanged."""
    checked: list[fbf.SolverSettings] = []
    monkeypatch.setattr(fbf, "assert_ms111_integrator_parity", checked.append)
    argv = [
        "--document", str(tmp_path / "d.json"),
        "--capture", str(tmp_path / "c.c3d"),
        "--attachments-receipt", str(tmp_path / "r.json"),
        "--warm-start-candidate", str(tmp_path / "cand.npz"),
        "--ground-height", "0.02",
        "--t-start", "0.1",
        "--t-end", "0.5",
        "--rate-hz", "200",
        "--max-iterations", "7",
        "--effort-bound", "321",
        "--replay-integrator", "rk4",
        "--replay-substeps", "5",
        "--armature", "0.01",
        "--node-integrator", "implicit_euler",
        "--node-substeps", "3",
        "--rk45-rtol", "1e-5",
        "--tracking-kp", "100",
        "--tracking-kd", "10",
        "--continuation", "0.2,0.3",
        "--stage-iterations", "9",
        "--warm-start-ridge", "0.5",
        "--marker-weight", "1.5",
        "--terminal-marker-weight", "2.5",
        "--effort-weight", "3.5",
        "--velocity-weight", "4.5",
        "--range-barrier-weight", "5.5",
        "--pelvis-yaw-weight", "6.5",
        "--ik-iterations", "4",
        "--out", str(tmp_path / "o"),
        "--quiet",
    ]  # fmt: skip
    assert fbf.main(argv) == 0

    document, capture, attachments, horizon, weights, ground = captured["load_inputs"]
    assert (document, capture, attachments) == (
        tmp_path / "d.json",
        tmp_path / "c.c3d",
        tmp_path / "r.json",
    )
    assert ground == pytest.approx(0.02)
    assert horizon == FitHorizon(0.1, 0.5, 1.0 / 200.0)
    assert weights == FitWeights(
        marker=1.5,
        terminal_marker=2.5,
        effort=3.5,
        velocity=4.5,
        range_barrier=5.5,
        pelvis_yaw=6.5,
    )
    _, settings, out_dir, kwargs = captured["run_fit"]
    assert out_dir == tmp_path / "o"
    assert settings == fbf.SolverSettings(
        max_iterations=7,
        effort_bound_n_m=321.0,
        replay_integrator="rk4",
        replay_substeps=5,
        verbose=False,
        armature_kg_m2=0.01,
        node_integrator="implicit_euler",
        node_substeps=3,
        rk45_rtol=1e-5,
        tracking_kp=100.0,
        tracking_kd=10.0,
        continuation_s=(0.2, 0.3),
        stage_iterations=9,
        warm_start_ridge=0.5,
    )
    assert kwargs["warm_start_candidate"] == tmp_path / "cand.npz"
    assert kwargs["ik_options"].iterations == 4
    assert checked == [settings]


def test_main_ms111_schedule_fills_empty_continuation(
    captured: dict[str, Any], tmp_path: Path
) -> None:
    """An MS-111 schedule supplies the stage ends only when --continuation is empty."""
    base = ["--document", str(tmp_path / "d"), "--out", str(tmp_path / "o")]
    fbf.main([*base, "--ms111-schedule", "driver:G2"])
    assert captured["run_fit"][1].continuation_s == fbf.ms111_continuation_s(
        "driver", "G2"
    )
    fbf.main([*base, "--ms111-schedule", "driver:G2", "--continuation", "0.4"])
    assert captured["run_fit"][1].continuation_s == (0.4,)


def test_main_rejects_integrator_parity_mismatch(
    captured: dict[str, Any], tmp_path: Path
) -> None:
    """Mismatched node and replay integrators fail closed before the fit runs."""
    argv = [
        "--document", str(tmp_path / "d"),
        "--out", str(tmp_path / "o"),
        "--node-integrator", "rk45",
        "--replay-integrator", "rk4",
    ]  # fmt: skip
    with pytest.raises(ContractViolationError):
        fbf.main(argv)
    assert "run_fit" not in captured


# --- resume_from_candidate ---------------------------------------------------------

_NAMES = ("hip", "knee")


def _ctx() -> Any:
    return SimpleNamespace()


def _write_candidate(path: Path, n: int, names: tuple[str, ...] = _NAMES) -> None:
    rows = np.arange(n * 2, dtype=float).reshape(n, 2)
    np.savez(
        path,
        coordinate_order=np.array(names),
        q=rows + 100.0,
        v=rows + 200.0,
        u=rows + 300.0,
    )


def _tracking() -> TrackingOptions:
    return TrackingOptions(kp=4.0, kd=2.0, effort_bounds=np.ones(2), ridge=0.1)


def _resume(path: Path, n_nodes: int) -> tuple[Any, ...]:
    track = TrackState(
        q=np.zeros((n_nodes, 2)), v=np.zeros((n_nodes, 2)), u=np.zeros((n_nodes - 1, 2))
    )
    reference = TrackReference(
        q=np.full((n_nodes, 2), 1.0),
        v=np.full((n_nodes, 2), 2.0),
        a=np.full((n_nodes, 2), 3.0),
    )
    resumed = action.resume_from_candidate(
        _ctx(), path, _NAMES, track, reference, dt=0.01, tracking=_tracking()
    )
    return resumed, reference


def test_resume_overlays_candidate_and_tracks_the_tail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A short candidate overlays the head; the tracking rollout fills from its last node."""
    calls: list[tuple[Any, ...]] = []

    def fake_rollout(ctx: Any, q_ref: Any, v_ref: Any, a_ref: Any, dt: float,
                     options: TrackingOptions, *, q0: Any, v0: Any) -> tuple[Any, ...]:  # fmt: skip
        calls.append((q_ref.copy(), v_ref.copy(), a_ref.copy(), dt, options, q0.copy(), v0.copy()))  # fmt: skip
        k = q_ref.shape[0]
        return np.full((k, 2), -1.0), np.full((k, 2), -2.0), np.full((k - 1, 2), -3.0)

    monkeypatch.setattr(action, "tracking_rollout", fake_rollout)
    path = tmp_path / "cand.npz"
    _write_candidate(path, 3)
    resumed, _ = _resume(path, 6)

    assert len(calls) == 1
    q_ref, v_ref, a_ref, dt, options, q0, v0 = calls[0]
    assert q_ref.shape == (4, 2)
    assert np.all(q_ref == 1.0) and np.all(v_ref == 2.0) and np.all(a_ref == 3.0)
    assert dt == 0.01
    assert (options.kp, options.kd, options.ridge) == (4.0, 2.0, 0.1)
    np.testing.assert_array_equal(options.effort_bounds, np.ones(2))
    np.testing.assert_array_equal(q0, [104.0, 105.0])
    np.testing.assert_array_equal(v0, [204.0, 205.0])

    np.testing.assert_array_equal(resumed.q[:2], [[100.0, 101.0], [102.0, 103.0]])
    np.testing.assert_array_equal(resumed.q[2:], np.full((4, 2), -1.0))
    np.testing.assert_array_equal(resumed.v[:2], [[200.0, 201.0], [202.0, 203.0]])
    np.testing.assert_array_equal(resumed.v[2:], np.full((4, 2), -2.0))
    np.testing.assert_array_equal(resumed.u[:2], [[300.0, 301.0], [302.0, 303.0]])
    np.testing.assert_array_equal(resumed.u[2:], np.full((3, 2), -3.0))


def test_resume_long_candidate_needs_no_rollout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A candidate at least as long as the horizon replaces the warm start outright."""

    def fail(*_: Any, **__: Any) -> None:
        raise AssertionError("tracking_rollout must not run")

    monkeypatch.setattr(action, "tracking_rollout", fail)
    path = tmp_path / "cand.npz"
    _write_candidate(path, 8)
    resumed, _ = _resume(path, 4)
    np.testing.assert_array_equal(resumed.q, np.arange(8.0).reshape(4, 2) + 100.0)
    np.testing.assert_array_equal(resumed.v, np.arange(8.0).reshape(4, 2) + 200.0)
    np.testing.assert_array_equal(resumed.u, np.arange(6.0).reshape(3, 2) + 300.0)


def test_resume_rejects_missing_candidate(tmp_path: Path) -> None:
    """A missing candidate file is a precondition failure."""
    with pytest.raises(ContractViolationError, match="must exist"):
        _resume(tmp_path / "absent.npz", 4)


def test_resume_rejects_coordinate_order_mismatch(tmp_path: Path) -> None:
    """A candidate for another coordinate order is refused."""
    path = tmp_path / "cand.npz"
    _write_candidate(path, 4, names=("knee", "hip"))
    with pytest.raises(ContractViolationError, match="coordinate order"):
        _resume(path, 4)
