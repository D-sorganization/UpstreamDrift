"""Characterization tests for the Pinocchio full-body fit CLI and candidate resume (#15029).

They pin what ``main`` hands to ``load_inputs`` / ``run_fit`` and what
``resume_from_candidate`` writes into the warm start; Crocoddyl is never needed.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.pinocchio.python import crocoddyl_action as action
from src.engines.physics_engines.pinocchio.python import full_body_fit as fbf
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

_RECEIPT = {"warm_start_ik": {}, "solver": {}, "metrics": {}, "physical_audit": {}}
# flag -> (SolverSettings field, CLI text, parsed value)
_SETTING_FLAGS: dict[str, tuple[str, str, Any]] = {
    "--max-iterations": ("max_iterations", "7", 7),
    "--effort-bound": ("effort_bound_n_m", "321", 321.0),
    "--replay-integrator": ("replay_integrator", "rk4", "rk4"),
    "--replay-substeps": ("replay_substeps", "5", 5),
    "--armature": ("armature_kg_m2", "0.01", 0.01),
    "--node-integrator": ("node_integrator", "implicit_euler", "implicit_euler"),
    "--node-substeps": ("node_substeps", "3", 3),
    "--rk45-rtol": ("rk45_rtol", "1e-5", 1e-5),
    "--tracking-kp": ("tracking_kp", "100", 100.0),
    "--tracking-kd": ("tracking_kd", "10", 10.0),
    "--stage-iterations": ("stage_iterations", "9", 9),
    "--warm-start-ridge": ("warm_start_ridge", "0.5", 0.5),
}
_WEIGHTS = FitWeights(1.5, 2.5, 3.5, 4.5, 5.5, 6.5)


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace ``load_inputs`` and ``run_fit`` with recorders."""
    calls: dict[str, Any] = {"sentinel": object()}

    def fake_load_inputs(*args: Any) -> object:
        calls["load_inputs"] = args
        return calls["sentinel"]

    def fake_run_fit(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls["run_fit"] = (*args, kwargs)
        return _RECEIPT

    monkeypatch.setattr(fbf, "load_inputs", fake_load_inputs)
    monkeypatch.setattr(fbf, "run_fit", fake_run_fit)
    return calls


def test_main_defaults_map_to_default_settings(
    captured: dict[str, Any], tmp_path: Path
) -> None:
    """With only the required flags, every setting keeps its documented default."""
    doc, out = tmp_path / "doc.json", tmp_path / "out"
    assert fbf.main(["--document", str(doc), "--out", str(out)]) == 0
    assert captured["load_inputs"] == (
        doc,
        Path("data/C3D_TA_Driver.c3d"),
        None,
        FitHorizon(0.0, 0.85, 1.0 / 360.0),
        FitWeights(),
        None,
    )
    inputs, settings, out_dir, kwargs = captured["run_fit"]
    assert (inputs, settings, out_dir) == (
        captured["sentinel"],
        fbf.SolverSettings(),
        out,
    )
    assert kwargs["warm_start_candidate"] is None
    assert kwargs["ik_options"].iterations == 15


def test_main_threads_every_flag_into_inputs_and_settings(
    captured: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every CLI flag reaches the field it names, unchanged."""
    checked: list[fbf.SolverSettings] = []
    monkeypatch.setattr(fbf, "assert_ms111_integrator_parity", checked.append)
    paths = {k: tmp_path / k for k in ("d.json", "c.c3d", "r.json", "cand.npz", "o")}
    argv = ["--document", str(paths["d.json"]), "--capture", str(paths["c.c3d"])]
    argv += ["--attachments-receipt", str(paths["r.json"]), "--out", str(paths["o"])]
    argv += ["--warm-start-candidate", str(paths["cand.npz"]), "--quiet"]
    argv += ["--ground-height", "0.02", "--t-start", "0.1", "--t-end", "0.5"]
    argv += ["--rate-hz", "200", "--continuation", "0.2,0.3", "--ik-iterations", "4"]
    for flag, (_, text, _) in _SETTING_FLAGS.items():
        argv += [flag, text]
    for name in ("marker", "terminal_marker", "effort", "velocity", "range_barrier"):
        argv += [f"--{name.replace('_', '-')}-weight", str(getattr(_WEIGHTS, name))]
    argv += ["--pelvis-yaw-weight", str(_WEIGHTS.pelvis_yaw)]
    assert fbf.main(argv) == 0

    assert captured["load_inputs"] == (
        paths["d.json"],
        paths["c.c3d"],
        paths["r.json"],
        FitHorizon(0.1, 0.5, 1.0 / 200.0),
        _WEIGHTS,
        0.02,
    )
    _, settings, out_dir, kwargs = captured["run_fit"]
    expected = {field: value for field, _, value in _SETTING_FLAGS.values()}
    assert settings == fbf.SolverSettings(
        **expected, verbose=False, continuation_s=(0.2, 0.3)
    )
    assert out_dir == paths["o"]
    assert kwargs["warm_start_candidate"] == paths["cand.npz"]
    assert kwargs["ik_options"].iterations == 4
    assert checked == [settings]


def test_main_ms111_schedule_fills_only_an_empty_continuation(
    captured: dict[str, Any], tmp_path: Path
) -> None:
    """An MS-111 schedule supplies the stage ends only when --continuation is empty."""
    base = ["--document", str(tmp_path / "d"), "--out", str(tmp_path / "o")]
    fbf.main([*base, "--ms111-schedule", "driver:G2"])
    stages = fbf.ms111_continuation_s("driver", "G2")
    assert captured["run_fit"][1].continuation_s == stages
    fbf.main([*base, "--ms111-schedule", "driver:G2", "--continuation", "0.4"])
    assert captured["run_fit"][1].continuation_s == (0.4,)


def test_main_rejects_integrator_parity_mismatch(
    captured: dict[str, Any], tmp_path: Path
) -> None:
    """Mismatched node and replay integrators fail closed before the fit runs."""
    argv = ["--document", str(tmp_path / "d"), "--out", str(tmp_path / "o")]
    with pytest.raises(ContractViolationError):
        fbf.main([*argv, "--node-integrator", "rk45", "--replay-integrator", "rk4"])
    assert "run_fit" not in captured


# --- resume_from_candidate ----------------------------------------------------------

_NAMES = ("hip", "knee")
_TRACKING = TrackingOptions(kp=4.0, kd=2.0, effort_bounds=np.ones(2), ridge=0.1)


def _write_candidate(path: Path, n: int, names: tuple[str, ...] = _NAMES) -> None:
    rows = np.arange(n * 2, dtype=float).reshape(n, 2)
    order = np.array(names)
    np.savez(path, coordinate_order=order, q=rows + 100, v=rows + 200, u=rows + 300)


def _resume(path: Path, n: int) -> TrackState:
    track = TrackState(np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n - 1, 2)))
    ref = TrackReference(
        np.full((n, 2), 1.0), np.full((n, 2), 2.0), np.full((n, 2), 3.0)
    )
    return action.resume_from_candidate(
        SimpleNamespace(), path, _NAMES, track, ref, dt=0.01, tracking=_TRACKING
    )


def test_resume_overlays_candidate_and_tracks_the_tail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A short candidate overlays the head; the tracking rollout fills from its last node."""
    calls: list[dict[str, Any]] = []

    def fake_rollout(_ctx: Any, *args: Any, q0: Any, v0: Any) -> tuple[Any, ...]:
        calls.append({"args": args, "q0": q0.copy(), "v0": v0.copy()})
        k = args[0].shape[0]
        return np.full((k, 2), -1.0), np.full((k, 2), -2.0), np.full((k - 1, 2), -3.0)

    monkeypatch.setattr(action, "tracking_rollout", fake_rollout)
    _write_candidate(tmp_path / "c.npz", 3)
    resumed = _resume(tmp_path / "c.npz", 6)

    (call,) = calls
    q_ref, v_ref, a_ref, dt, options = call["args"]
    assert q_ref.shape == (4, 2) and dt == 0.01 and options is _TRACKING
    assert np.all(q_ref == 1.0) and np.all(v_ref == 2.0) and np.all(a_ref == 3.0)
    np.testing.assert_array_equal(call["q0"], [104.0, 105.0])
    np.testing.assert_array_equal(call["v0"], [204.0, 205.0])
    for got, base, fill in (
        (resumed.q, 100, -1),
        (resumed.v, 200, -2),
        (resumed.u, 300, -3),
    ):
        np.testing.assert_array_equal(got[:2], np.arange(4.0).reshape(2, 2) + base)
        np.testing.assert_array_equal(got[2:], np.full((got.shape[0] - 2, 2), fill))


def test_resume_long_candidate_needs_no_rollout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A candidate at least as long as the horizon replaces the warm start outright."""
    monkeypatch.setattr(action, "tracking_rollout", None)
    _write_candidate(tmp_path / "c.npz", 8)
    resumed = _resume(tmp_path / "c.npz", 4)
    for got, base in ((resumed.q, 100), (resumed.v, 200), (resumed.u, 300)):
        np.testing.assert_array_equal(
            got, np.arange(got.size, dtype=float).reshape(-1, 2) + base
        )


@pytest.mark.parametrize(
    ("names", "write", "match"),
    [(_NAMES, False, "must exist"), (("knee", "hip"), True, "coordinate order")],
)
def test_resume_rejects_missing_or_mismatched_candidate(
    tmp_path: Path, names: tuple[str, ...], write: bool, match: str
) -> None:
    """A missing candidate, or one for another coordinate order, is refused."""
    if write:
        _write_candidate(tmp_path / "c.npz", 4, names)
    with pytest.raises(ContractViolationError, match=match):
        _resume(tmp_path / "c.npz", 4)
