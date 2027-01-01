"""Tests for trajectory optimiser selection in the full-body matching pipeline (#11051).

Runs in the default Python environment (no JAX required).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.shared.python.workspace.installed_journeys import DependencyUnavailableError
from src.shared.python.motion_matching import full_body_forward_dynamics
from src.shared.python.motion_matching.pipeline import cli, dynamics
from src.shared.python.motion_matching.pipeline.cli import (
    PipelineContext,
    _apply_trajectory_optimiser,
    _simulate_and_receipt,
    build_parser,
)
from src.shared.python.motion_matching.pipeline.constants import DEFAULT_MJX_ITERATIONS
from src.shared.python.motion_matching.pipeline.trajectory_optimiser import (
    TRAJECTORY_OPTIMISERS,
    run_trajectory_optimiser,
    validate_trajectory_optimiser,
)

pytestmark = pytest.mark.unit


def test_parser_defaults() -> None:
    """Argparse parser default for --trajectory-optimiser is 'none'."""
    parser = build_parser()
    args = parser.parse_args([])
    assert args.trajectory_optimiser == "none"
    assert args.mjx_iterations == DEFAULT_MJX_ITERATIONS


def test_unknown_name_rejected_by_argparse() -> None:
    """Argparse rejects unknown trajectory optimiser name."""
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--trajectory-optimiser", "unknown-optimiser"])


def test_unknown_name_rejected_by_validate() -> None:
    """validate_trajectory_optimiser rejects unknown names and non-strings."""
    with pytest.raises(ValueError, match="Unknown trajectory optimiser"):
        validate_trajectory_optimiser("unknown-optimiser")

    with pytest.raises((ValueError, TypeError)):
        validate_trajectory_optimiser(123)  # type: ignore[arg-type]


def test_validate_trajectory_optimiser_valid_names() -> None:
    """validate_trajectory_optimiser accepts supported names and normalises case."""
    assert validate_trajectory_optimiser("none") == "none"
    assert validate_trajectory_optimiser("NONE") == "none"
    assert validate_trajectory_optimiser("mjx-knots") == "mjx-knots"
    assert validate_trajectory_optimiser("MJX-KNOTS") == "mjx-knots"


def test_run_trajectory_optimiser_none_returns_none_and_creates_no_files(
    tmp_path: Path,
) -> None:
    """run_trajectory_optimiser('none', ...) returns None and touches nothing."""
    result = run_trajectory_optimiser("none", tmp_path, iterations=10)
    assert result is None
    assert list(tmp_path.iterdir()) == []


def test_mjx_iterations_rejected_zero_or_negative() -> None:
    """--mjx-iterations 0 or negative value is rejected."""
    parser = build_parser()
    with pytest.raises((argparse.ArgumentTypeError, SystemExit)):
        parser.parse_args(["--mjx-iterations", "0"])

    with pytest.raises((argparse.ArgumentTypeError, SystemExit)):
        parser.parse_args(["--mjx-iterations", "-5"])


def test_mjx_knots_raises_dependency_unavailable_when_jax_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When jax is missing, 'mjx-knots' raises DependencyUnavailableError naming jax."""
    monkeypatch.setitem(sys.modules, "jax", None)
    with pytest.raises(DependencyUnavailableError) as exc_info:
        run_trajectory_optimiser("mjx-knots", tmp_path, iterations=1)
    err_msg = str(exc_info.value)
    assert "jax" in err_msg
    assert "--trajectory-optimiser none" in err_msg
    assert not (tmp_path / "mjx_optimised_reference.npz").exists()


def test_mjx_knots_raises_dependency_unavailable_when_mjx_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing mujoco.mjx is named too; there is no silent fallback to 'none'."""
    monkeypatch.setitem(sys.modules, "jax", MagicMock())
    monkeypatch.setitem(sys.modules, "mujoco.mjx", None)
    with pytest.raises(DependencyUnavailableError, match="mujoco.mjx"):
        run_trajectory_optimiser("mjx-knots", tmp_path, iterations=1)
    assert list(tmp_path.iterdir()) == []


def test_receipt_absent_for_none_and_present_for_stubbed_optimiser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Receipt omits 'trajectory_optimiser' for 'none', and includes summary when enabled."""
    log = logging.getLogger("test_receipt")
    lane = MagicMock()
    lane.times = np.array([0.0, 0.05])
    lane.rate_hz = 360.0  # the capture rate smooth_reference filters at
    lane.impact_index = None  # no capture impact split (GCV-20, #11767)
    lane.points = np.zeros((2, 1, 3))
    lane.ground = MagicMock()

    kin = MagicMock()
    kin.coordinate_order = ["j1"]

    sim = MagicMock()
    adapter = MagicMock()
    labels = ("M1",)
    q_ref = np.zeros((2, 1))

    cal_res = MagicMock()
    cal_res.qualification_note = "ok"
    cal_res.spec_bytes = b"{}"
    cal_res.hip_report = {}
    cal_res.calibration = {}
    cal_res.calibration2 = {}
    cal_res.address_report = {}

    monkeypatch.setattr(
        cli,
        "replay",
        lambda *a, **k: (MagicMock(), np.zeros((2, 1))),
    )
    monkeypatch.setattr(
        cli,
        "build_dynamics_report",
        lambda *a, **k: ({}, np.zeros((2, 1))),
    )
    monkeypatch.setattr(cli, "finish_feasibility_report", lambda *a, **k: None)
    for name in ("_save_dynamics_record", "_render_playbacks"):
        monkeypatch.setattr(cli, name, lambda *a, **k: None)
    monkeypatch.setattr(
        cli,
        "build_ground_support_receipt",
        lambda *a, **k: {"base_key": "base_val"},
    )
    monkeypatch.setattr(
        cli,
        "log_pipeline_summary",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        cli.fs,
        "reference_zmp",
        lambda *a, **k: None,
    )

    stub_summary: dict[str, Any] = {
        "name": "mjx-knots",
        "iterations": 5,
        "port_check_replay_marker_rms_m": 0.065,
        "best_replay_marker_rms_m": 0.055,
        "stop_reason": "completed",
        "receipt": "mjx_optimisation_receipt.json",
    }

    def stub_run_opt(backend: str, out_dir: Path, **kw: Any) -> dict[str, Any]:
        np.savez(out_dir / "mjx_optimised_reference.npz", q=np.zeros((2, 1)))
        return stub_summary

    monkeypatch.setattr(
        cli,
        "run_trajectory_optimiser",
        stub_run_opt,
    )
    monkeypatch.setattr(
        cli,
        "score_reference",
        lambda *a, **kw: {"replay_marker_rms_m": 0.05},
    )

    # 1. Run with trajectory_optimiser = "none"
    out_dir_none = tmp_path / "run_none"
    out_dir_none.mkdir()
    args_none = argparse.Namespace(
        trajectory_optimiser="none",
        mjx_iterations=40,
        zmp_filter=False,
        shooting_fit=0,
        tracking="kkt",
        backend="mujoco",
        spec="dummy.json",
        recalibrate_upper=False,
        anthropometric=None,
        capture="driver",
    )
    ctx_none = PipelineContext(
        args=args_none,
        out_dir=out_dir_none,
        c3d_path=Path("dummy.c3d"),
        engine="mujoco",
        log=log,
        t_start=0.0,
    )

    receipt_none = _simulate_and_receipt(
        ctx_none,
        lane,
        kin,
        sim,
        adapter,
        labels,
        q_ref,
        cal_res,
        {},
        {},
    )
    assert "trajectory_optimiser" not in receipt_none
    receipt_file_none = json.loads(
        (out_dir_none / "receipt.json").read_text(encoding="utf-8")
    )
    assert "trajectory_optimiser" not in receipt_file_none

    # 2. Run with trajectory_optimiser = "mjx-knots"
    out_dir_mjx = tmp_path / "run_mjx"
    out_dir_mjx.mkdir()
    args_mjx = argparse.Namespace(
        trajectory_optimiser="mjx-knots",
        mjx_iterations=5,
        zmp_filter=False,
        shooting_fit=0,
        tracking="kkt",
        backend="mujoco",
        spec="dummy.json",
        recalibrate_upper=False,
        anthropometric=None,
        capture="driver",
    )
    ctx_mjx = PipelineContext(
        args=args_mjx,
        out_dir=out_dir_mjx,
        c3d_path=Path("dummy.c3d"),
        engine="mujoco",
        log=log,
        t_start=0.0,
    )

    receipt_mjx = _simulate_and_receipt(
        ctx_mjx,
        lane,
        kin,
        sim,
        adapter,
        labels,
        q_ref,
        cal_res,
        {},
        {},
    )
    assert receipt_mjx["trajectory_optimiser"] == stub_summary
    receipt_file_mjx = json.loads(
        (out_dir_mjx / "receipt.json").read_text(encoding="utf-8")
    )
    assert receipt_file_mjx["trajectory_optimiser"] == stub_summary


def test_mjx_method_default_and_rejection() -> None:
    """--mjx-method defaults to 'adam' and rejects invalid choices."""
    parser = build_parser()
    args = parser.parse_args([])
    assert args.mjx_method == "adam"

    args_lbfgs = parser.parse_args(["--mjx-method", "lbfgs"])
    assert args_lbfgs.mjx_method == "lbfgs"

    with pytest.raises(SystemExit):
        parser.parse_args(["--mjx-method", "unknown_method"])


def test_trajectory_optimiser_shared_simulator_rescoring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When mjx_optimised_reference.npz exists, shared_simulator_replay is added to summary."""
    log = logging.getLogger("test_rescoring")
    lane = MagicMock()
    lane.times = np.array([0.0, 0.05])
    lane.rate_hz = 360.0  # the capture rate smooth_reference filters at
    lane.impact_index = None  # no capture impact split (GCV-20, #11767)
    lane.points = np.zeros((2, 1, 3))
    lane.ground = MagicMock()

    kin = MagicMock()
    kin.coordinate_order = ["j1"]

    sim = MagicMock()
    adapter = MagicMock()
    labels = ("M1",)
    q_ref = np.zeros((2, 1))

    cal_res = MagicMock()
    cal_res.qualification_note = "ok"
    cal_res.spec_bytes = b"{}"
    cal_res.hip_report = {}
    cal_res.calibration = {}
    cal_res.calibration2 = {}
    cal_res.address_report = {}

    monkeypatch.setattr(
        cli,
        "replay",
        lambda *a, **k: (MagicMock(), np.zeros((2, 1))),
    )
    monkeypatch.setattr(
        cli,
        "build_dynamics_report",
        lambda *a, **k: ({}, np.zeros((2, 1))),
    )
    monkeypatch.setattr(cli, "finish_feasibility_report", lambda *a, **k: None)
    for name in ("_save_dynamics_record", "_render_playbacks"):
        monkeypatch.setattr(cli, name, lambda *a, **k: None)
    monkeypatch.setattr(
        cli,
        "build_ground_support_receipt",
        lambda *a, **k: {"base_key": "base_val"},
    )
    monkeypatch.setattr(
        cli,
        "log_pipeline_summary",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        full_body_forward_dynamics,
        "reference_zmp",
        lambda *a, **k: None,
    )

    fake_rescore = {
        "replay_marker_rms_m": 0.024,
        "replay_segment_rms_m": {"torso": 0.012},
        "weight_fraction_min": 0.88,
    }
    monkeypatch.setattr(
        cli,
        "score_reference",
        lambda *a, **kw: fake_rescore,
    )

    def stub_run_opt(backend: str, out_dir: Path, **kw: Any) -> dict[str, Any]:
        np.savez(out_dir / "mjx_optimised_reference.npz", q=np.zeros((2, 1)))
        return {
            "name": backend,
            "method": "lbfgs",
            "iterations": 3,
            "port_check_replay_marker_rms_m": 0.05,
            "best_replay_marker_rms_m": 0.03,
            "stop_reason": "converged",
            "receipt": "mjx_optimisation_receipt.json",
        }

    monkeypatch.setattr(
        cli,
        "run_trajectory_optimiser",
        stub_run_opt,
    )

    out_dir = tmp_path / "run_rescore"
    out_dir.mkdir()
    args = argparse.Namespace(
        trajectory_optimiser="mjx-knots",
        mjx_iterations=3,
        mjx_method="lbfgs",
        zmp_filter=False,
        shooting_fit=0,
        tracking="kkt",
        backend="mujoco",
        spec="dummy.json",
        recalibrate_upper=False,
        anthropometric=None,
        capture="driver",
    )
    ctx = PipelineContext(
        args=args,
        out_dir=out_dir,
        c3d_path=Path("dummy.c3d"),
        engine="mujoco",
        log=log,
        t_start=0.0,
    )

    receipt = _simulate_and_receipt(
        ctx,
        lane,
        kin,
        sim,
        adapter,
        labels,
        q_ref,
        cal_res,
        {},
        {},
    )
    opt_dict = receipt["trajectory_optimiser"]
    assert "shared_simulator_replay" in opt_dict
    assert opt_dict["shared_simulator_replay"] == fake_rescore


def test_preview_mode_without_named_proposal_source_is_refused(
    tmp_path: Path,
) -> None:
    """--neural-mode preview no longer falls back to an unnamed stub source."""
    from src.tools.motion_matching.neural_cli import NeuralRunRejectedError

    with pytest.raises(NeuralRunRejectedError, match="proposal source"):
        run_trajectory_optimiser(
            "mjx-knots", tmp_path, iterations=1, neural_mode="preview"
        )
    assert list(tmp_path.iterdir()) == []


def test_apply_trajectory_optimiser_loads_regressor_checkpoint_and_passes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A regressor given with --neural-checkpoint is loaded and passed through."""
    from src.shared.python.motion_matching.inverse.ood_rejection import (
        RegressorProposalInitializer,
        fit_inverse_regressor_with_ood,
    )

    rng = np.random.default_rng(0)
    kin = rng.normal(size=(8, 4, 2)).astype(np.float32)
    knots = rng.normal(size=(8, 3, 2)).astype(np.float32)
    _, rec = fit_inverse_regressor_with_ood(
        kin, knots, epochs=1, seed=1, output_dir=tmp_path / "ckpt"
    )
    assert rec.checkpoint_path is not None
    seen: dict[str, Any] = {}

    def stub_run_opt(backend: str, out_dir: Path, **kw: Any) -> dict[str, Any]:
        seen.update(kw)
        np.savez(out_dir / "mjx_optimised_reference.npz", q=np.zeros((2, 1)))
        return {"name": backend, "method": "lbfgs", "iterations": 3}

    monkeypatch.setattr(cli, "run_trajectory_optimiser", stub_run_opt)
    monkeypatch.setattr(cli, "score_reference", lambda *a, **kw: {"rms": 0.04})
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    args = argparse.Namespace(
        trajectory_optimiser="mjx-knots",
        mjx_iterations=3,
        mjx_method="lbfgs",
        neural_mode="preview",
        neural_checkpoint=rec.checkpoint_path,
    )
    receipt: dict[str, Any] = {}
    _apply_trajectory_optimiser(
        args, out_dir, receipt, lane=MagicMock(), kin=MagicMock(), sim=MagicMock()
    )
    assert seen["neural_mode"] == "preview"
    assert isinstance(seen["proposal_initializer"], RegressorProposalInitializer)
    assert receipt["trajectory_optimiser"]["name"] == "mjx-knots"


_REPLAY_SCORE: dict[str, Any] = {
    "replay_marker_rms_m": 0.030,
    "replay_segment_rms_m": {"club": 0.031},
    "weight_fraction": {"by_phase": {"downswing": {"min": 0.4}}},
}


def _fit_checkpoint(tmp_path: Path) -> tuple[np.ndarray, Path, str]:
    """Fit a tiny inverse regressor; return its corpus, checkpoint path, source id."""
    from src.shared.python.motion_matching.inverse.ood_rejection import (
        fit_inverse_regressor_with_ood,
    )

    rng = np.random.default_rng(0)
    kin = rng.normal(size=(8, 4, 2)).astype(np.float32)
    knots = rng.normal(size=(8, 3, 2)).astype(np.float32)
    _, rec = fit_inverse_regressor_with_ood(
        kin, knots, epochs=1, seed=1, output_dir=tmp_path / "ckpt"
    )
    assert rec.checkpoint_path is not None
    return kin, rec.checkpoint_path, f"inverse_regressor:{rec.checkpoint_sha256[:12]}"


def _install_fake_mjx(
    monkeypatch: pytest.MonkeyPatch, q_track: np.ndarray
) -> dict[str, Any]:
    """Stand in for JAX/MJX and the knot optimiser so the wiring runs without JAX."""
    import types
    from dataclasses import dataclass

    from src.shared.python.motion_matching.execution import mjx_export

    seen: dict[str, Any] = {}

    @dataclass(frozen=True)
    class KnotOptimisationSettings:
        iterations: int = 40
        method: str = "adam"
        knot_spacing_s: float = 0.04

    def optimise_reference(package: Any, settings: Any, init_delta: Any = None) -> Any:
        seen["init_delta"] = init_delta
        return types.SimpleNamespace(
            q_best=np.zeros((2, 1)),
            delta_best=np.zeros((3, 2)),
            port_check_replay_marker_rms_m=0.05,
            best_replay_marker_rms_m=0.04,
            stop_reason="converged",
        )

    fake = types.ModuleType("fake_mjx_knot_optimiser")
    fake.KnotOptimisationSettings = KnotOptimisationSettings  # type: ignore[attr-defined]
    fake.load_mjx_package = lambda run: types.SimpleNamespace(  # type: ignore[attr-defined]
        meta={"coordinate_order": ["j0", "j1", "j2"]},
        arrays={"q_track": q_track},
    )
    fake.optimisation_receipt = lambda result, settings, **kw: {  # type: ignore[attr-defined]
        "settings": dict(settings),
        "stop_reason": result.stop_reason,
    }
    fake.optimise_reference = optimise_reference  # type: ignore[attr-defined]
    fake._prepare = lambda package, settings: types.SimpleNamespace(  # type: ignore[attr-defined]
        delta_shape=(3, 2)
    )
    monkeypatch.setitem(sys.modules, "jax", MagicMock())
    monkeypatch.setitem(sys.modules, "mujoco.mjx", MagicMock())
    monkeypatch.setitem(
        sys.modules,
        "src.engines.physics_engines.mujoco.python.motion_matching.mjx_knot_optimiser",
        fake,
    )
    monkeypatch.setattr(mjx_export, "export_mjx_package", lambda run: None)
    return seen


def _preview_args(
    ckpt: Path, *, trajectory_optimiser: str = "mjx-knots", fallback: bool = True
) -> argparse.Namespace:
    argv = [
        "--capture",
        "driver",
        "--trajectory-optimiser",
        trajectory_optimiser,
        "--neural-mode",
        "preview",
        "--neural-checkpoint",
        str(ckpt),
    ]
    if not fallback:
        argv.append("--no-neural-fallback")
    return build_parser().parse_args(argv)


def _gate_receipt(args: argparse.Namespace) -> dict[str, Any]:
    """A run receipt carrying the gate's neural block and the dynamics it needs."""
    return {
        "dynamics": {"marker_rms_m": 0.0011, "segment_rms_m": {"club": 0.0011}},
        "neural": cli._neural_receipt_from_args(args),
    }


def _warm_start_row(receipt: dict[str, Any]) -> dict[str, Any]:
    from scripts.benchmark_mjx_knot_solvers import warm_start_row_from_receipt

    return warm_start_row_from_receipt(
        "driver",
        receipt,
        wall_clock_s=1.0,
        budget={"mjx_iterations": 60, "wall_clock_budget_s": 60.0},
    )


def test_preview_regressor_accepted_receipt_agrees_with_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An accepted regressor proposal seeds the run; receipt and row both say so."""
    kin, ckpt, source_id = _fit_checkpoint(tmp_path)
    in_distribution = kin.mean(axis=0).astype(np.float32)
    seen = _install_fake_mjx(monkeypatch, in_distribution)
    monkeypatch.setattr(cli, "score_reference", lambda *a, **kw: _REPLAY_SCORE)
    args = _preview_args(ckpt)
    receipt: dict[str, Any] = _gate_receipt(args)
    out_dir = tmp_path / "run"
    out_dir.mkdir()

    _apply_trajectory_optimiser(
        args, out_dir, receipt, lane=MagicMock(), kin=MagicMock(), sim=MagicMock()
    )

    proposal = receipt["trajectory_optimiser"]["neural_proposal"]
    neural = receipt["neural"]
    assert proposal["accepted"] is True and neural["proposal"] == proposal
    assert neural["executed_mode"] == "preview"
    assert neural["disposition_status"] == "neural_accepted"
    assert neural["model_id"] == proposal["source"] == source_id
    assert "fallback_reason" not in neural and "reason" not in neural
    assert seen["init_delta"] is not None
    row = _warm_start_row(receipt)
    assert row["status"] == "ok" and row["solver"] == "mjx-warm-start"
    assert row["replay_marker_rms_m"] == pytest.approx(0.030)


def test_preview_regressor_declined_receipt_agrees_with_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OOD decline seeds the classical start; receipt and row both say fallback."""
    kin, ckpt, source_id = _fit_checkpoint(tmp_path)
    seen = _install_fake_mjx(monkeypatch, kin[0] + 25.0)
    monkeypatch.setattr(cli, "score_reference", lambda *a, **kw: _REPLAY_SCORE)
    args = _preview_args(ckpt)
    receipt: dict[str, Any] = _gate_receipt(args)
    out_dir = tmp_path / "run"
    out_dir.mkdir()

    _apply_trajectory_optimiser(
        args, out_dir, receipt, lane=MagicMock(), kin=MagicMock(), sim=MagicMock()
    )

    proposal = receipt["trajectory_optimiser"]["neural_proposal"]
    neural = receipt["neural"]
    assert proposal["accepted"] is False
    assert "feature_range_exceeded" in proposal["fallback_reason"]
    assert neural["proposal"] == proposal
    assert neural["executed_mode"] == "classical_fallback"
    assert neural["disposition_status"] == "classical_fallback"
    assert neural["model_id"] == source_id
    assert neural["fallback_reason"] == proposal["fallback_reason"]
    assert seen["init_delta"] is None
    row = _warm_start_row(receipt)
    assert row["status"] == "unavailable" and "not accepted" in row["reason"]
    assert "feature_range_exceeded" in row["reason"]


def test_preview_regressor_declined_without_fallback_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Strict mode accepts the gate, then refuses an OOD decline in the optimiser."""
    from src.tools.motion_matching.neural_cli import NeuralRunRejectedError

    kin, ckpt, _ = _fit_checkpoint(tmp_path)
    _install_fake_mjx(monkeypatch, kin[0] + 25.0)
    args = _preview_args(ckpt, fallback=False)
    receipt: dict[str, Any] = _gate_receipt(args)
    assert receipt["neural"]["executed_mode"] == "preview"
    out_dir = tmp_path / "run"
    out_dir.mkdir()

    with pytest.raises(NeuralRunRejectedError, match="rejected neural proposal"):
        _apply_trajectory_optimiser(
            args, out_dir, receipt, lane=MagicMock(), kin=MagicMock(), sim=MagicMock()
        )
    assert "trajectory_optimiser" not in receipt


def test_preview_unloadable_checkpoint_falls_back_in_receipt_and_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bad checkpoint is recorded as a declined proposal, never a crash or a score."""
    seen = _install_fake_mjx(monkeypatch, np.zeros((4, 2), dtype=np.float32))
    monkeypatch.setattr(cli, "score_reference", lambda *a, **kw: _REPLAY_SCORE)
    bad = tmp_path / "checkpoint_best.json"
    bad.write_text("not a checkpoint", encoding="utf-8")
    args = _preview_args(bad)
    receipt: dict[str, Any] = _gate_receipt(args)
    assert receipt["neural"]["executed_mode"] == "classical_fallback"
    out_dir = tmp_path / "run"
    out_dir.mkdir()

    _apply_trajectory_optimiser(
        args, out_dir, receipt, lane=MagicMock(), kin=MagicMock(), sim=MagicMock()
    )

    proposal = receipt["trajectory_optimiser"]["neural_proposal"]
    assert proposal["accepted"] is False
    assert "invalid regressor checkpoint" in proposal["fallback_reason"]
    assert receipt["neural"]["executed_mode"] == "classical_fallback"
    assert receipt["neural"]["fallback_reason"] == proposal["fallback_reason"]
    assert seen["init_delta"] is None
    row = _warm_start_row(receipt)
    assert row["status"] == "unavailable"
    assert "invalid regressor checkpoint" in row["reason"]


def test_preview_regressor_without_optimiser_stage_is_classical_fallback(
    tmp_path: Path,
) -> None:
    """Preview checkpoint with no optimiser stage never claims a preview receipt."""
    _, ckpt, source_id = _fit_checkpoint(tmp_path)
    args = _preview_args(ckpt, trajectory_optimiser="none")
    receipt: dict[str, Any] = _gate_receipt(args)
    assert receipt["neural"]["executed_mode"] == "preview"

    _apply_trajectory_optimiser(
        args, tmp_path, receipt, lane=MagicMock(), kin=MagicMock(), sim=MagicMock()
    )

    assert "trajectory_optimiser" not in receipt
    assert receipt["neural"]["executed_mode"] == "classical_fallback"
    assert receipt["neural"]["model_id"] == source_id
    assert "trajectory optimiser" in receipt["neural"]["fallback_reason"]
    row = _warm_start_row(receipt)
    assert row["status"] == "unavailable" and "not accepted" in row["reason"]


def test_preview_regressor_without_optimiser_stage_and_fallback_is_rejected(
    tmp_path: Path,
) -> None:
    """Strict preview with no stage to apply the proposal fails closed."""
    from src.tools.motion_matching.neural_cli import NeuralRunRejectedError

    _, ckpt, _ = _fit_checkpoint(tmp_path)
    args = _preview_args(ckpt, trajectory_optimiser="none", fallback=False)
    receipt: dict[str, Any] = _gate_receipt(args)

    with pytest.raises(NeuralRunRejectedError, match="rejected neural proposal"):
        _apply_trajectory_optimiser(
            args, tmp_path, receipt, lane=MagicMock(), kin=MagicMock(), sim=MagicMock()
        )
    assert "trajectory_optimiser" not in receipt


def test_trajectory_optimiser_without_reference_is_an_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stage summary with no optimised reference to rescore fails loudly."""
    monkeypatch.setattr(
        cli,
        "run_trajectory_optimiser",
        lambda backend, out_dir, **kw: {"name": backend},
    )
    args = argparse.Namespace(trajectory_optimiser="mjx-knots", mjx_iterations=1)
    with pytest.raises(FileNotFoundError, match="mjx_optimised_reference.npz"):
        _apply_trajectory_optimiser(
            args, tmp_path, {}, lane=MagicMock(), kin=MagicMock(), sim=MagicMock()
        )


def test_score_reference_and_shooting_fit_agree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """score_reference and shooting_fit produce identical shared replay scores."""
    from src.shared.python.motion_matching.pipeline.constants import SHOOTING_LOCKED
    from src.shared.python.motion_matching.pipeline.dynamics import (
        ShootingFitConfig,
        score_reference,
        shooting_fit,
    )

    n_frames = 600
    lane = MagicMock()
    lane.times = np.linspace(0.0, 2.0, n_frames)
    lane.points = np.ones((n_frames, 2, 3))
    lane.valid = np.ones((n_frames, 2), dtype=bool)
    lane.labels = ("head", "pelvis")
    lane.ground = MagicMock()

    kin = MagicMock()
    kin.coordinate_order = list(SHOOTING_LOCKED) + [f"j{i}" for i in range(10)]
    nq = len(kin.coordinate_order)

    sim = MagicMock()
    fake_record = MagicMock()
    fake_record.weight_fraction = np.full(n_frames, 0.95)

    fake_sim_q = np.full((n_frames, nq), 0.5)
    fake_errors = np.full((n_frames, 2), 0.02)

    monkeypatch.setattr(
        dynamics,
        "replay",
        lambda *a, **kw: (fake_record, fake_sim_q),
    )
    monkeypatch.setattr(
        dynamics,
        "marker_errors",
        lambda *a, **kw: fake_errors,
    )
    monkeypatch.setattr(
        full_body_forward_dynamics,
        "reference_zmp",
        lambda *a, **kw: {
            "outside_m": np.zeros(n_frames),
            "unloaded": np.zeros(n_frames),
        },
    )

    q_track = np.zeros((n_frames, nq))
    q_ref = np.zeros((n_frames, nq))

    direct_score = score_reference(lane, kin, sim, q_track, tracking_backend="kkt")

    log = logging.getLogger("test_agree")
    config = ShootingFitConfig(iterations=0, gain=0.1, tracking_backend="kkt")
    _, _, report = shooting_fit(lane, kin, sim, q_track, q_ref, log, config)

    history_row = report["iterations"][0]
    assert np.isclose(
        direct_score["replay_marker_rms_m"], history_row["replay_marker_rms_m"]
    )
    assert direct_score["replay_segment_rms_m"] == history_row["replay_segment_rms_m"]
    assert np.isclose(
        direct_score["weight_fraction_min"], history_row["weight_fraction_min"]
    )
