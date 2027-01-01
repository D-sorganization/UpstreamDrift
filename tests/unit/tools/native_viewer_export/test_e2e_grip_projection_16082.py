"""TDD E2E wiring tests for #16082 closed-loop grip projection in native_viewer_export."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from src.shared.python.loop_nullspace import grip_projection as gp  # noqa: E402
from src.shared.python.motion_matching.same_input import InputBundle  # noqa: E402
from src.tools.native_viewer_export import cli, request_schema  # noqa: E402
from src.tools.native_viewer_export.backends import (  # noqa: E402
    _subprocess,
    mujoco_worker,
)
from src.tools.native_viewer_export.backends._worker_job import WorkerJob  # noqa: E402
from src.tools.native_viewer_export.core import ExportSettings, SwingInput  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

BUNDLE_PATH = (
    Path(__file__).resolve().parents[4]
    / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)


@pytest.fixture(scope="module")
def driver_fixture() -> dict[str, Any]:
    """Load driver_v2_bundle.npz and build its MuJoCo appearance model."""
    raw = np.load(BUNDLE_PATH, allow_pickle=True)
    spec_bytes = bytes(raw["spec"])
    co = tuple(json.loads(str(raw["manifest"]))["coordinate_order"])
    q0 = np.asarray(raw["q0"], dtype=np.float64)
    ref_q = np.asarray(raw["reference_q"], dtype=np.float64)
    xml, _ = mujoco_worker.build_scene_xml(spec_bytes, modern_grip=True)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    bundle = InputBundle(
        spec_bytes=spec_bytes,
        coordinate_order=co,
        dt_s=1.0 / 60.0,
        q0=q0,
        v0=np.zeros_like(q0),
        efforts=np.zeros((max(1, len(ref_q) - 1), len(co)), dtype=np.float64),
        reference_q=ref_q,
        reference_v=np.zeros_like(ref_q),
        reference_engine="mujoco",
    )
    return {
        "model": model,
        "data": data,
        "bundle": bundle,
        "coord_order": co,
        "q0": q0,
    }


def _detached_bundle_q(coord_order: tuple[str, ...], q0: np.ndarray) -> np.ndarray:
    q_det = q0.copy()
    idx = {name: i for i, name in enumerate(coord_order)}
    for dof, delta in (
        ("RSInputX", 0.15),
        ("RSInputY", -0.12),
        ("REInput", 0.22),
        ("RWInputX", -0.18),
    ):
        q_det[idx[dof]] += delta
    return q_det


def test_cli_flag_and_worker_job_wiring(tmp_path: Path) -> None:
    """--closed-loop-grip parses to ExportSettings and WorkerJob."""
    parser = cli.build_parser()
    args_default = parser.parse_args(
        ["--bundle", "b.npz", "--out", "o", "--swing", "s"]
    )
    assert args_default.closed_loop_grip is False
    assert cli.build_settings(args_default).closed_loop_grip is False

    args_on = parser.parse_args(
        ["--bundle", "b.npz", "--out", "o", "--swing", "s", "--closed-loop-grip"]
    )
    settings = cli.build_settings(args_on)
    assert settings.closed_loop_grip is True

    option_names = {o["name"] for o in request_schema.describe({})["options"]}
    assert "closed_loop_grip" in option_names

    co = ("A", "B")
    q = np.zeros((2, 2), dtype=np.float64)
    bundle = InputBundle(
        spec_bytes=json.dumps({"coordinate_order": list(co)}).encode(),
        coordinate_order=co,
        dt_s=0.05,
        q0=q[0],
        v0=q[0],
        efforts=np.zeros((1, 2)),
        reference_q=q,
        reference_v=q.copy(),
        reference_engine="mujoco",
    )
    swing = SwingInput(bundle, q, "s", "Driver", "mujoco")
    job = _subprocess.stage_job(
        swing,
        ExportSettings(views=("face_on",), multiview=False, closed_loop_grip=True),
        [0],
        None,
        tmp_path,
    )
    assert job.closed_loop_grip is True
    job_path = tmp_path / "job.json"
    job.dump(job_path)
    assert WorkerJob.load(job_path).closed_loop_grip is True


def test_project_bundle_q_for_worker_closes_detached_wrist(
    driver_fixture: dict[str, Any],
) -> None:
    """project_bundle_q_for_worker projects detached right wrist to <= 5e-3 m / rad."""
    from src.tools.native_viewer_export.closed_loop_grip import (
        project_bundle_q_for_worker,
    )

    model = driver_fixture["model"]
    data = driver_fixture["data"]
    co = driver_fixture["coord_order"]
    q_det = _detached_bundle_q(co, driver_fixture["q0"])

    adr = [model.joint(n).qposadr[0] for n in co]
    q_full_before = np.zeros(model.nq, dtype=np.float64)
    q_full_before[adr] = q_det
    before = gp.measure_grip_closure_residual(model, data, q_full_before)
    assert before.pos_error_m > 0.05
    assert before.ori_error_rad > 0.10

    q_proj = project_bundle_q_for_worker(model, data, q_det, co)
    q_full_after = np.zeros(model.nq, dtype=np.float64)
    q_full_after[adr] = q_proj
    after = gp.measure_grip_closure_residual(model, data, q_full_after)
    assert after.pos_error_m <= 5e-3
    assert after.ori_error_rad <= 5e-3


def test_project_bundle_q_for_worker_fails_closed_on_nonconvergence(
    driver_fixture: dict[str, Any],
) -> None:
    """Non-convergent projection raises ClosedLoopGripError instead of silent pass."""
    from src.tools.native_viewer_export.closed_loop_grip import (
        ClosedLoopGripError,
        project_bundle_q_for_worker,
    )

    model = driver_fixture["model"]
    data = driver_fixture["data"]
    co = driver_fixture["coord_order"]
    q_det = _detached_bundle_q(co, driver_fixture["q0"])

    with pytest.raises(ClosedLoopGripError, match="converge"):
        project_bundle_q_for_worker(
            model,
            data,
            q_det,
            co,
            config=gp.GripProjectionConfig(max_iters=1),
        )


def _stage_closed_loop_job(driver_fixture: dict[str, Any], tmp_path: Path) -> str:
    """Persist bundle + one detached frame; return the worker job path."""
    co = driver_fixture["coord_order"]
    q_det = _detached_bundle_q(co, driver_fixture["q0"])
    bundle: InputBundle = driver_fixture["bundle"]

    bundle_path = tmp_path / "bundle.npz"
    q_path = tmp_path / "q.npy"
    out_dir = tmp_path / "frames"
    out_dir.mkdir()
    bundle.save(bundle_path)
    np.save(q_path, np.stack([q_det], axis=0))

    job = WorkerJob(
        bundle_path=str(bundle_path),
        q_path=str(q_path),
        indices=[0],
        views=["face_on"],
        width=32,
        height=32,
        lookat_m=[0.0, 0.0, 0.9],
        distance_m=None,
        out_dir=str(out_dir),
        closed_loop_grip=True,
    )
    job_path = tmp_path / "job.json"
    job.dump(job_path)
    return str(job_path)


def _patch_dummy_renderer(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Make the worker build a capture-only renderer; return its capture dict.

    #16133: sibling suites (test_myosuite_engine) pop sys.modules["mujoco"]
    without restoring, so the object bound here at collection time can be
    stale by the time mujoco_worker.main does its late ``import mujoco``.
    Patch the module that import will actually resolve, not this file's
    binding, or the real Renderer runs and the test order-depends on xdist.
    """
    captured: dict[str, Any] = {}

    class _DummyRenderer:
        def __init__(self, model: Any, height: int, width: int) -> None:
            self.model = model
            self.scene = SimpleNamespace(
                ngeom=0,
                maxgeom=1000,
                geoms=[],
                skinvertadr=[0] * model.nskin,
                skinvertnum=[0] * model.nskin,
            )

        def update_scene(self, data: Any, camera: Any = None) -> None:
            res = gp.measure_grip_closure_residual(self.model, data)
            captured["pos_err"], captured["ori_err"] = (
                res.pos_error_m,
                res.ori_error_rad,
            )

        def render(self) -> np.ndarray:
            return np.zeros((32, 32, 3), dtype=np.uint8)

        def close(self) -> None:
            pass

    monkeypatch.setattr(importlib.import_module("mujoco"), "Renderer", _DummyRenderer)
    monkeypatch.setattr(
        mujoco_worker,
        "make_camera",
        lambda mj, view, j: SimpleNamespace(lookat=np.zeros(3)),
    )
    return captured


def test_mujoco_worker_projects_before_mj_forward_when_enabled(
    driver_fixture: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mujoco_worker projects q[k] before mj_forward when job.closed_loop_grip=True."""
    captured = _patch_dummy_renderer(monkeypatch)
    mujoco_worker.main(_stage_closed_loop_job(driver_fixture, tmp_path))

    assert captured["pos_err"] <= 5e-3
    assert captured["ori_err"] <= 5e-3


def test_renderer_patch_reaches_worker_after_stale_mujoco_swap(
    driver_fixture: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for #16133: survive a leaked sys.modules["mujoco"] swap.

    tests/engines/physics_engines/test_myosuite_engine.py pops
    sys.modules["mujoco"] without restoring it, so on an xdist worker that
    ran it first, the module object bound here at collection time is stale
    and mujoco_worker.main's late ``import mujoco`` resolves a different
    one. Swap in a pass-through stand-in to reproduce that order in-process.
    """
    stale = mujoco
    swap = ModuleType("mujoco")
    swap.__dict__.update(stale.__dict__)
    assert swap is not stale
    monkeypatch.setitem(sys.modules, "mujoco", swap)

    captured = _patch_dummy_renderer(monkeypatch)
    mujoco_worker.main(_stage_closed_loop_job(driver_fixture, tmp_path))

    assert captured["pos_err"] <= 5e-3
    assert captured["ori_err"] <= 5e-3
