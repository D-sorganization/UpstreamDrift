"""Strict exports write the per-frame telemetry sidecar from the real frame loop (#16109).

The #16104 review found ``write_telemetry_sidecar`` had zero production callers.
Item 4 wires it into ``native_viewer_export``'s actual MuJoCo render loop: the
sidecar records the post-projection grip-closure residual (the pose the frames
were rendered at), not the unprojected bundle input, and only a strict export
asks for it. The acceptance test runs the real worker entry point
(``mujoco_worker.main``) on the driver bundle, stubbing only the GL renderer.
"""

from __future__ import annotations

import importlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from src.tools.native_viewer_export.backends import (  # noqa: E402
    _subprocess,
    mujoco_worker,
)
from src.tools.native_viewer_export.backends._worker_job import WorkerJob  # noqa: E402
from src.tools.native_viewer_export.core import ExportSettings, SwingInput  # noqa: E402
from src.tools.native_viewer_export.runner import ExportJob, run_export  # noqa: E402
from src.tools.native_viewer_export.swing_planes import PlaneOverlaySettings  # noqa: E402
from src.tools.qc_gates.strict_wiring import (  # noqa: E402
    StrictWiringConfig,
    verify_strict_wiring,
)
from tests.unit.tools.native_viewer_export.test_e2e_grip_projection_16082 import (  # noqa: E402
    _detached_bundle_q,
)
from tests.unit.tools.native_viewer_export.test_runner_cli import (  # noqa: E402
    _Backend,
    _bundle,
    _Writer,
)
from tests.unit.tools.native_viewer_export.test_strict_wiring_entry_point_16109 import (  # noqa: E402
    _modern_bundle,
    _saved,
    _settings,
    _strict_pass_wiring,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

CLOSED_LOOP_TOL = 5e-3  # #16082 DEFAULT_POS_TOL_M / DEFAULT_ORI_TOL_RAD


@pytest.fixture(scope="module")
def driver_ctx() -> dict[str, Any]:
    """Real driver-bundle input bundle for the worker frame loop (#16082 fixture)."""
    from src.shared.python.motion_matching.same_input import InputBundle

    raw = np.load(
        Path(__file__).resolve().parents[4]
        / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz",
        allow_pickle=True,
    )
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
    return {"model": model, "data": data, "bundle": bundle, "coord_order": co, "q0": q0}


class _DummyRenderer:
    """Headless stand-in for ``mujoco.Renderer`` (the GL layer only)."""

    def __init__(self, model: Any, height: int, width: int) -> None:
        self.model = model
        self.scene = SimpleNamespace(ngeom=0, maxgeom=1000, geoms=[])

    def update_scene(self, data: Any, camera: Any = None) -> None:
        pass

    def render(self) -> np.ndarray:
        return np.zeros((32, 32, 3), dtype=np.uint8)

    def close(self) -> None:
        pass


def _run_worker(
    driver_ctx: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    telemetry_path: Path | None,
    flags: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Run the real MuJoCo worker over address / detached / address frames."""
    bundle: Any = driver_ctx["bundle"]
    q0 = driver_ctx["q0"]
    co = driver_ctx["coord_order"]
    q_det = _detached_bundle_q(co, q0)
    bundle_path = tmp_path / "bundle.npz"
    q_path = tmp_path / "q.npy"
    out_dir = tmp_path / "frames"
    out_dir.mkdir()
    bundle.save(bundle_path)
    np.save(q_path, np.stack([q0, q_det, q0]))
    job = WorkerJob(
        bundle_path=str(bundle_path),
        q_path=str(q_path),
        indices=[0, 1, 2],
        views=["face_on"],
        width=32,
        height=32,
        lookat_m=[0.0, 0.0, 0.9],
        distance_m=None,
        out_dir=str(out_dir),
        closed_loop_grip=True,
        telemetry_path=str(telemetry_path) if telemetry_path else None,
        strict_wiring_flags=flags,
    )
    job_path = tmp_path / "job.json"
    job.dump(job_path)
    # mujoco_worker.main does its ``import mujoco`` at call time, so the dummy has
    # to land on the module that import resolves. This file's module-level binding
    # can be stale by then: a sibling suite clears sys.modules["mujoco"] without
    # restoring it (#16133), and patching the stale object lets the real Renderer
    # run and reject the make_camera stub, making this file order-dependent on
    # xdist shard composition instead of on the code it tests.
    monkeypatch.setattr(importlib.import_module("mujoco"), "Renderer", _DummyRenderer)
    monkeypatch.setattr(
        mujoco_worker,
        "make_camera",
        lambda mj, view, j: SimpleNamespace(lookat=np.zeros(3)),
    )
    mujoco_worker.main(str(job_path))
    if telemetry_path is None:
        return None
    return json.loads(telemetry_path.read_text(encoding="utf-8"))


@pytest.mark.timeout(
    180
)  # real MuJoCo model build + 3 closure projections (CI default 60 s)
def test_strict_export_frame_loop_writes_telemetry_sidecar(
    driver_ctx: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Acceptance (#16109 item 4): the real export loop records per-frame telemetry.

    Red on #16104's merged head: nothing in the export path called
    ``write_telemetry_sidecar``, so the sidecar did not exist. The detached
    middle frame discriminates the recorded quantity: it was rendered from the
    *projected* pose, so its residual sits at closure tolerance, not at the
    unprojected input's ~0.15 m / rad (#16114 seam).
    """
    flags = {"strict_wiring": True, "hand_backend": "skinned_human"}
    sidecar = tmp_path / "driver_mujoco_telemetry.json"
    payload = _run_worker(
        driver_ctx, tmp_path, monkeypatch, telemetry_path=sidecar, flags=flags
    )
    assert payload is not None
    assert payload["schema_version"] == "qc_telemetry.v1"
    assert payload["frame_count"] == 3
    frames = payload["frames"]
    assert [f["frame_index"] for f in frames] == [0, 1, 2]
    assert [f["t_s"] for f in frames] == pytest.approx([k / 60.0 for k in range(3)])
    for frame in frames:
        assert frame["pos_error_m"] <= CLOSED_LOOP_TOL
        assert frame["ori_error_rad"] <= CLOSED_LOOP_TOL
        assert frame["isp_valid"] is True
        assert frame["strict_wiring_flags"] == flags


@pytest.mark.timeout(180)  # same live fixture; see the acceptance test note
def test_non_strict_export_writes_no_telemetry_sidecar(
    driver_ctx: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a telemetry seam on the job the worker renders but records nothing."""
    out = _run_worker(
        driver_ctx, tmp_path, monkeypatch, telemetry_path=None, flags=None
    )
    assert out is None
    assert not list(tmp_path.glob("*telemetry*.json"))


@pytest.mark.timeout(180)  # same live fixture; see the acceptance test note
def test_renderer_patch_reaches_worker_after_stale_mujoco_swap(
    driver_ctx: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (#16133 defect class): survive a leaked ``sys.modules["mujoco"]`` swap.

    ``tests/engines/physics_engines/test_myosuite_engine.py`` clears
    ``sys.modules["mujoco"]`` in its ``finally`` clause instead of restoring the
    module it replaced, so on an xdist worker that ran it first,
    ``mujoco_worker.main``'s late ``import mujoco`` resolves a different module
    object than the one this file bound at collection time. The dummy renderer has
    to reach the object that import will actually resolve: if it lands on the stale
    binding the real ``mujoco.Renderer`` runs and rejects the ``make_camera`` stub
    with ``TypeError: '<' not supported between instances of
    'types.SimpleNamespace' and 'int'``, which made this file order-dependent on
    shard composition rather than on the code it tests.
    """
    stale = mujoco
    swap = ModuleType("mujoco")
    swap.__dict__.update(stale.__dict__)
    assert swap is not stale
    monkeypatch.setitem(sys.modules, "mujoco", swap)

    sidecar = tmp_path / "swapped_driver_mujoco_telemetry.json"
    payload = _run_worker(
        driver_ctx,
        tmp_path,
        monkeypatch,
        telemetry_path=sidecar,
        flags={"strict_wiring": True, "hand_backend": "skinned_human"},
    )
    assert payload is not None
    assert payload["frame_count"] == 3
    assert [f["frame_index"] for f in payload["frames"]] == [0, 1, 2]


def test_stage_job_stages_the_telemetry_seam(tmp_path: Path) -> None:
    """``stage_job`` carries the strict seam into the worker's job description."""
    bundle = _bundle()
    swing = SwingInput(bundle, bundle.reference_q, "s", "Driver", "mujoco")
    sidecar = tmp_path / "t.json"
    settings = ExportSettings(
        views=("face_on",),
        multiview=False,
        telemetry_path=sidecar,
        strict_wiring_flags={"strict_wiring": True},
    )
    work = tmp_path / "w"
    work.mkdir()
    job = _subprocess.stage_job(swing, settings, [0], None, work)
    assert job.telemetry_path == str(sidecar)
    assert job.strict_wiring_flags == {"strict_wiring": True}
    assert job.frame_times_s == [0.0]  # swing.time_s(0), not the video clock
    job_path = work / "job.json"
    job.dump(job_path)
    reloaded = WorkerJob.load(job_path)
    assert reloaded.telemetry_path == str(sidecar)
    assert reloaded.strict_wiring_flags == {"strict_wiring": True}

    work2 = tmp_path / "w2"
    work2.mkdir()
    plain = _subprocess.stage_job(
        swing,
        replace(settings, telemetry_path=None, strict_wiring_flags=None),
        [0],
        None,
        work2,
    )
    assert plain.telemetry_path is None and plain.strict_wiring_flags is None
    assert plain.frame_times_s is None


def test_run_export_requests_sidecar_only_for_strict_mujoco(tmp_path: Path) -> None:
    """The gate hands telemetry to the MuJoCo frame loop; other runs stay unchanged."""

    def _capture(engine: str) -> list[ExportSettings]:
        subdir = tmp_path / engine
        subdir.mkdir()
        backend = _Backend(engine)
        run_export(
            ExportJob(
                _saved(subdir, _modern_bundle()),
                tmp_path / f"o_{engine}",
                "d",
                "Driver",
                (engine,),
            ),
            _settings(swing_planes=PlaneOverlaySettings(), speeds=(1.0, 0.5)),
            lambda _e: backend,
            lambda swing, engine_: (None, (0.5, 0.0, 0.9)),
            _Writer,
            wiring=_strict_pass_wiring(),
        )
        return [s for (_sw, s, _ov) in backend.swings]

    seen = _capture("mujoco")
    assert len(seen) == 2  # one render pass per clip plan
    assert seen[0].telemetry_path is not None
    assert Path(seen[0].telemetry_path).name == "d_mujoco_telemetry.json"
    assert seen[0].strict_wiring_flags is not None
    assert seen[0].strict_wiring_flags["hand_backend"] == "skinned_human"
    # one sidecar per export run: later plans do not re-record it
    assert seen[1].telemetry_path is None
    assert seen[1].strict_wiring_flags is None

    other = _capture("drake")
    assert all(s.telemetry_path is None for s in other)


def test_export_without_wiring_leaves_the_seam_closed(tmp_path: Path) -> None:
    backend = _Backend("mujoco")
    out_dir = tmp_path / "nw"
    out_dir.mkdir()
    run_export(
        ExportJob(
            _saved(out_dir, _bundle()),
            tmp_path / "o_nw",
            "d",
            "Driver",
            ("mujoco",),
        ),
        _settings(),
        lambda _e: backend,
        lambda swing, engine: (None, (0.5, 0.0, 0.9)),
        _Writer,
    )
    settings = [s for (_sw, s, _ov) in backend.swings][0]
    assert settings.telemetry_path is None
    assert settings.strict_wiring_flags is None


def test_qc_gates_package_exposes_the_sidecar_api() -> None:
    """Item 4 also ships ``src/tools/qc_gates/__init__.py`` (the package facade)."""
    import src.tools.qc_gates as qc_gates

    assert qc_gates.write_telemetry_sidecar is not None
    assert qc_gates.FrameTelemetryRecord is not None
    assert set(qc_gates.__all__) >= {
        "ExporterWiring",
        "verify_export_wiring",
        "write_telemetry_sidecar",
    }


def test_report_to_flags_reports_observed_wiring() -> None:
    """Flags carry the observed wiring, never config defaults (#16109 defect class)."""
    report = verify_strict_wiring(
        StrictWiringConfig(strict_wiring=False),
        spec={
            "subject": {"hand_visual_backend": "skinned_human"},
            "spec_revision": {"configuration": "skinned_hand_wrists"},
        },
        hand_load_objective="min_cancellation",
        isp_scene=object(),
        isp_3d_overlay=True,
        rnea_checker=lambda: object(),
    )
    flags = report.to_flags()
    assert flags["strict_wiring"] is False
    assert flags["hand_backend"] == "skinned_human"
    assert flags["hand_load_objective"] == "min_cancellation"
    assert flags["pinocchio_rnea_available"] is True


def test_export_settings_validate_the_telemetry_seam() -> None:
    with pytest.raises(TypeError, match="telemetry_path"):
        ExportSettings(telemetry_path=3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strict_wiring_flags"):
        ExportSettings(strict_wiring_flags="strict")  # type: ignore[arg-type]
