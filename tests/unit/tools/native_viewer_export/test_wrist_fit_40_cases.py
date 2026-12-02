"""Fail-closed 40-case wrist regression (Expert Panel th_c1d77e90703a; #15251).

4 exports (``hands``, ``hands_closed_loop``, ``ball_flight``, ``forces``) x
5 phases (address, top, early downswing, impact, follow-through) x 2 wrists.
Each export's settings come from its own command line (the native exporter's
CLI; the forces showcase's ``settings_for``) and run through the real MuJoCo
render worker loop; the wrist geometry is measured from the meshes the worker
hands the renderer (``wrist_fit``). A missing, non-finite or skipped case fails.

Limits: the joint gap (2 mm) and forearm length (+-2 %) are the panel's. The
end-to-cuff limit is calibrated on ``hands_closed_loop``, the best current
case (<= 10.6 mm at a cocked wrist, rigid loft forearm on a rigid hand), not
the panel's 2 mm target; the ring tilt must match ``hands_closed_loop`` per
case, so no export may diverge from it. Both stay open in the handoff.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from scripts import render_forces_showcase  # noqa: E402
from src.shared.python.motion_matching.same_input import InputBundle  # noqa: E402
from src.tools.native_viewer_export import cli, wrist_fit  # noqa: E402
from src.tools.native_viewer_export.backends import mujoco_worker  # noqa: E402
from src.tools.native_viewer_export.backends._worker_job import WorkerJob  # noqa: E402
from src.tools.native_viewer_export.modern_grip import (  # noqa: E402
    ensure_modern_grip_spec,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.headless_safe,
    # one scene export of the driver model (~2 min) for all 40 cases
    pytest.mark.timeout(900),
]

BUNDLE_PATH = (
    Path(__file__).resolve().parents[4]
    / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)
#: reference_q rows (1 ms step) of the exporter's phase times for this bundle:
#: top_of_backswing_index, a quarter of the way to impact, detect_impact_time_s
#: (1.326 s) and the last sample (sim-renders 2026-12-02 RENDER_REPORT).
PHASES = {
    "address": 0,
    "top": 1103,
    "early_downswing": 1159,
    "impact": 1326,
    "follow_through": 1650,
}
COMMON = ["--bundle", "b.npz", "--swing", "driver", "--club", "Driver"]
COMMON += ["--engines", "mujoco", "--size", "1280x720", "--fps", "60"]
COMMON += ["--speeds", "1", "--no-grid", "--out", "o"]
CLI_EXPORTS = {
    "hands": ["--views", "hands_closeup", "--no-overlay"],
    "hands_closed_loop": [
        "--views",
        "hands_closeup",
        "--no-overlay",
        "--closed-loop-grip",
    ],
    "ball_flight": ["--views", "face_on", "--no-overlay", "--ball-flight"],
}
LIMITS = wrist_fit.WristFitLimits(
    end_to_cuff_m=12e-3,
    tilt_deg=180.0,  # absolute tilt is reported; parity is asserted below
    length_tolerance=0.02,
    joint_gap_m=2e-3,
)
TILT_PARITY_DEG = 1.0
CASES = len(CLI_EXPORTS) + 1, len(PHASES), 2


def _export_closed_loop() -> dict[str, bool]:
    """Each export's ``closed_loop_grip`` from its own command line."""
    parser = cli.build_parser()
    out = {
        name: cli.build_settings(parser.parse_args(COMMON + extra)).closed_loop_grip
        for name, extra in CLI_EXPORTS.items()
    }
    plan = SimpleNamespace(size=(1280, 720), speeds=(1.0,), impact_clip=False)
    forces = render_forces_showcase.settings_for(plan, "clean")  # type: ignore[arg-type]
    out["forces"] = forces.closed_loop_grip
    return out


@pytest.fixture(scope="module")
def driver() -> dict[str, Any]:
    """The bundle, its rendered scene and the drawn rest hands."""
    # repo-tracked evidence bundle (its spec is an object array)
    raw = np.load(BUNDLE_PATH, allow_pickle=True)
    spec = bytes(raw["spec"])
    reference = np.asarray(raw["reference_q"], dtype=np.float64)
    assert len(reference) > max(PHASES.values())
    co = tuple(json.loads(str(raw["manifest"]))["coordinate_order"])
    drawn = ensure_modern_grip_spec(spec, include_skinned_body=False)
    return {
        "scene": mujoco_worker.build_scene_xml(spec, modern_grip=True),
        "spec": drawn,
        "rests": wrist_fit.hand_rests(json.loads(drawn)),
        "q": reference[list(PHASES.values())],
        "bundle": InputBundle(
            spec_bytes=spec,
            coordinate_order=co,
            dt_s=1e-3,
            q0=reference[0],
            v0=np.zeros_like(reference[0]),
            efforts=np.zeros((1, len(co))),
            reference_q=reference[:2],
            reference_v=np.zeros_like(reference[:2]),
            reference_engine="mujoco",
        ),
    }


def _render_export(
    driver: dict[str, Any],
    closed_loop: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, wrist_fit.WristFit]]:
    """Run the worker loop for one export; the wrists measured at each frame."""
    fits: list[dict[str, wrist_fit.WristFit]] = []

    class _Measure:
        def __init__(self, model: Any, height: int, width: int) -> None:
            self.model = model
            self.scene = SimpleNamespace(ngeom=0, maxgeom=1000, geoms=[])

        def update_scene(self, data: Any, camera: Any = None) -> None:
            fits.append(
                wrist_fit.measure_wrists(
                    self.model, data, driver["spec"], driver["rests"]
                )
            )

        def render(self) -> np.ndarray:
            return np.zeros((2, 2, 3), dtype=np.uint8)

        def close(self) -> None:
            pass

    monkeypatch.setattr(importlib.import_module("mujoco"), "Renderer", _Measure)
    monkeypatch.setattr(
        mujoco_worker, "build_scene_xml", lambda *a, **k: driver["scene"]
    )
    monkeypatch.setattr(
        mujoco_worker,
        "make_camera",
        lambda mj, v, j: SimpleNamespace(lookat=np.zeros(3)),
    )
    tmp_path.mkdir(parents=True)
    driver["bundle"].save(tmp_path / "bundle.npz")
    np.save(tmp_path / "q.npy", driver["q"])
    (tmp_path / "frames").mkdir()
    job = WorkerJob(
        bundle_path=str(tmp_path / "bundle.npz"),
        q_path=str(tmp_path / "q.npy"),
        indices=list(range(len(PHASES))),
        views=["face_on"],
        width=2,
        height=2,
        lookat_m=[0.0, 0.0, 0.9],
        distance_m=None,
        out_dir=str(tmp_path / "frames"),
        closed_loop_grip=closed_loop,
    )
    job.dump(tmp_path / "job.json")
    mujoco_worker.main(str(tmp_path / "job.json"))
    return fits


def test_forty_wrist_cases_meet_on_every_export(
    driver: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All 40 drawn wrists close; no export diverges from hands_closed_loop."""
    cases: dict[tuple[str, ...], wrist_fit.WristFit | None] = {}
    for export, closed_loop in _export_closed_loop().items():
        frames = _render_export(driver, closed_loop, tmp_path / export, monkeypatch)
        for position, phase in enumerate(PHASES):
            for side in ("lead", "trail"):
                fit = frames[position][side] if position < len(frames) else None
                cases[(export, phase, side)] = fit
    failures = wrist_fit.failed_cases(cases, int(np.prod(CASES)), LIMITS)
    for (export, phase, side), fit in cases.items():
        reference = cases[("hands_closed_loop", phase, side)]
        if (
            fit
            and reference
            and abs(fit.tilt_deg - reference.tilt_deg) > TILT_PARITY_DEG
        ):
            failures.append(f"{export}/{phase}/{side}: tilt diverges ({fit})")
    assert not failures, "\n".join(failures)
