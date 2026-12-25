"""Fail-closed 40-case wrist regression (Expert Panel th_c1d77e90703a; #15251, #16082).

4 exports x 5 phases x 2 wrists. Each export's settings come from its own
command line and run through the real MuJoCo worker loop; the wrists are
measured from the surfaces the worker hands the renderer (``wrist_fit``):
the canonical skinned body (``skinned_cc0``), whose forearm ends on a ring
rigid with the hand, and the sleeved skinned hands on the club. Every case
meets the Board's bar: 2 mm end to cuff and flush (ring and cuff planes
within 1 degree), with the panel's 2 mm joint gap and +-2 % forearm length.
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
from src.tools.native_viewer_export.closed_loop_grip import (  # noqa: E402
    DEFAULT_RIGHT_ARM_DOFS,
    closure_chain_dofs,
    seat_grip_closure,
)
from src.tools.native_viewer_export.modern_grip import (  # noqa: E402
    ensure_modern_grip_spec,
)

# one scene export of the driver model (~2 min) serves all 40 cases
pytestmark = [pytest.mark.unit, pytest.mark.headless_safe, pytest.mark.timeout(900)]

BUNDLE = (
    Path(__file__).resolve().parents[4]
    / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)
#: reference_q rows (1 ms) of the exporter's phase times for this bundle: top of
#: backswing, a quarter of the way to impact, impact (1.326 s), last sample.
PHASES = {"address": 0, "top": 1103, "early_downswing": 1159, "impact": 1326}
PHASES["follow_through"] = 1650
COMMON = "--bundle b.npz --swing driver --club Driver --engines mujoco --size 1280x720"
COMMON += " --fps 60 --speeds 1 --no-grid --out o --no-overlay"
CLI_EXPORTS = {
    "hands": "--views hands_closeup",
    "hands_closed_loop": "--views hands_closeup --closed-loop-grip",
    "ball_flight": "--views face_on --ball-flight",
}
#: The Board's bar (#16082): 2 mm end to cuff, flush to a degree.
LIMITS = wrist_fit.WristFitLimits(2e-3, 1.0, 0.02, 2e-3)
CASES = (len(CLI_EXPORTS) + 1) * len(PHASES) * 2
#: Frames of the swing sweep: every 1/60 s of the bundle's 1 ms reference rows.
SWEEP_STEP = 17


def _export_closed_loop() -> dict[str, bool]:
    """Each export's ``closed_loop_grip`` from its own command line."""
    parse = cli.build_parser().parse_args
    out = {
        name: cli.build_settings(parse(f"{COMMON} {extra}".split())).closed_loop_grip
        for name, extra in CLI_EXPORTS.items()
    }
    plan = SimpleNamespace(size=(1280, 720), speeds=(1.0,), impact_clip=False)
    forces = render_forces_showcase.settings_for(plan, "clean")  # type: ignore[arg-type]
    return {**out, "forces": forces.closed_loop_grip}


@pytest.fixture(scope="module")
def driver() -> dict[str, Any]:
    """The bundle's rendered scene, its phase poses and the drawn rest hands."""
    bundle = InputBundle.load(BUNDLE)
    assert len(bundle.reference_q) > max(PHASES.values())
    drawn = ensure_modern_grip_spec(bundle.spec_bytes)
    scene = mujoco_worker.build_scene_xml(bundle.spec_bytes, modern_grip=True)
    assert scene[1]["visual_layer"]["body_skin"]["wrists_blended"] == ["l", "r"]
    return {
        "bundle": bundle,
        "scene": scene,
        "spec": drawn,
        "rests": wrist_fit.hand_rests(json.loads(drawn)),
        "q": bundle.reference_q[list(PHASES.values())],
    }


def _render_export(
    driver: dict[str, Any], closed_loop: bool, tmp: Path, monkeypatch: Any
) -> list[dict[str, wrist_fit.WristFit]]:
    """Run the worker loop for one export; the wrists measured at each frame."""
    fits: list[dict[str, wrist_fit.WristFit]] = []

    class _Measure:  # stands in for mujoco.Renderer: measures what it is given
        def __init__(self, model: Any, height: int, width: int) -> None:
            self.model, self.scene = (
                model,
                SimpleNamespace(
                    ngeom=0,
                    maxgeom=1000,
                    skinvertadr=[0] * model.nskin,
                    skinvertnum=[0] * model.nskin,
                ),
            )

        def update_scene(self, data: Any, camera: Any = None) -> None:
            spec, rests = driver["spec"], driver["rests"]
            fits.append(wrist_fit.measure_wrists(self.model, data, spec, rests))

        def render(self) -> np.ndarray:
            return np.zeros((2, 2, 3), dtype=np.uint8)

        def close(self) -> None:
            """Nothing to release."""

    monkeypatch.setattr(importlib.import_module("mujoco"), "Renderer", _Measure)
    monkeypatch.setattr(
        mujoco_worker, "build_scene_xml", lambda *a, **k: driver["scene"]
    )
    camera = SimpleNamespace(lookat=np.zeros(3))
    monkeypatch.setattr(mujoco_worker, "make_camera", lambda *a: camera)
    (tmp / "frames").mkdir(parents=True)
    np.save(tmp / "q.npy", driver["q"])
    frames, view = list(range(len(PHASES))), (["face_on"], 2, 2, [0.0, 0.0, 0.9], None)
    job = WorkerJob(str(BUNDLE), str(tmp / "q.npy"), frames, *view, str(tmp / "frames"))
    job = WorkerJob(**{**vars(job), "closed_loop_grip": closed_loop})
    job.dump(tmp / "job.json")
    mujoco_worker.main(str(tmp / "job.json"))
    return fits


def test_forty_wrist_cases_meet_on_every_export(
    driver: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All 40 drawn wrists meet the bar on every export."""
    cases: dict[tuple[str, ...], wrist_fit.WristFit | None] = {}
    for export, closed_loop in _export_closed_loop().items():
        frames = _render_export(driver, closed_loop, tmp_path / export, monkeypatch)
        for position, phase in enumerate(PHASES):
            for side in ("lead", "trail"):
                fit = frames[position][side] if position < len(frames) else None
                cases[(export, phase, side)] = fit
    failures = wrist_fit.failed_cases(cases, CASES, LIMITS)
    assert not failures, "\n".join(failures)


def test_every_frame_of_the_swing_meets_the_bar(driver: dict[str, Any]) -> None:
    """Not only the five key frames: both wrists at every 1/60 s of the swing,
    seated as every export seats them."""
    bundle = driver["bundle"]
    model = mujoco.MjModel.from_xml_string(driver["scene"][0])
    data = mujoco.MjData(model)
    order = bundle.coordinate_order
    address = [int(model.joint(name).qposadr[0]) for name in order]
    rows = range(0, len(bundle.reference_q), SWEEP_STEP)
    cases: dict[tuple[str, ...], wrist_fit.WristFit | None] = {}
    for row in rows:
        q = seat_grip_closure(model, data, bundle.reference_q[row], order)
        data.qpos[address] = q
        mujoco.mj_forward(model, data)
        fits = wrist_fit.measure_wrists(model, data, driver["spec"], driver["rests"])
        for side, fit in fits.items():
            cases[(str(row), side)] = fit
    failures = wrist_fit.failed_cases(cases, 2 * len(rows), LIMITS)
    assert not failures, "\n".join(failures)


def test_seating_moves_only_the_trail_arm(driver: dict[str, Any]) -> None:
    """The closure branch of a right-handed golfer is exactly the right arm."""
    model = mujoco.MjModel.from_xml_string(driver["scene"][0])
    assert set(closure_chain_dofs(model)) == set(DEFAULT_RIGHT_ARM_DOFS)
    with pytest.raises(ValueError, match="no closure site"):
        closure_chain_dofs(model, site_b="missing_site")


def test_a_model_without_a_dual_grip_keeps_its_pose() -> None:
    xml = '<mujoco><worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody></mujoco>'
    model, q = mujoco.MjModel.from_xml_string(xml), np.array([0.3])
    seated = seat_grip_closure(model, mujoco.MjData(model), q, ("j",))
    assert seated is not q and np.array_equal(seated, q)
