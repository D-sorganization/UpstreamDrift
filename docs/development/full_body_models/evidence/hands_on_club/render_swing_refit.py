"""Refit and draw the whole driver swing on the skinned hands (#15251 item 3).

Usage, from the repository root, headless::

    MUJOCO_GL=egl PYTHONPATH=. python3 \\
        docs/development/full_body_models/evidence/hands_on_club/render_swing_refit.py

The swing is ``reference_q`` of ``trunk_visuals/driver_v2_bundle.npz``. Every
``STRIDE``-th frame and the four events are refitted from address to finish.
Written beside this script:

* ``swing_refit.png``: rows address, top, impact, finish; columns the golfer
  down the line and face on, then the hands face on and from above;
* ``swing_refit.gif``: the swing down the line and face on, slowed down;
* ``swing_refit_report.json``: how well the refit holds, including the
  trail wrist and elbow margins at every event against the #15329 gate.

Kinematic evidence only; it does not qualify forward dynamics.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import sys
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

from src.engines.physics_engines.mujoco.python.skinned_swing_refit import (  # noqa: E402
    SwingFrame,
    largest_coordinate_step,
    refit_arms_over_swing,
)
from src.shared.python.core.handedness import subject_handedness  # noqa: E402
from src.shared.python.model_appearance.hand_backends.swing_margins import (  # noqa: E402
    audit_swing_refit_margins,
)
from src.shared.python.model_appearance.hand_backends.trail_hand_qualification import (  # noqa: E402
    load_qualification_config,
)
from src.shared.python.motion_matching.execution.skinned_hand_wrists import (  # noqa: E402
    apply_skinned_hand_wrists,
)

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent / "trunk_visuals" / "driver_v2_bundle.npz"
#: Top and impact as ``trunk_visuals/receipt.json`` records them for this swing.
EVENT_RECEIPT = HERE.parent / "trunk_visuals" / "receipt.json"
STRIDE = 10  # frames of 1 ms between refitted samples
GIF_EVERY = 3  # samples between drawn frames
GIF_FRAME_MS = 80
MAX_WORKERS = 8
WIDTH, HEIGHT = 400, 500
#: (azimuth, elevation, distance m, aimed at the hands)
BODY_VIEWS = ((90, -10, 3.4, False), (0, -10, 3.4, False))
VIEWS = (*BODY_VIEWS, (0, -20, 0.7, True), (0, -80, 0.7, True))


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_swing() -> tuple[dict[str, Any], np.ndarray]:
    """The bundle's spec and its swing (frames by coordinates)."""
    with np.load(BUNDLE) as bundle:
        return json.loads(bytes(bundle["spec"])), bundle["reference_q"].astype(float)


def skinned_golfer(spec: Mapping[str, Any]) -> dict[str, Any]:
    """``spec`` with the skinned hands' wrists and the skinned body."""
    moved = apply_skinned_hand_wrists(spec)
    subject = {**moved["subject"], "body_visual_backend": "skinned_cc0"}
    return {**moved, "subject": subject}


def solve_frame(
    spec: Mapping[str, Any], golfer: Mapping[str, Any], q: np.ndarray
) -> SwingFrame:
    """One frame of a swing on ``spec`` refitted onto ``golfer``."""
    return refit_arms_over_swing(spec, golfer, [q.tolist()]).frames[0]


def _event_frames(
    raw: Mapping[str, int], phases: tuple[str, ...], last: int
) -> dict[str, int]:
    """Select one distinct frame per configured phase in chronological order."""
    if not isinstance(raw, Mapping) or set(raw) | {"finish"} != set(phases):
        raise ValueError(f"event frames must cover {phases}")
    indices = {"finish": last, **raw}
    events = {}
    previous = -1
    for phase in phases:
        index = indices[phase]
        if (
            type(index) is not int
            or not previous < index <= last
            or (phase == "finish" and index != last)
        ):
            raise ValueError(f"invalid or out-of-order frame for {phase}")
        events[phase] = index
        previous = index
    return events


def event_record(frame: int, solved: SwingFrame) -> dict[str, Any]:
    """Preserve the angles used in margin checks, including sub-degree breaches."""
    return {
        "frame": frame,
        "elbow_flexion_deg": dict(solved.elbow_flexion_deg),
        "joint_limit_margin_deg": dict(solved.joint_limit_margin_deg),
        "forearm_to_cuff_deg": {
            name: round(value, 2) + 0.0
            for name, value in solved.refit.forearm_to_cuff_deg.items()
        },
    }


class _Golfer:
    """The drawn model and its offscreen renderer."""

    def __init__(self, spec: Mapping[str, Any]) -> None:
        import mujoco

        from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
            export_full_body_mjcf,
        )
        from src.shared.python.model_appearance import document_from_dict
        from src.shared.python.model_appearance.defaults import default_document_dict

        appearance = {**default_document_dict(), "ball": {"enabled": False}}
        xml, _ = export_full_body_mjcf(
            json.dumps(spec).encode(), appearance=document_from_dict(appearance)
        )
        self._mujoco = mujoco
        self._model = mujoco.MjModel.from_xml_string(xml)
        self._data = mujoco.MjData(self._model)
        self._address = [
            int(self._model.jnt_qposadr[self._model.joint(name).id])
            for name in spec["coordinate_order"]
        ]
        self._renderer = mujoco.Renderer(self._model, HEIGHT, WIDTH)

    def draw(self, q: np.ndarray, views: tuple[tuple, ...]) -> np.ndarray:
        """The golfer at ``q``, one image per view, side by side."""
        self._data.qpos[self._address] = q
        self._mujoco.mj_forward(self._model, self._data)
        images = []
        for azimuth, elevation, distance, at_hands in views:
            camera = self._mujoco.MjvCamera()
            hands = self._data.site("native_closure_a").xpos
            camera.lookat[:] = hands if at_hands else self._data.subtree_com[0]
            camera.azimuth, camera.elevation = azimuth, elevation
            camera.distance = distance
            self._renderer.update_scene(self._data, camera=camera)
            images.append(self._renderer.render().copy())
        return np.hstack(images)


def _solve_all(
    spec: dict[str, Any],
    golfer: dict[str, Any],
    frames: np.ndarray,
    wanted: list[int],
) -> dict[int, SwingFrame]:
    """Refit the wanted frames; each solve is independent of the others."""
    workers = min(MAX_WORKERS, os.cpu_count() or 1)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        count = len(wanted)
        solved = pool.map(solve_frame, [spec] * count, [golfer] * count, frames[wanted])
        return dict(zip(wanted, solved, strict=True))


def _step(order: list[str], q: np.ndarray, sampled: list[int]) -> dict[str, Any]:
    step = largest_coordinate_step(order, q)
    return {
        "coordinate": step.coordinate,
        "from_frame": sampled[step.index],
        "step_deg": round(step.step_deg, 1),
    }


def main() -> None:
    """Refit the swing, draw it and write the report."""
    from PIL import Image

    spec, frames = load_swing()
    last = len(frames) - 1
    receipt = json.loads(EVENT_RECEIPT.read_text(encoding="utf-8"))
    gate = load_qualification_config().wrist_gate
    events = _event_frames(receipt["event_frames"], gate.swing_phases, last)
    sampled = list(range(0, last + 1, STRIDE))
    skinned = skinned_golfer(spec)
    solved = _solve_all(spec, skinned, frames, sorted({*sampled, *events.values()}))

    evidence = {
        "bundle_sha256": sha256(BUNDLE),
        "handedness": subject_handedness(skinned),
        "events": {name: event_record(i, solved[i]) for name, i in events.items()},
    }
    audit = audit_swing_refit_margins(evidence, gate)
    # Check the other arm and cuff readings before replacing either image.
    json.dumps(evidence, allow_nan=False)
    golfer = _Golfer(skinned)
    rows = [golfer.draw(solved[i].refit.q, VIEWS) for i in events.values()]
    sheet, movie = HERE / "swing_refit.png", HERE / "swing_refit.gif"
    Image.fromarray(np.vstack(rows)).save(sheet, optimize=True)
    drawn = [
        Image.fromarray(golfer.draw(solved[i].refit.q, BODY_VIEWS)).quantize(96)
        for i in sampled[::GIF_EVERY]
    ]
    drawn[0].save(
        movie, save_all=True, append_images=drawn[1:], duration=GIF_FRAME_MS, loop=0
    )

    order = list(spec["coordinate_order"])
    refits = [frame.refit for frame in solved.values()]
    report = {
        "issue": 15251,
        "evidence": "kinematic only; forward dynamics and marker residuals not assessed",
        **evidence,
        "trail_margin_audit": asdict(audit),
        "sampled_frames": {
            "first": sampled[0],
            "last": sampled[-1],
            "stride": STRIDE,
            "count": len(sampled),
        },
        "worst_club_carry_m": max(r.club_offset_m for r in refits),
        "worst_anchor_error_m": max(r.closure_m for r in refits),
        "least_anchor_error_before_m": min(r.closure_before_m for r in refits),
        "largest_step_source": _step(order, frames[sampled], sampled),
        "largest_step_refit": _step(
            order, np.array([solved[i].refit.q for i in sampled]), sampled
        ),
        "images_sha256": {path.name: sha256(path) for path in (sheet, movie)},
    }
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (HERE / "swing_refit_report.json").write_text(text, encoding="utf-8")
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
