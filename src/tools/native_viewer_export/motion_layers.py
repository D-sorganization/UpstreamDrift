"""Render motion-layer takes of a fitted swing, face-on and down the line (#18140).

``python -m src.tools.native_viewer_export.motion_layers BUNDLE OUT.mp4``
writes the video and a flagged ``OUT.npz`` replay beside it. The pose is
kinematic: the source joint coordinates on two clocks, never a simulation.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.engines.physics_engines.mujoco.python.body_skin_layer import (
    polish_skin_normals,
)
from src.engines.physics_engines.mujoco.python.motion_layer_rig import MujocoRig
from src.shared.python.golf_view_presets import (
    fit_distance_m,
    get_view_preset,
    mujoco_camera_params,
)
from src.shared.python.motion_layers import (
    REPLAY_NOTICE,
    LayerSplit,
    MotionLayerReplay,
    ReplayFrame,
    SourceSwing,
    Take,
    clearance_lines,
    preset_take,
    schedule,
    split_at,
)
from src.shared.python.motion_matching.same_input.bundle import InputBundle
from src.shared.python.swing_comparison import SwingMotion
from src.shared.python.swing_comparison.phase_sync import detect_phase_events
from src.shared.python.video_codec.mp4_writer import Mp4Writer
from src.tools.native_viewer_export.backends._scene_lighting import light_scene
from src.tools.native_viewer_export.backends.mujoco_worker import (
    build_scene_xml,
    grow_offscreen_buffer,
    load_scene_extent,
    widen_ground,
)

VIEWS = {"face_on": "Face-On", "down_the_line": "Down the Line"}
_PREFIX = "GolfSwing3D_Kinetic/"
THORAX = f"solid_reference:{_PREFIX}Hips and Torso Inputs/COMRod"
HEAD = f"{_PREFIX}Head"
CLUB = f"solid_reference:{_PREFIX}Club/Clubface Vector"
_INK, _MUTED, _WARN = (28, 34, 40), (92, 102, 112), (190, 60, 20)
_GHOST_ALPHA, _BAR, _REWIND_CUE_FRAMES = 0.38, 96, 12
_BALL_RADIUS_M = 0.021335


@dataclass(frozen=True)
class LayeredSwing:
    """A fitted golfer with its thorax split, clubhead mesh and event times."""

    rig: MujocoRig
    swing: SourceSwing
    split: LayerSplit
    club_head: str
    events: Mapping[str, float]
    ground_m: float | None

    @classmethod
    def from_bundle(cls, path: Path, scene: Path | None = None) -> LayeredSwing:
        """Load a same-input bundle and split its golfer at the thorax.

        ``scene`` is an MJCF already built from the bundle's model; without it
        the exporter's default scene is built.
        """
        bundle = InputBundle.load(path)
        if scene is None:
            built, _ = build_scene_xml(bundle.spec_bytes, modern_grip=True)
            xml = light_scene(built, None)
        else:
            xml = scene.read_text(encoding="utf-8")
        rig = MujocoRig.from_xml(xml, bundle.coordinate_order)
        times = np.arange(bundle.steps + 1) * bundle.dt_s
        swing = SourceSwing(times, bundle.reference_q, bundle.coordinate_order)
        split = split_at(rig.tree(), THORAX, keep_proximal=(HEAD,))
        m = rig.model
        heads = [
            m.geom(g).name
            for g in range(m.ngeom)
            if m.geom(g).name.endswith("_head")
            and m.body(m.geom_bodyid[g]).name in split.distal_bodies
        ]
        if len(heads) != 1:
            raise ValueError(f"expected one clubhead mesh, found {heads}")
        floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "visual_floor")
        ground = None if floor < 0 else float(m.geom_pos[floor][2])
        events = _events(rig, swing, heads[0])
        return cls(rig, swing, split, heads[0], events, ground)


def _events(rig: MujocoRig, swing: SourceSwing, club_head: str) -> dict[str, float]:
    """The six shared swing events, detected on the fitted motion."""
    head, wrist = [], []
    for q in swing.q:
        wrist.append(rig.body_poses(q)[CLUB][:3, 3])
        head.append(rig.mesh_points(club_head).mean(axis=0))
    motion = SwingMotion(
        swing.times_s, {"wrist": np.array(wrist)}, np.array(head), np.array(wrist)
    )
    return asdict(detect_phase_events(motion, lead_wrist="wrist"))


def default_takes(at: Mapping[str, float], freeze: str = "top") -> tuple[Take, ...]:
    """Full swing, then slow takes with one layer held at the ``freeze`` event."""
    held, top, delta, hit = at[freeze], at["top"], at["delta"], at["impact"]
    slow: dict[str, Any] = {"rate": 0.1, "freeze_s": held}
    late = top + 0.25 * (delta - top)
    return (
        preset_take("full", at["address"], at["finish"], rate=1.0, hold_start_s=0.7),
        preset_take("full", top, at["finish"], rate=0.2, hold_start_s=0.6),
        preset_take("arms", top, delta, **slow, hold_start_s=1.0, hold_end_s=1.2),
        preset_take("arms", top, delta, **slow, hold_start_s=0.8, hold_end_s=0.8),
        preset_take("arms", top, hit, **slow, hold_start_s=0.6, hold_end_s=1.4),
        preset_take("pivot", top, hit, **slow, hold_start_s=1.0, hold_end_s=1.4),
        Take(
            "Arms Lead, Pivot Mostly Held",
            (top, late),
            (top, delta),
            (delta - top) / 0.1,
            0.8,
            1.2,
            "The pivot plays its first quarter while the arms play to a level shaft.",
        ),
        preset_take("full", top, delta, **slow, hold_start_s=0.8, hold_end_s=1.0),
        preset_take("full", top, hit, **slow, hold_start_s=0.6, hold_end_s=1.6),
    )


def _studio(model: Any) -> None:
    """Pale backdrop and a quarter-metre floor grid, so the ghost stays readable."""
    widen_ground(model, load_scene_extent().ground_half_extent_m)
    for tex in range(model.ntex):
        start, channels = model.tex_adr[tex], model.tex_nchannel[tex]
        height, width = model.tex_height[tex], model.tex_width[tex]
        pixels = model.tex_data[start : start + height * width * channels]
        if model.tex_type[tex] == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            pixels.reshape(-1, channels)[:, :3] = (214, 221, 226)
        elif model.texture(tex).name == "tex_turf_plane":
            tile = pixels.reshape(height, width, channels)
            tile[..., :3] = 255
            tile[:4], tile[:, :4] = 205, 205
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "visual_floor")
    material = model.geom_matid[floor] if floor >= 0 else -1
    if material >= 0:
        model.mat_rgba[material] = (0.86, 0.88, 0.89, 1.0)
        model.mat_texrepeat[material] = (4, 4)


class SplitView:
    """Both camera views of a pose over a faint ghost of the source swing."""

    def __init__(
        self, golfer: LayeredSwing, q: np.ndarray, size: tuple[int, int]
    ) -> None:
        self._rig, model = golfer.rig, golfer.rig.model
        width, height = size[0] // len(VIEWS), size[1] - 2 * _BAR
        _studio(model)
        grow_offscreen_buffer(model, width, height)
        self._renderer = mujoco.Renderer(model, height, width, max_geom=4000)
        reached = []
        for row in q[:: max(1, len(q) // 60)]:
            poses = self._rig.body_poses(row).items()
            reached += [pose[:3, 3] for body, pose in poses if body != "world"]
            reached += list(self._rig.mesh_points(golfer.club_head)[::50])
        points = np.asarray(reached, dtype=np.float64)
        look = (np.min(points, axis=0) + np.max(points, axis=0)) / 2
        self._cameras = []
        for view in VIEWS:
            distance = fit_distance_m(
                get_view_preset(view), points, look, aspect=width / height, margin=0.05
            )
            camera = mujoco.MjvCamera()
            mujoco_camera_params(view, look, distance).apply_to(camera)
            self._cameras.append(camera)
        self._empty = self._shots(q[0], figure=False)

    def _shots(
        self,
        q: np.ndarray,
        ball_m: Sequence[float] | None = None,
        *,
        figure: bool = True,
    ) -> list[np.ndarray]:
        self._rig.pose(q)
        option, shots = mujoco.MjvOption(), []
        option.flags[mujoco.mjtVisFlag.mjVIS_SKIN] = figure
        scene = self._renderer.scene
        for camera in self._cameras:
            self._renderer.update_scene(self._rig.data, camera, option)
            polish_skin_normals(self._rig.model, scene)
            if not figure:
                for geom in scene.geoms[: scene.ngeom]:
                    geom.rgba[3] = float(geom.type == mujoco.mjtGeom.mjGEOM_PLANE)
            if ball_m is not None:
                mujoco.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.full(3, _BALL_RADIUS_M),
                    np.asarray(ball_m, float),
                    np.eye(3).ravel(),
                    np.ones(4, np.float32),
                )
                scene.ngeom += 1
            shots.append(self._renderer.render().copy())
        return shots

    def draw(
        self,
        q: np.ndarray,
        ghost_q: np.ndarray | None = None,
        ball_m: Sequence[float] | None = None,
    ) -> np.ndarray:
        """The views side by side; the ghost never covers the replayed golfer."""
        shots = self._shots(q, ball_m)
        if ghost_q is not None:
            layers = zip(shots, self._shots(ghost_q), self._empty, strict=True)
            shots = [_behind(*images) for images in layers]
        return np.hstack(shots)

    def close(self) -> None:
        """Release the offscreen renderer."""
        self._renderer.close()


def _behind(front: np.ndarray, ghost: np.ndarray, empty: np.ndarray) -> np.ndarray:
    """Blend a blue-grey ``ghost`` into the ``front`` pixels that show the scene."""
    base = empty.astype(np.int16)
    free = np.abs(front - base).max(axis=2) <= 6
    seen = free & (np.abs(ghost - base).max(axis=2) > 6)
    tone = ghost[seen].mean(axis=1, keepdims=True) * 0.5 + np.array([50, 80, 120])
    out = front.copy()
    out[seen] = (1 - _GHOST_ALPHA) * front[seen] + _GHOST_ALPHA * tone
    return out


def _clock_text(golfer: LayeredSwing, now: float, span: tuple[float, float]) -> str:
    near = min(golfer.events, key=lambda name: abs(golfer.events[name] - now))
    offset = (now - golfer.events["impact"]) * 1000
    place = f"{offset:+.0f} ms from impact"
    if abs(golfer.events[near] - now) < 5e-4:
        place = "level shaft" if near == "delta" else near
    return f"held at {place}" if span[0] == span[1] else place


@dataclass(frozen=True)
class _Caption:
    title: str
    note: str
    clocks: str
    checks: tuple[str, ...]
    ghost: bool
    rewound: bool

    def draw(self, image: np.ndarray) -> np.ndarray:
        """Header with the take and clocks, footer with the notice and checks."""
        height, width = image.shape[:2]
        canvas = Image.new("RGB", (width, height + 2 * _BAR), "white")
        canvas.paste(Image.fromarray(image), (0, _BAR))
        draw, foot, right = ImageDraw.Draw(canvas), height + _BAR, width - 24
        big, mid, small = (ImageFont.load_default(size) for size in (34, 27, 21))
        draw.text((24, 12), self.title, _INK, big)
        draw.text((24, 60), self.note, _MUTED, small)
        draw.text((right, 16), self.clocks, _INK, small, anchor="ra", align="right")
        for i, name in enumerate(VIEWS.values()):
            draw.text((24 + i * width // len(VIEWS), _BAR + 14), name, _INK, mid)
        if self.rewound:
            draw.text((right, _BAR + 14), "Rewind", _WARN, mid, anchor="ra")
        draw.line((width // 2, _BAR, width // 2, foot), "white", 3)
        draw.text((24, foot + 12), REPLAY_NOTICE, _INK, mid)
        if self.ghost:
            text = "Blue-grey ghost: source swing on the moving layer's clock"
            draw.text((24, foot + 56), text, _MUTED, small)
        for i, line in enumerate(self.checks):
            at = (right - 900 + 500 * (i % 2), foot + 16 + 38 * (i // 2))
            draw.text(at, line, _WARN if "WARNING" in line else _INK, small)
        return np.asarray(canvas)


def render_frames(
    golfer: LayeredSwing,
    takes: Sequence[Take],
    frames: Sequence[ReplayFrame],
    replay: MotionLayerReplay,
    *,
    size: tuple[int, int] = (1920, 1080),
    ball_m: Sequence[float] | None = None,
) -> Iterator[np.ndarray]:
    """RGB video frames. Without ``ball_m`` the ball line reads "not checked"."""
    q, grip = replay.arrays["q"], replay.arrays["grip_residual_m"]
    view = SplitView(golfer, q, size)
    try:
        for i, frame in enumerate(frames):
            take = takes[frame.take]
            now = frame.arm_time_s
            if take.arms[0] == take.arms[1]:
                now = frame.pivot_time_s
            ghost = frame.pivot_time_s != frame.arm_time_s
            struck = not ghost and now > golfer.events["impact"]
            image = view.draw(
                q[i],
                golfer.swing.at(now) if ghost else None,
                None if struck else ball_m,
            )
            golfer.rig.pose(q[i])
            club = golfer.rig.mesh_points(golfer.club_head)
            low = (
                None if golfer.ground_m is None else club[:, 2].min() - golfer.ground_m
            )
            gap = None
            if ball_m is not None and not struck:
                reach = np.linalg.norm(club - np.asarray(ball_m), axis=1).min()
                gap = max(0.0, float(reach) - _BALL_RADIUS_M)
            recent = frames[max(0, i - _REWIND_CUE_FRAMES + 1) : i + 1]
            yield _Caption(
                f"Take {frame.take + 1} of {len(takes)}: {take.label}",
                take.note,
                f"Pivot: {_clock_text(golfer, frame.pivot_time_s, take.pivot)}\n"
                f"Arms and club: {_clock_text(golfer, frame.arm_time_s, take.arms)}",
                clearance_lines(low, gap, float(grip[i])),
                ghost,
                any(f.hard_cut for f in recent),
            ).draw(image)
    finally:
        view.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Render the default takes of one bundle."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("bundle", type=Path, help="fitted same-input bundle (.npz)")
    parser.add_argument("out", type=Path, help="output video (.mp4)")
    parser.add_argument("--scene", type=Path, help="prebuilt MJCF of this model")
    parser.add_argument("--freeze", default="top", help="event that holds a layer")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--ball", type=float, nargs=3, help="ball centre in metres")
    parser.add_argument("--impact", type=float, help="measured impact time in seconds")
    args = parser.parse_args(argv)
    golfer = LayeredSwing.from_bundle(args.bundle, args.scene)
    if args.impact is not None:
        golfer = replace(golfer, events={**golfer.events, "impact": args.impact})
    if args.freeze not in golfer.events:
        parser.error(f"--freeze must be one of {', '.join(golfer.events)}")
    takes = default_takes(golfer.events, args.freeze)
    frames = schedule(takes, fps=args.fps)
    replay = MotionLayerReplay.build(
        golfer.swing, golfer.split, frames, golfer.rig.grip_residual_m
    )
    replay.save(args.out.with_suffix(".npz"))
    writer = Mp4Writer(args.out, args.fps, (1920, 1080))
    try:
        for image in render_frames(golfer, takes, frames, replay, ball_m=args.ball):
            writer.write(image[..., ::-1])
    finally:
        writer.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
