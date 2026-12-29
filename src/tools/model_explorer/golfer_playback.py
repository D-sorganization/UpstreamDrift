"""Play a joint-space run back on the shared-appearance golfer (#12915).

Qt-free: :class:`GolferPlayback` renders any :class:`PoseFrameSource` frame
with MuJoCo's offscreen renderer on the full-body model exported with the
shared appearance document (body segments, garments, head, club meshes,
ground and sky), the same scene ``native_viewer_export`` films. Results from
engines without a Windows build (Drake, Pinocchio) and from OpenSim are
replayed here from their stored ``q``; the source's ``playback_label`` says
so. :func:`results_time_series` gives the plotted channels (joint angles and
club-head speed) and video export goes through the one shared writer,
``motion_matching.export.write_video_frames``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.golf_view_presets.presets import VIEW_ORDER
from src.shared.python.logging_pkg.logging_config import get_logger
from src.tools.model_explorer.playback_view import (
    DEFAULT_LOOKAT_M,
    MIN_RENDER_PX,
    load_camera_distances,
    load_view_settings,
    playback_lookat,
)
from src.tools.model_explorer.pose_results import PoseFrameSource, ResultsSchemaError
from src.tools.model_explorer.shaft_summary import (
    format_shaft_label,
    summarize_open_swing_shaft,
)

__all__ = [
    "CLUB_HEAD_SPEED",
    "DEFAULT_LOOKAT_M",
    "DEFAULT_SIZE",
    "GeomTrack",
    "GolferPlayback",
    "TimeSeries",
    "build_golfer_scene_xml",
    "golfer_scene_inputs",
    "results_time_series",
    "spec_summary",
]

DEFAULT_SIZE = (960, 540)
CLUB_HEAD_SPEED = "Club-head speed"
_MPS_TO_MPH = 2.2369362920544
logger = get_logger(__name__)


@dataclass(frozen=True)
class GeomTrack:
    """World pose of one model geom at every run sample (#16382).

    ``pos_m`` is (T, 3), ``mat`` (T, 3, 3) and ``aabb`` the geom's local
    bounding box ``(cx, cy, cz, hx, hy, hz)``.
    """

    geom_id: int
    pos_m: NDArray[np.float64]
    mat: NDArray[np.float64]
    aabb: NDArray[np.float64]


@dataclass(frozen=True)
class TimeSeries:
    """One plotted channel: ``values`` sampled at the source ``time_s``."""

    name: str
    unit: str
    values: NDArray[np.float64]


def _free_camera_type(mj: Any) -> Any:
    """Return MuJoCo's free-camera enum value from the ``mujoco`` module."""
    camera_types = mj.mjtCamera
    return camera_types.mjCAMERA_FREE


def _translational(spec: dict[str, Any]) -> set[str]:
    """Coordinates driven by a prismatic primitive (``Px``/``Py``/``Pz``)."""
    names: set[str] = set()
    for joint in spec.get("joints", []):
        for primitive in joint.get("primitives", []):
            if str(primitive.get("primitive", "")).startswith("P"):
                names.add(str(primitive.get("coordinate")))
    return names


def _club_head_speed(source: PoseFrameSource) -> TimeSeries | None:
    """Face-centre speed (mph) from MuJoCo FK, or ``None`` without a club.

    Uses the repository's one club-head measurement point, the rendered face
    centre carried by the spec ``Clubhead`` frame (``club_face_target``).
    """
    try:
        from src.engines.physics_engines.mujoco.python.overlay_source import (
            MujocoOverlaySource,
        )
        from src.shared.python.motion_matching.club_face_target import (
            FACE_FRAME,
            face_centre_in_frame,
            face_centre_path,
        )

        centre = face_centre_in_frame(source.spec)
        fk = MujocoOverlaySource(source.spec_bytes)
    except (ImportError, KeyError, ValueError) as exc:
        logger.info("club-head speed unavailable: %s", exc)
        return None
    names = source.coordinate_order
    poses = np.array(
        [
            fk.frame_poses(dict(zip(names, map(float, row), strict=True)))[FACE_FRAME]
            for row in source.q
        ],
        dtype=float,
    )
    head = face_centre_path(poses[:, :3, :3], poses[:, :3, 3], centre)
    velocity = np.gradient(head, source.time_s, axis=0)
    speed = np.linalg.norm(velocity, axis=1) * _MPS_TO_MPH
    return TimeSeries(CLUB_HEAD_SPEED, "mph", np.asarray(speed, dtype=float))


def results_time_series(
    source: PoseFrameSource, *, with_club: bool = True
) -> dict[str, TimeSeries]:
    """Plot channels of ``source``: club-head speed first, then every joint.

    Rotational coordinates are reported in degrees and translational ones in
    metres. Club-head speed is omitted when the specification has no club or
    MuJoCo is unavailable. Postcondition: every series has
    ``source.frame_count`` samples.
    """
    series: dict[str, TimeSeries] = {}
    if with_club:
        club = _club_head_speed(source)
        if club is not None:
            series[club.name] = club
    linear = _translational(source.spec)
    for column, name in enumerate(source.coordinate_order):
        values = source.q[:, column]
        if name in linear:
            series[name] = TimeSeries(name, "m", values.copy())
        else:
            series[name] = TimeSeries(name, "deg", np.degrees(values))
    return series


def build_golfer_scene_xml(source: PoseFrameSource) -> str:
    """MJCF of the golfer for ``source``: the slow, GL-free part of a load."""
    from src.tools.native_viewer_export.backends.mujoco_worker import (
        build_scene_xml,
    )

    xml, _ = build_scene_xml(source.spec_bytes)
    return xml


def golfer_scene_inputs(source: PoseFrameSource) -> dict[str, bytes]:
    """Every caller input of :func:`build_golfer_scene_xml` (the cache key).

    The appearance document and the contact-sphere switch are the builder's
    defaults; they are part of the key so a changed default misses.
    """
    from src.tools.native_viewer_export.backends.mujoco_worker import APPEARANCE

    document = json.dumps(APPEARANCE, sort_keys=True, default=str).encode()
    builder = b"mujoco_worker.build_scene_xml;show_contact_spheres=False"
    return {"builder": builder, "spec": source.spec_bytes, "appearance": document}


def _check_size(width: int, height: int) -> None:
    if width < MIN_RENDER_PX or height < MIN_RENDER_PX:
        raise ValueError(
            f"frame size must be at least {MIN_RENDER_PX}x{MIN_RENDER_PX}, "
            f"got {(width, height)}"
        )


class GolferPlayback:
    """Offscreen MuJoCo renders of a run on the shared-appearance golfer.

    Raises ``ImportError`` without MuJoCo and :class:`ResultsSchemaError`
    when a run coordinate has no joint in the exported model. A prebuilt
    ``scene_xml`` skips the build; create it on the thread that renders.
    """

    def __init__(
        self,
        source: PoseFrameSource,
        size: tuple[int, int] = DEFAULT_SIZE,
        *,
        scene_xml: str | None = None,
    ) -> None:
        width, height = size
        _check_size(width, height)
        import mujoco

        from src.tools.native_viewer_export.backends.mujoco_worker import (
            grow_offscreen_buffer,
            load_scene_extent,
            widen_ground,
        )

        self._mj = mujoco
        self.source = source
        self.size = (int(width), int(height))
        xml = scene_xml if scene_xml is not None else build_golfer_scene_xml(source)
        self._model = mujoco.MjModel.from_xml_string(xml)
        grow_offscreen_buffer(self._model, *self.size)
        # the export's turf reaches past a drive, so a ball flight lands on it
        widen_ground(self._model, load_scene_extent().ground_half_extent_m)
        self._data = mujoco.MjData(self._model)
        self._qpos_adr = self._address_map(source)
        self._renderer: Any = mujoco.Renderer(self._model, self.size[1], self.size[0])
        self._distances = load_camera_distances()
        self._camera = mujoco.MjvCamera()
        #: ball-to-feet point behind views look along; ``None`` keeps the preset
        self._behind_anchor_m: tuple[float, float, float] | None = None
        #: the look-at :attr:`view` last gave the camera; 2D overlays project with it
        self._lookat_m: tuple[float, float, float] = DEFAULT_LOOKAT_M
        self.view = load_view_settings().default_view
        #: called as ``scene_hook(scene, index)`` after the scene is posed, to
        #: add render-only geoms (the decorative ball); never touches the model
        self.scene_hook: Callable[[Any, int], None] | None = None

    def _address_map(self, source: PoseFrameSource) -> list[int]:
        addresses: list[int] = []
        for name in source.coordinate_order:
            try:
                addresses.append(int(self._model.joint(name).qposadr[0]))
            except KeyError as exc:
                raise ResultsSchemaError(
                    source.path,
                    "coordinate_order",
                    f"coordinate {name!r} has no joint in the golfer model",
                ) from exc
        return addresses

    @property
    def view(self) -> str:
        """Camera preset name the golfer is rendered from."""
        return self._view

    @view.setter
    def view(self, name: str) -> None:
        """Camera preset name; one of ``VIEW_ORDER``."""
        if name not in VIEW_ORDER:
            raise ValueError(f"unknown view {name!r}; expected one of {VIEW_ORDER}")
        from src.shared.python.golf_view_presets.adapters import (
            mujoco_camera_params,
        )

        self._lookat_m = playback_lookat(name, self._behind_anchor_m)
        params = mujoco_camera_params(name, self._lookat_m, self._distances.get(name))
        cam = self._camera
        cam.type = _free_camera_type(self._mj)
        params.apply_to(cam)
        self._view = name

    @property
    def lookat_m(self) -> tuple[float, float, float]:
        """The look-at the current view aimed the camera at.

        A 2D overlay drawn on top of the render must project with this, not
        with the preset look-at: for behind views the two differ by the run's
        ball-to-feet anchor (#15538).
        """
        return self._lookat_m

    @property
    def behind_anchor_m(self) -> tuple[float, float, float] | None:
        """Point midway ball-to-feet that behind views look along, if known."""
        return self._behind_anchor_m

    @behind_anchor_m.setter
    def behind_anchor_m(self, anchor: tuple[float, float, float] | None) -> None:
        """Set the anchor (finite 3-vector or ``None``) and re-aim the camera."""
        if anchor is not None:
            point = np.asarray(anchor, float)
            if point.shape != (3,) or not np.all(np.isfinite(point)):
                raise ValueError(f"anchor must be a finite 3-vector, got {anchor!r}")
            anchor = (float(point[0]), float(point[1]), float(point[2]))
        self._behind_anchor_m = anchor
        self.view = self._view

    def resize(self, width: int, height: int) -> None:
        """Render at ``width`` x ``height`` from now on (GUI thread only).

        Rebuilds the MuJoCo renderer only when the size changes; the scene,
        camera and anchor are kept. ``ValueError`` below the minimum edge.
        """
        _check_size(width, height)
        size = (int(width), int(height))
        if size == self.size or self._renderer is None:
            return
        from src.tools.native_viewer_export.backends.mujoco_worker import (
            grow_offscreen_buffer,
        )

        grow_offscreen_buffer(self._model, *size)
        self._renderer.close()
        self._renderer = self._mj.Renderer(self._model, size[1], size[0])
        self.size = size

    def render(self, index: int) -> NDArray[np.uint8]:
        """RGB frame ``(height, width, 3)`` of the golfer at sample ``index``.

        Raises ``ValueError`` when ``index`` is outside the run.
        """
        if not 0 <= index < self.source.frame_count:
            raise ValueError(
                f"frame {index} is outside the run (0..{self.source.frame_count - 1})"
            )
        self._data.qpos[self._qpos_adr] = self.source.q[index]
        self._mj.mj_forward(self._model, self._data)
        self._renderer.update_scene(self._data, camera=self._camera)
        if self.scene_hook is not None:
            self.scene_hook(self._renderer.scene, index)
        return np.asarray(self._renderer.render(), dtype=np.uint8).copy()

    def geom_tracks(self, pattern: str) -> dict[str, GeomTrack]:
        """Poses at every sample of the geoms whose name matches ``pattern``.

        Uses its own ``MjData`` (kinematics only), so the rendered pose is
        untouched. Empty when no geom name matches.
        """
        model, mj = self._model, self._mj
        regex = re.compile(pattern)
        ids = [i for i in range(model.ngeom) if regex.search(model.geom(i).name)]
        frames = self.source.frame_count
        pos, mat = np.zeros((len(ids), frames, 3)), np.zeros((len(ids), frames, 3, 3))
        data = mj.MjData(model)
        for index in range(frames if ids else 0):
            data.qpos[self._qpos_adr] = self.source.q[index]
            mj.mj_kinematics(model, data)
            pos[:, index] = data.geom_xpos[ids]
            mat[:, index] = data.geom_xmat[ids].reshape(-1, 3, 3)
        return {
            model.geom(g).name: GeomTrack(
                g, pos[k], mat[k], np.asarray(model.geom_aabb[g], dtype=float)
            )
            for k, g in enumerate(ids)
        }

    def scene_depth(self) -> NDArray[np.float64]:
        """Depth (metres per pixel) of the scene last rendered, for occlusion."""
        renderer = self._renderer
        renderer.enable_depth_rendering()
        try:
            return np.asarray(renderer.render(), dtype=float).copy()
        finally:
            renderer.disable_depth_rendering()

    def export_video(
        self,
        path: str | Path,
        *,
        fps: int = 30,
        speed: float = 1.0,
        progress: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Render the whole run to ``path`` (``.mp4`` or ``.gif``) at ``speed``.

        Frames follow the shared time-based ``FrameSchedule``, so a 1x clip
        lasts as long as the swing. Postcondition: the file exists and is
        non-empty.
        """
        if not (math.isfinite(speed) and speed > 0):
            raise ValueError(f"speed must be positive, got {speed}")
        from src.shared.python.motion_matching.export import write_video_frames
        from src.shared.python.video_timing.frame_schedule import FrameSchedule

        indices = FrameSchedule(self.source.time_s, fps, speed).nearest_indices()
        cache: dict[int, NDArray[np.uint8]] = {}
        frames = []
        for count, index in enumerate(indices):
            key = int(index)
            if key not in cache:
                cache[key] = self.render(key)
            frames.append(cache[key])
            if progress is not None:
                progress(count + 1, len(indices))
        out = write_video_frames(frames, path, fps)
        if not out.is_file() or out.stat().st_size == 0:
            raise RuntimeError(f"video export to {out} wrote no data")
        return out

    def close(self) -> None:
        """Release the renderer; idempotent."""
        renderer, self._renderer = self._renderer, None
        if renderer is not None:
            renderer.close()


def spec_summary(source: PoseFrameSource) -> str:
    """One-line description of the run for the panel header.

    Preconditions:
        ``source`` must be a :class:`PoseFrameSource` (raises ``TypeError``
        otherwise, including under ``python -O``). Malformed shaft
        ``stiffness_scale`` values in ``source.spec`` fail closed with
        :class:`PreconditionError`.

    Postconditions:
        Returns a comma-separated summary ending with the canonical formatted
        open-swing shaft label from :func:`format_shaft_label`.
    """
    if not isinstance(source, PoseFrameSource):
        raise TypeError(
            f"source must be a PoseFrameSource, got {type(source).__name__}"
        )
    spec = source.spec
    subject = spec.get("subject", {})
    club = spec.get("club", {})
    parts = [
        f"{source.frame_count} samples",
        f"{source.time_s[-1] - source.time_s[0]:.3f} s",
        f"{len(source.coordinate_order)} coordinates",
    ]
    if isinstance(club, dict) and club.get("name"):
        parts.append(f"club {club['name']}")
    if isinstance(subject, dict) and subject.get("name"):
        parts.append(str(subject["name"]))
    parts.append(format_shaft_label(summarize_open_swing_shaft(spec)))
    return ", ".join(parts)
