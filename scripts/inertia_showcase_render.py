"""Matched pinhole plates of the Blender golfer and verified inertia solids."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from scripts import inertia_showcase_golfer as golfer
from scripts.check_inertia_view_parity import drawn_matrices
from src.shared.python.body_part_viz.inertia_export import InertiaView
from src.shared.python.motion_matching.same_input import InputBundle

SIZE = golfer.SIZE
# A long lens: little perspective, so one scale bar holds across the golfer.
DISTANCE_M = 12.0
# Groups are disjoint. Keep even small non-anatomical masses visible.
SEGMENTS = {
    "head": ("Head", "#f5bf79"),
    "shoulder_girdle": ("Girdle", "#f58b6d"),
    "upper_trunk": ("Upper Trunk", "#4ad2be"),
    "middle_trunk": ("Mid Trunk", "#44b9d4"),
    "lower_trunk": ("Pelvis", "#6299ee"),
    "upper_arm": ("Upper Arms", "#c4a3f7"),
    "forearm": ("Forearms", "#ab93f1"),
    "hand": ("Hands", "#f4a1be"),
    "thigh": ("Thighs", "#6191ed"),
    "shank": ("Shanks", "#82bcff"),
    "foot": ("Feet", "#66d1cd"),
    "equipment": ("Club", "#ffb363"),
    "placeholder": ("Placeholders", "#acbac6"),
}


def ledger(view: InertiaView) -> list[tuple[str, float]]:
    """Read segment masses from the verified ledger, without estimating from size."""
    rows = view.document["mass_ledger"]["segments"]
    groups = [(label, rows[key]["mass_kg"]) for key, (label, _) in SEGMENTS.items()]
    if not np.isclose(
        sum(m for _, m in groups), view.document["total_mass_kg"], atol=1e-10, rtol=0
    ):
        raise ValueError("Displayed segment masses do not reconcile")
    return groups


@dataclass(frozen=True)
class Camera:
    """A pinhole camera shared across all samples and both panels."""

    eye: np.ndarray
    at: np.ndarray
    fov_deg: float

    @property
    def forward(self) -> np.ndarray:
        """Unit viewing direction."""
        return (self.at - self.eye) / np.linalg.norm(self.at - self.eye)

    @property
    def right(self) -> np.ndarray:
        """Unit image-right direction, with world +Z up."""
        side = np.cross(self.forward, [0.0, 0.0, 1.0])
        return side / np.linalg.norm(side)

    @property
    def up(self) -> np.ndarray:
        """Unit image-up direction."""
        return np.cross(self.right, self.forward)

    @property
    def span(self) -> float:
        """Metres seen across the image at the target distance."""
        distance = np.linalg.norm(self.at - self.eye)
        return float(2 * distance * np.tan(np.deg2rad(self.fov_deg) / 2))

    @classmethod
    def fit(cls, angle: float, view: InertiaView) -> Camera:
        """Fit the union of projected ellipsoids once, leaving skin margins."""
        az, el = np.deg2rad([angle, 10.0])
        right = np.array([np.cos(az), np.sin(az), 0.0])
        forward = np.array(
            [-np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), -np.sin(el)]
        )
        up = np.cross(right, forward)
        basis = np.stack([right, up])
        xy = view.positions_m @ basis.T
        radius = np.linalg.norm(
            (basis @ view.rotations) * view.semi_axes_m[:, None, :], axis=-1
        )
        low = (xy - radius).min(axis=(0, 1))
        high = (xy + radius).max(axis=(0, 1))
        span = float((high - low).max()) * 1.15
        if not np.isfinite(span) or span <= 0:
            raise ValueError("Non-finite or empty showcase bounds")
        depth = view.positions_m @ forward
        at = (low + high) @ basis * 0.5 + forward * (depth.min() + depth.max()) / 2
        fov = float(np.rad2deg(2 * np.arctan(span / 2 / DISTANCE_M)))
        return cls(at - DISTANCE_M * forward, at, fov)

    def project(self, points: np.ndarray) -> np.ndarray:
        """Map world points to pixels as MuJoCo and Blender do."""
        rays = np.asarray(points) - self.eye
        image = rays @ np.stack([self.right, -self.up]).T
        tangent = np.tan(np.deg2rad(self.fov_deg) / 2)
        depth = (rays @ self.forward)[..., None]
        return SIZE * (0.5 + image / (2 * tangent * depth))

    def install(self, scene: Any) -> None:
        """Point both eyes of ``scene`` through this camera."""
        near = 0.05
        half = near * np.tan(np.deg2rad(self.fov_deg) / 2)
        for eye in scene.camera:
            eye.orthographic = 0
            eye.pos[:] = self.eye
            eye.up[:] = self.up
            eye.forward[:] = self.forward
            eye.frustum_top = half
            eye.frustum_bottom = -half
            eye.frustum_center = 0
            # MuJoCo stores the horizontal half-extent for each eye.
            eye.frustum_width = half
            eye.frustum_near = near
            eye.frustum_far = 50.0


def draw_solids(scene: Any, view: InertiaView, index: int) -> None:
    """Replace the display layer with the exact verified sphere transforms."""
    from PIL import ImageColor

    scene.ngeom = 0
    matrices = drawn_matrices(view, index)
    if len(matrices) > scene.maxgeom:
        raise ValueError("Scene cannot display every verified solid")
    for matrix, row in zip(matrices, view.document["solids"], strict=True):
        if matrix is None:
            raise ValueError("Cannot label an undrawn solid as verified")
        axes = np.linalg.norm(matrix[:3, :3], axis=0)
        color = SEGMENTS[row["mass_segment"]][1]
        mj.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mj.mjtGeom.mjGEOM_ELLIPSOID,
            axes,
            matrix[:3, 3].copy(),
            (matrix[:3, :3] / axes).ravel(),
            np.array([*ImageColor.getrgb(color), 255], dtype=np.float32) / 255,
        )
        scene.ngeom += 1


def _solids(
    view: InertiaView, cameras: dict[str, Camera]
) -> dict[str, list[np.ndarray]]:
    """The inertia panel: every sample's ellipsoids through each camera."""
    spec = mj.MjSpec()
    spec.visual.global_.offwidth = spec.visual.global_.offheight = SIZE
    spec.visual.quality.offsamples = 4
    spec.visual.headlight.ambient[:] = 0.37
    spec.visual.headlight.diffuse[:] = 0.65
    spec.visual.headlight.specular[:] = 0.12
    model = spec.compile()
    data = mj.MjData(model)
    frames: dict[str, list[np.ndarray]] = {}
    with mj.Renderer(model, SIZE, SIZE) as renderer:
        for pane, camera in cameras.items():
            for i in range(len(view.sample_ids)):
                renderer.update_scene(data)
                camera.install(renderer.scene)
                draw_solids(renderer.scene, view, i)
                frames.setdefault(pane, []).append(renderer.render().copy())
    return frames


def _encode(
    folder: Path,
    solids: list[np.ndarray],
    camera: Camera,
    view: InertiaView,
    fps: float,
    clip: Path,
) -> None:
    """Pair each Blender frame with the solids of its own sample and encode."""
    import imageio.v2 as imageio
    from PIL import Image
    from src.tools.native_viewer_export.core import imageio_writer
    from scripts.inertia_showcase_plate import HEIGHT, WIDTH, plate

    writer = imageio_writer(clip, fps, crf=16)
    try:
        for i, panel in enumerate(solids):
            with Image.open(folder / f"{i:05d}.png") as frame:
                skin = np.asarray(frame.convert("RGB")).copy()
            writer.append_data(plate(skin, panel, camera, view, i, fps))
    finally:
        writer.close()
    with closing(imageio.get_reader(str(clip))) as reader:
        metadata = reader.get_meta_data()
        if (
            sum(1 for _ in reader.iter_data()) != len(view.sample_ids)
            or metadata["size"] != (WIDTH, HEIGHT)
            or metadata["fps"] != fps
        ):
            raise ValueError(
                "Encoded clip does not preserve the verified sample timeline"
            )


def render(
    bundle: InputBundle,
    view: InertiaView,
    work: Path,
    destination: Path,
    blender: Path | None,
) -> dict[str, tuple[Path, dict[str, Any]]]:
    """Write the paired H.264 clips after verification.

    ``work`` receives the Blender inputs and frames, ``destination`` the clips.
    Returns each clip label with its path and renderer settings.
    """
    from scripts.inertia_showcase_plate import HEIGHT, WIDTH

    if not np.array_equal(view.sample_ids, np.arange(bundle.steps + 1)):
        raise ValueError("Paired views require every reference sample in order")
    executable = golfer.find_blender(blender)
    cameras = {pane: Camera.fit(angle, view) for pane, _, angle in golfer.PANES}
    origin = golfer.export_golfer(bundle, work, cameras)
    frames = golfer.render_golfer(executable, work)
    solids = _solids(view, cameras)
    fps = 1 / bundle.dt_s
    clips = {}
    for pane, label, angle in golfer.PANES:
        camera = cameras[pane]
        clip = destination / f"{label}.mp4"
        _encode(frames / pane, solids[pane], camera, view, fps, clip)
        clips[label] = (
            clip,
            {
                "size_px": [WIDTH, HEIGHT],
                "fps": fps,
                "crf": 16,
                "codec": "libx264",
                "skin": "scripts/golfer/bl.py (Blender Cycles)",
                "skin_samples": golfer.SAMPLES,
                "inertia": "mujoco.Renderer",
                "projection": "pinhole",
                "azimuth_deg": angle,
                "elevation_deg": 10,
                "eye_m": camera.eye.tolist(),
                "at_m": camera.at.tolist(),
                "fov_deg": camera.fov_deg,
                "course_origin_m": origin.tolist(),
                "panel_size_px": SIZE,
            },
        )
    return clips
