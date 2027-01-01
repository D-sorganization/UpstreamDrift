"""Matched orthographic plates of the procedural skin and verified inertia solids."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from scripts.check_inertia_view_parity import drawn_matrices
from src.engines.physics_engines.mujoco.python.inertia_view_export import (
    MujocoBodyPoses,
)
from src.shared.python.body_part_viz.inertia_export import InertiaView
from src.shared.python.model_appearance.skinned_body import build_skinned_body
from src.shared.python.motion_matching.same_input import InputBundle

SIZE = 640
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
    """An orthographic frame shared across all samples and both panels."""

    forward: np.ndarray
    right: np.ndarray
    up: np.ndarray
    centre: np.ndarray
    span: float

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
        return cls(forward, right, up, (low + high) @ basis * 0.5, span)

    def project(self, points: np.ndarray) -> np.ndarray:
        """Map world COMs to pixels using the same orthographic basis as MuJoCo."""
        return SIZE * (
            0.5
            + (points - self.centre) @ np.stack([self.right, -self.up]).T / self.span
        )

    def install(self, scene: Any) -> None:
        """Point both eyes of ``scene`` through this orthographic camera."""
        for eye in scene.camera:
            eye.orthographic = 1
            eye.pos[:] = self.centre - 4 * self.forward
            eye.up[:] = self.up
            eye.forward[:] = self.forward
            eye.frustum_top = self.span / 2
            eye.frustum_bottom = -self.span / 2
            eye.frustum_center = 0
            # MuJoCo stores the horizontal half-extent for each eye.
            eye.frustum_width = self.span / 2
            eye.frustum_near = 0.05
            eye.frustum_far = 10.0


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


def _skin(bundle: InputBundle) -> tuple[Any, list[tuple[str, np.ndarray]]]:
    """A display-only mesh per rigid bone, posed with compiled physics frames."""
    body = build_skinned_body(
        json.loads(bundle.spec_bytes), spec_sha256=bundle.spec_sha256, sides=24
    )
    if not np.all(body.weights[:, 0] == 1):
        raise ValueError("Skin requires multi-bone weights")
    spec = mj.MjSpec()
    spec.visual.global_.offwidth = spec.visual.global_.offheight = SIZE
    spec.visual.quality.offsamples = 4
    spec.visual.headlight.ambient[:] = 0.37
    spec.visual.headlight.diffuse[:] = 0.65
    spec.visual.headlight.specular[:] = 0.12
    frames = []
    for i, name in enumerate(body.bone_names):
        ids = np.flatnonzero(body.joints[:, 0] == i)
        if not len(ids):
            continue
        mask = np.isin(body.faces, ids)
        if np.any(mask.any(axis=1) != mask.all(axis=1)):
            raise ValueError("Expected a separate display mesh for each bone")
        faces = np.searchsorted(ids, body.faces[mask.all(axis=1)])
        key = f"skin{i}"
        spec.add_mesh(
            name=key, uservert=body.vertices[ids].ravel(), userface=faces.ravel()
        )
        bone = spec.worldbody.add_body(mocap=True)
        bone.add_geom(
            type=mj.mjtGeom.mjGEOM_MESH, meshname=key, rgba=[0.78, 0.86, 0.94, 1]
        )
        frames.append((name, np.linalg.inv(body.rest_poses[i])))
    return spec.compile(), frames


def render(
    bundle: InputBundle, view: InertiaView, angle: float, clip: Path
) -> dict[str, Any]:
    """Write one paired H.264 clip after verification."""
    import imageio.v2 as imageio
    from src.tools.native_viewer_export.core import imageio_writer
    from scripts.inertia_showcase_plate import HEIGHT, WIDTH, plate

    if not np.array_equal(view.sample_ids, np.arange(bundle.steps + 1)):
        raise ValueError("Paired views require every reference sample in order")
    model, frames = _skin(bundle)
    data = mj.MjData(model)
    pose = MujocoBodyPoses(bundle.spec_bytes)
    camera = Camera.fit(angle, view)
    fps = 1 / bundle.dt_s
    writer = imageio_writer(clip, fps, crf=16)
    try:
        with mj.Renderer(model, SIZE, SIZE) as renderer:
            for i, q in enumerate(bundle.reference_q):
                world = pose(np.asarray(q))
                for j, (name, rest_inverse) in enumerate(frames):
                    transform = world[name] @ rest_inverse
                    data.mocap_pos[j] = transform[:3, 3]
                    mj.mju_mat2Quat(data.mocap_quat[j], transform[:3, :3].ravel())
                mj.mj_forward(model, data)
                renderer.update_scene(data)
                camera.install(renderer.scene)
                skin = renderer.render().copy()
                draw_solids(renderer.scene, view, i)
                solids = renderer.render()
                writer.append_data(plate(skin, solids, camera, view, i, fps))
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
    return {
        "size_px": [WIDTH, HEIGHT],
        "backend": "mujoco.Renderer",
        "fps": fps,
        "crf": 16,
        "codec": "libx264",
        "skin": "build_skinned_body",
        "sides": 24,
        "projection": "orthographic",
        "azimuth_deg": angle,
        "elevation_deg": 10,
        "centre_m": camera.centre.tolist(),
        "span_m": camera.span,
        "panel_size_px": SIZE,
        "samples": 4,
    }
