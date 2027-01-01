"""Render worker: MuJoCo offscreen ``mujoco.Renderer`` with the appearance layer.

The specification is exported once with the shared MuJoCo appearance document
(smooth body segments, garments, shoes, head, club shaft/grip/head meshes,
ground, sky and lights) and rendered with the golf view presets. The rollout
``q`` is mapped to ``qpos`` through the bundle's coordinate order, so the
pose shown is the same-input pose every other engine displays. 3D force and
torque glyphs are added to the MuJoCo scene before each render. With segment
shading on, a body skin is cut into per-segment pieces that take the load
colours (``_skin_shading``); otherwise the model is the exported one.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from src.tools.native_viewer_export.render_provenance import ModelBuild, settings_digest
from src.engines.physics_engines.mujoco.python.body_skin_layer import (
    polish_skin_normals,
)

from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
    export_full_body_mjcf,
)
from src.shared.python.loop_nullspace.grip_projection import (
    measure_grip_closure_residual,
)
from src.shared.python.model_appearance import document_from_dict
from src.shared.python.model_appearance.defaults import default_document_dict
from src.shared.python.motion_matching.same_input import InputBundle
from src.tools.native_viewer_export.backends._ball import draw_job_ball
from src.tools.native_viewer_export.arrow_style import occluded_glyph_alpha
from src.tools.native_viewer_export.backends._club_history import (
    append_club_history,
)
from src.tools.native_viewer_export.backends._scene_overlays import (
    apply_scene_overlays,
)
from src.tools.native_viewer_export.backends._glyph_ghost import ghost_occluded_glyphs
from src.tools.native_viewer_export.backends._scene_lighting import light_scene
from src.tools.native_viewer_export.backends._skin_shading import (
    compile_shaded_model,
)
from src.tools.native_viewer_export.backends._worker_job import WorkerJob
from src.tools.native_viewer_export.backends.myosuite_worker import make_camera
from src.tools.native_viewer_export.closed_loop_grip import seat_grip_closure
from src.tools.native_viewer_export.modern_grip import ensure_modern_grip_spec
from src.tools.native_viewer_export.shading import (
    log_coverage,
    mujoco_scene_coverage,
)
from src.tools.qc_gates.strict_wiring import (
    FrameTelemetryRecord,
    write_telemetry_sidecar,
)

#: The exporter's own decorative ball is off: it is placed from the static
#: reference pose, not the address pose, so it landed away from the face and
#: duplicated the worker's ball (``draw_job_ball``, the single shared
#: placement from ``native_viewer_export.ball``; #12955).
APPEARANCE = {**default_document_dict(), "ball": {"enabled": False}}


def build_scene_xml(
    spec_bytes: bytes,
    appearance: Mapping[str, Any] | None = None,
    show_contact_spheres: bool = False,
    *,
    modern_grip: bool = False,
    allow_legacy_grip: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Full-body MJCF with the appearance document (body, club, scene).

    ``appearance`` is the resolved document of the job (``None``: the contract
    default); the exporter's own ball stays off either way. Contact spheres
    stay out of the drawing unless ``show_contact_spheres`` is true.
    When ``modern_grip`` is true, unrevised specs are upgraded to the modern
    skinned grip unless ``allow_legacy_grip`` is true.

    Postcondition: the returned summary's ``visual_layer`` records the mesh
    count and whether the club assembly was attached.
    """
    document = {**(APPEARANCE if appearance is None else appearance)}
    document["ball"] = {"enabled": False}
    appearance_doc = document_from_dict(document)
    resolved_spec_bytes = (
        ensure_modern_grip_spec(spec_bytes, allow_legacy=allow_legacy_grip)
        if modern_grip
        else spec_bytes
    )
    try:
        return export_full_body_mjcf(
            resolved_spec_bytes,
            appearance=appearance_doc,
            show_contact_spheres=show_contact_spheres,
        )
    except ValueError as exc:
        if modern_grip and not allow_legacy_grip and "missing body frame" in str(exc):
            logging.getLogger(__name__).warning(
                "Falling back to skinned_human hands without skinned_cc0 body: %s",
                exc,
            )
            fallback_spec_bytes = ensure_modern_grip_spec(
                spec_bytes,
                allow_legacy=False,
                include_skinned_body=False,
            )
            return export_full_body_mjcf(
                fallback_spec_bytes,
                appearance=appearance_doc,
                show_contact_spheres=show_contact_spheres,
            )
        raise


SCENE_EXTENT_PATH = Path(__file__).with_name("scene_extent_settings.json")


@dataclass(frozen=True)
class SceneExtent:
    """Validated ``scene_extent_settings.json`` (``ValueError`` when invalid)."""

    ground_half_extent_m: float

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.ground_half_extent_m) and self.ground_half_extent_m > 0
        ):
            raise ValueError("ground_half_extent_m must be positive and finite")


def load_scene_extent(path: Path | None = None) -> SceneExtent:
    """Read the scene extent settings (``KeyError`` for a missing key)."""
    raw = json.loads((path or SCENE_EXTENT_PATH).read_text(encoding="utf-8"))
    return SceneExtent(float(raw["ground_half_extent_m"]))


def widen_ground(model: Any, half_extent_m: float) -> None:
    """Make the ``visual_floor`` plane ``half_extent_m`` wide each way.

    A model without that plane is left alone. Raises ``ValueError`` for an
    extent that is not positive and finite.
    """
    SceneExtent(half_extent_m)
    floor = model.geom("visual_floor") if "visual_floor" in _geom_names(model) else None
    if floor is not None:
        floor.size[:2] = half_extent_m


def _geom_names(model: Any) -> set[str]:
    return {model.geom(i).name for i in range(model.ngeom)}


def grow_offscreen_buffer(model: Any, width: int, height: int) -> None:
    """Enlarge ``model``'s offscreen framebuffer (default 640x480) to fit a frame."""
    buffer = model.vis.global_
    buffer.offwidth = max(width, int(buffer.offwidth))
    buffer.offheight = max(height, int(buffer.offheight))


def write_depth(renderer: Any, job: WorkerJob, view: str, position: int) -> None:
    """Save the scene depth (metres) of the current scene where the job asks for it."""
    if not job.depth_positions or not job.depth_positions[position]:
        return
    renderer.enable_depth_rendering()
    try:
        np.save(job.depth_path(view, position), renderer.render().copy())
    finally:
        renderer.disable_depth_rendering()


def _isp_valid_at(history: Mapping[str, Any] | None, position: int) -> bool:
    """ISP usability at ``position``; staged history without a mask is all-usable."""
    mask = None if history is None else history.get("isp_valid")
    if mask is None:
        return True
    return bool(float(np.asarray(mask)[position]) > 0.0)


def main(job_path: str) -> None:
    """Run the MuJoCo offscreen render worker for ``job_path``."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    job = WorkerJob.load(Path(job_path))
    bundle = InputBundle.load(Path(job.bundle_path))
    q = np.load(job.q_path)
    xml, receipt = build_scene_xml(bundle.spec_bytes, job.appearance, modern_grip=True)
    xml = light_scene(xml, job.lighting)  # studio lights and sun unless opted in
    axial_frames, shading = job.load_axial_frames(), job.load_shading()
    model, skin = compile_shaded_model(xml, axial_frames, shading)
    ModelBuild(
        "mujoco",
        mujoco.mj_versionString(),
        bundle.spec_sha256,
        {
            "builder": receipt["representation"],
            "modern_grip": True,
            "effective_spec_sha256": receipt["model_sha256"],
            "exported_mjcf_sha256": receipt["mjcf_sha256"],
            "shading": shading is not None,
            "lighting_sha256": settings_digest(job.lighting),
            "show_contact_spheres": False,
        },
    ).write(Path(job.out_dir))
    # the default offscreen buffer is 640x480; grow it to the requested size
    grow_offscreen_buffer(model, job.width, job.height)
    widen_ground(model, load_scene_extent().ground_half_extent_m)
    data = mujoco.MjData(model)
    adr = [model.joint(n).qposadr[0] for n in bundle.coordinate_order]
    glyph_sets = job.load_glyph_sets()
    history = job.load_history()
    ghost_alpha = occluded_glyph_alpha()
    if axial_frames is not None and shading is not None:
        log_coverage("mujoco", *mujoco_scene_coverage(model, axial_frames))
    cams = {v: make_camera(mujoco, v, job) for v in job.views}
    renderer = mujoco.Renderer(model, job.height, job.width)
    # strict exports record per-frame closure telemetry alongside their frames
    telemetry: list[FrameTelemetryRecord] | None = [] if job.telemetry_path else None
    try:
        for pos, k in enumerate(job.indices):
            # Pre-fitted bundles replay without arm refit: every export seats the
            # trail hand on the club here (panel th_c1d77e90703a).
            q_frame = seat_grip_closure(model, data, q[k], bundle.coordinate_order)
            data.qpos[adr] = q_frame
            mujoco.mj_forward(model, data)
            if telemetry is not None:
                residual = measure_grip_closure_residual(model, data)
                t_s = (
                    float(job.frame_times_s[pos])
                    if job.frame_times_s
                    else float(k) * float(bundle.dt_s)
                )
                telemetry.append(
                    FrameTelemetryRecord(
                        frame_index=pos,
                        t_s=t_s,
                        pos_error_m=residual.pos_error_m,
                        ori_error_rad=residual.ori_error_rad,
                        isp_valid=_isp_valid_at(history, pos),
                        strict_wiring_flags=job.strict_wiring_flags or {},
                    )
                )
            if axial_frames is not None and shading is not None:
                skin.colour(model, axial_frames[pos], shading)
            for view in job.views:
                cams[view].lookat[:] = job.lookat_for(view, pos)
                renderer.update_scene(data, camera=cams[view])
                polish_skin_normals(model, renderer.scene)
                apply_scene_overlays(
                    model,
                    renderer.scene,
                    pos,
                    axial_frames,
                    shading,
                    glyph_sets,
                    keep_geoms=skin.keep_geoms,
                )
                if history is not None:
                    append_club_history(renderer.scene, pos, history, job.history)
                draw_job_ball(renderer.scene, job, pos)
                frame = renderer.render().copy()
                write_depth(renderer, job, view, pos)
                if glyph_sets is not None:
                    # last: it replaces the scene geoms with the glyphs alone
                    frame = ghost_occluded_glyphs(
                        renderer, frame, glyph_sets[pos], ghost_alpha
                    )
                np.save(job.frame_path(view, pos), frame)
    finally:
        renderer.close()
    if telemetry is not None and job.telemetry_path:
        # written once, after the loop, so a failed render leaves no sidecar
        write_telemetry_sidecar(job.telemetry_path, telemetry)


if __name__ == "__main__":
    main(sys.argv[1])
