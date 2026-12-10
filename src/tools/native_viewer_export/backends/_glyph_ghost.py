"""Show force/torque glyphs hidden behind the body as a ghost (#16054).

The MuJoCo-family workers draw force arrows and torque arcs as ordinary
depth-tested scene geoms. On the ``driver_v2`` export the overlay data is smooth,
yet the clip still blinked: a forearm or thigh sweeping in front of a glyph hid it
for one to three frames and it popped back. After the frame is rendered, the
glyphs are rendered again on their own (same camera and lights, no model geoms)
and blended over the frame inside their own silhouette, so a hidden glyph stays
on screen at ``alpha`` opacity. Where the glyph was already in view the second
render matches the first, so the blend leaves it as drawn.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.force_glyphs import (
    add_glyphs_to_scene,
)
from src.shared.python.force_overlay.glyphs import GlyphSet
from src.tools.native_viewer_export.arrow_style import head_span_shaft_radii

__all__ = ["composite_occluded_glyphs", "ghost_occluded_glyphs"]


def _check_alpha(alpha: float) -> float:
    if not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
    return float(alpha)


def composite_occluded_glyphs(
    frame: np.ndarray, glyph_rgb: np.ndarray, glyph_mask: np.ndarray, alpha: float
) -> np.ndarray:
    """``frame`` with ``glyph_rgb`` blended in at ``alpha`` where ``glyph_mask``.

    Preconditions: ``frame`` and ``glyph_rgb`` are ``(H, W, 3)`` arrays of the same
    shape, ``glyph_mask`` is ``(H, W)`` and ``alpha`` is in ``[0, 1]``.
    Postcondition: a new ``uint8`` array; pixels outside the mask equal ``frame``.
    """
    alpha = _check_alpha(alpha)
    frame = np.asarray(frame)
    glyph_rgb = np.asarray(glyph_rgb)
    if frame.ndim != 3 or glyph_rgb.shape != frame.shape:
        raise ValueError(
            f"glyph_rgb shape {glyph_rgb.shape} must match frame shape {frame.shape}"
        )
    mask = np.asarray(glyph_mask, dtype=bool)
    if mask.shape != frame.shape[:2]:
        raise ValueError(
            f"glyph_mask shape {mask.shape} must be the frame's {frame.shape[:2]}"
        )
    out = frame.astype(np.uint8, copy=True)
    if alpha == 0.0 or not mask.any():
        return out
    under = frame[mask].astype(np.float64)
    over = glyph_rgb[mask].astype(np.float64)
    out[mask] = np.rint((1.0 - alpha) * under + alpha * over).astype(np.uint8)
    return out


def ghost_occluded_glyphs(
    renderer: Any, frame: np.ndarray, glyphs: GlyphSet, alpha: float
) -> np.ndarray:
    """Blend the frame's force arrows and torque arcs back over ``frame``.

    ``renderer`` is the ``mujoco.Renderer`` that just rendered ``frame``; its scene
    still holds that frame's camera and lights. The scene's geoms are replaced
    with the glyphs alone, so call this after every other render of the frame
    (colour and depth). Returns ``frame`` itself when there is nothing to do
    (``alpha == 0`` or no arrows and arcs), else a new array.
    """
    alpha = _check_alpha(alpha)
    if alpha == 0.0 or not (glyphs.arrows or glyphs.torque_arcs):
        return frame
    scene = renderer.scene
    scene.ngeom = 0
    add_glyphs_to_scene(scene, glyphs, arrow_head_shaft_radii=head_span_shaft_radii())
    renderer.enable_segmentation_rendering()
    try:
        segment = np.asarray(renderer.render())
    finally:
        renderer.disable_segmentation_rendering()
    glyph_rgb = np.asarray(renderer.render())
    # background reads (-1, -1); every other pixel is one of the glyph geoms
    mask = (segment != -1).any(axis=-1)
    return composite_occluded_glyphs(frame, glyph_rgb, mask, alpha)
