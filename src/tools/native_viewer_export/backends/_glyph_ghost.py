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
from src.shared.python.force_overlay.renderers.mujoco_glyph_layer import (
    composite_occluded_glyphs,
    glyph_mask,
)
from src.tools.native_viewer_export.arrow_style import head_span_shaft_radii

__all__ = ["composite_occluded_glyphs", "ghost_occluded_glyphs"]


def _check_alpha(alpha: float) -> float:
    if not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
    return float(alpha)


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
    mask = glyph_mask(renderer)
    glyph_rgb = np.asarray(renderer.render())
    return composite_occluded_glyphs(frame, glyph_rgb, mask, alpha)
