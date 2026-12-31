"""MuJoCo renderer facts shared by the glyph layers (#11729, #16054, #17977).

Glyphs that the body would hide are rendered on their own and blended back over
the frame inside their silhouette. This module owns the parts every such layer
needs, and takes a ``mujoco.Renderer`` without importing MuJoCo.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

#: Drawn length of an ``mjGEOM_ARROW`` as a fraction of its ``size[2]``.
#: ``mjv_connector`` writes the full tail-to-tip length to ``size[2]``, but the
#: renderer draws the arrow half that long (measured on MuJoCo 3.6 and 3.8: a
#: 2 m connector arrow ends level with a 1 m capsule), so arrows are stretched
#: by its inverse after the connector call.
ARROW_RENDER_LENGTH_FRACTION = 0.5

__all__ = ["ARROW_RENDER_LENGTH_FRACTION", "composite_occluded_glyphs", "glyph_mask"]


def glyph_mask(renderer: Any) -> np.ndarray:
    """``(H, W)`` mask of the pixels covered by any geom in ``renderer.scene``.

    The geoms are numbered first: ``mjv_initGeom`` leaves a reused slot's
    ``segid``, which the segmentation pass uses as an index.
    """
    scene = renderer.scene
    for index in range(scene.ngeom):
        scene.geoms[index].segid = index
    renderer.enable_segmentation_rendering()
    try:
        segment = np.asarray(renderer.render())
    finally:
        renderer.disable_segmentation_rendering()
    # Background reads (-1, -1); every other pixel is one of the geoms.
    return (segment != -1).any(axis=-1)


def composite_occluded_glyphs(
    frame: np.ndarray, glyph_rgb: np.ndarray, glyph_mask: np.ndarray, alpha: float
) -> np.ndarray:
    """``frame`` with ``glyph_rgb`` blended in at ``alpha`` where ``glyph_mask``.

    Preconditions: ``frame`` and ``glyph_rgb`` are ``(H, W, 3)`` arrays of the same
    shape, ``glyph_mask`` is ``(H, W)`` and ``alpha`` is in ``[0, 1]``.
    Postcondition: a new ``uint8`` array; pixels outside the mask equal ``frame``.
    """
    if not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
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
