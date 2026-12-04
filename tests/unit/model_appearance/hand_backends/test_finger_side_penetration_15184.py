"""Signed skin gaps tell touching fingers from sunken ones (#15184, epic #15150).

A least vertex-to-vertex distance cannot: on a mesh with 2.6 mm edges two
fingers can sink millimetres into each other while their nearest vertices
stay a millimetre apart.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance.hand_backends.skinning import (
    signed_surface_gaps_m,
)

pytestmark = pytest.mark.unit

_EDGE_M = 0.0026


def _sheet(z_m: float, normal_z: float) -> tuple[np.ndarray, np.ndarray]:
    """A square grid of skin at height ``z_m`` facing ``normal_z``."""
    ticks = np.arange(-4, 5) * _EDGE_M
    x, y = np.meshgrid(ticks, ticks)
    points = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z_m)])
    normals = np.tile([0.0, 0.0, normal_z], (len(points), 1))
    return points, normals


def test_gap_is_positive_outside_the_surface() -> None:
    surface, normals = _sheet(0.0, 1.0)
    above, _ = _sheet(0.002, -1.0)
    gaps = signed_surface_gaps_m(above, surface, normals)
    np.testing.assert_allclose(gaps, 0.002, atol=1e-12)


def test_gap_is_negative_inside_even_when_vertices_are_not_close() -> None:
    surface, normals = _sheet(0.0, 1.0)
    # Offset half an edge sideways: the nearest vertex is 1.9 mm away, yet
    # every point lies 1 mm behind the surface.
    sunk, _ = _sheet(-0.001, -1.0)
    sunk[:, 0] += 0.5 * _EDGE_M
    unsigned = np.linalg.norm(sunk[:, None] - surface[None], axis=2).min(axis=1)
    assert unsigned.min() > 0.0015
    gaps = signed_surface_gaps_m(sunk, surface, normals)
    np.testing.assert_allclose(gaps, -0.001, atol=1e-12)


def test_gaps_require_matching_surface_and_normals() -> None:
    surface, normals = _sheet(0.0, 1.0)
    with pytest.raises(ValueError):
        signed_surface_gaps_m(surface, surface, normals[:-1])
    with pytest.raises(ValueError):
        signed_surface_gaps_m(surface, surface[:0], normals[:0])
