"""Enclosed-volume diagnostic for the soft-pad press corrective (#15180).

The panel asked for the volume change as a diagnostic, not a gate. These
tests pin the diagnostic itself and what it reports for a synthetic pad
pressed on a cylinder.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance.geometry import ellipsoid_mesh
from src.shared.python.model_appearance.hand_backends.correctives import (
    PressSettings,
    enclosed_volume_change,
    press_flat,
)
from src.shared.python.model_appearance.hand_backends.posing import (
    cylinder_distance,
)
from src.shared.python.model_appearance.hand_backends.skinning import (
    vertex_normals,
)

pytestmark = pytest.mark.unit

_GRIP_RADIUS_M = 0.014


def _pad(press_m: float):
    """A closed ellipsoidal pad whose surface lies ``press_m`` inside the grip."""
    centre = np.array([_GRIP_RADIUS_M + 0.006 - press_m, 0.0, 0.0])
    return ellipsoid_mesh(
        centre,
        np.array([0.012, 0.006, 0.008]),
        np.array([0.0, 0.0, 1.0]),
        rings=24,
        sides=40,
    )


def _pressed(press_m: float, gain: float, rings: int) -> tuple[float, float]:
    mesh = _pad(press_m)
    out = press_flat(
        mesh.vertices,
        mesh.faces,
        cylinder_distance(_GRIP_RADIUS_M),
        PressSettings(max_depth_m=0.004, bulge_gain=gain, bulge_rings=rings),
        lambda v: vertex_normals(v, mesh.faces),
    )
    return enclosed_volume_change(mesh.vertices, out, mesh.faces)


def test_an_unchanged_mesh_reports_no_volume_change() -> None:
    mesh = _pad(0.002)
    absolute, fraction = enclosed_volume_change(
        mesh.vertices, mesh.vertices.copy(), mesh.faces
    )
    assert absolute == 0.0 and fraction == 0.0


def test_a_uniform_scale_reports_the_cube_of_the_scale() -> None:
    mesh = _pad(0.0)
    centre = mesh.vertices.mean(axis=0)
    scaled = centre + 1.1 * (mesh.vertices - centre)
    _, fraction = enclosed_volume_change(mesh.vertices, scaled, mesh.faces)
    assert fraction == pytest.approx(1.1**3 - 1.0, rel=1e-9)


def test_pressing_flat_loses_volume_and_the_bulge_returns_some() -> None:
    """Measured, not gated: the press loses about 6 % (2 mm) and 12 % (3 mm)
    of the pad's volume; the bulge returns a little, more with more gain."""
    flat_2mm = _pressed(0.002, 0.0, 0)[1]
    flat_3mm = _pressed(0.003, 0.0, 0)[1]
    assert -0.07 < flat_2mm < -0.04
    assert -0.14 < flat_3mm < -0.10
    assert flat_3mm < flat_2mm
    gains = [_pressed(0.003, g, r)[1] for g, r in ((0.0, 0), (1.0, 2), (2.0, 3))]
    assert gains == sorted(gains)
    assert gains[-1] > gains[0]


def test_bad_inputs_raise() -> None:
    mesh = _pad(0.0)
    with pytest.raises(ValueError, match="same shape"):
        enclosed_volume_change(mesh.vertices, mesh.vertices[:-1], mesh.faces)
    flat = mesh.vertices.copy()
    flat[:, 0] = 0.0
    with pytest.raises(ValueError, match="enclosed volume"):
        enclosed_volume_change(flat, mesh.vertices, mesh.faces)
