"""Signed triangle distance must detect deep interiors, not vertex proximity."""

import numpy as np
import pytest

from src.shared.python.model_appearance import mesh_penetration
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.mesh_penetration import signed_mesh_distances

pytestmark = pytest.mark.unit


def test_cube_distinguishes_deep_inside_outside_and_face_contact():
    """Verify cube distinguishes deep inside outside and face contact."""
    vertices = np.array(
        [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
    )
    faces = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ]
    )
    mesh = Mesh(vertices, faces)
    points = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 2.0, 0.0]]
    )
    expected = [-1.0, 1.0, 0.0, np.sqrt(2.0)]
    np.testing.assert_allclose(
        signed_mesh_distances(points, mesh), expected, atol=1e-12
    )
    # A global winding reversal changes no containment or distance result.
    np.testing.assert_allclose(
        signed_mesh_distances(points, Mesh(vertices, faces[:, ::-1])),
        expected,
        atol=1e-12,
    )


def test_open_triangle_surface_is_refused():
    """Verify open triangle surface is refused."""
    mesh = Mesh(np.eye(3), np.array([[0, 1, 2]]))
    with pytest.raises(ValueError, match="closed"):
        signed_mesh_distances(np.zeros((1, 3)), mesh)


def test_concave_notch_is_outside_even_inside_the_convex_hull():
    """Verify concave notch is outside even inside the convex hull."""
    outline = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]])
    vertices = np.vstack(
        [np.column_stack([outline, np.full(6, z)]) for z in (0.0, 1.0)]
    )
    cap = np.array([[0, 1, 3], [1, 2, 3], [0, 3, 5], [3, 4, 5]])
    sides = []
    for i in range(6):
        j = (i + 1) % 6
        sides.extend([[i, j, j + 6], [i, j + 6, i + 6]])
    mesh = Mesh(vertices, np.vstack([cap[:, ::-1], cap + 6, sides]))
    points = np.array([[0.5, 0.5, 0.5], [1.4, 1.4, 0.5]])
    np.testing.assert_allclose(signed_mesh_distances(points, mesh), [-0.5, 0.4])


def _sphere(rings: int, sectors: int) -> Mesh:
    """A closed unit sphere: two poles and ``rings`` rows of ``sectors``."""
    polar = np.linspace(0.0, np.pi, rings + 2)[1:-1]
    turn = np.linspace(0.0, 2.0 * np.pi, sectors, endpoint=False)
    grid = [
        [np.sin(p) * np.cos(t), np.sin(p) * np.sin(t), np.cos(p)]
        for p in polar
        for t in turn
    ]
    south = 1 + rings * sectors
    faces = []
    for i in range(sectors):
        j = (i + 1) % sectors
        faces.append([0, 1 + i, 1 + j])
        last = 1 + (rings - 1) * sectors
        faces.append([south, last + j, last + i])
        for row in range(rings - 1):
            a, b = 1 + row * sectors + i, 1 + row * sectors + j
            faces.extend([[a, a + sectors, b + sectors], [a, b + sectors, b]])
    return Mesh(np.array([[0, 0, 1.0], *grid, [0, 0, -1.0]]), np.array(faces))


def test_only_triangles_near_a_point_are_measured(monkeypatch):
    """Exact distances cost the nearby triangles, not the whole surface (#17383).

    Measuring every triangle for every trim station put the player exports at
    the unit gate's 60 s timeout, which kills the xdist worker.
    """
    mesh = _sphere(30, 40)
    rng = np.random.default_rng(17383)
    direction = rng.normal(size=(60, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    offset = rng.uniform(0.02, 0.1, size=60) * rng.choice([-1.0, 1.0], size=60)
    points = direction * (1.0 + offset)[:, None]
    measured = []
    exact = mesh_penetration._triangle_distances2

    def counted(points, triangles, normal, norm2):
        """Record how many point-triangle pairs are measured."""
        measured.append(len(triangles))
        return exact(points, triangles, normal, norm2)

    monkeypatch.setattr(mesh_penetration, "_triangle_distances2", counted)
    found = signed_mesh_distances(points, mesh)

    assert len(points) <= sum(measured) < 0.25 * len(points) * len(mesh.faces)
    # Oracle: every triangle, with the sphere's known inside.
    triangles = mesh.vertices[mesh.faces]
    normal = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    norm2 = np.einsum("ij,ij->i", normal, normal)
    every = [np.sqrt(exact(p, triangles, normal, norm2).min()) for p in points]
    np.testing.assert_array_equal(np.abs(found), every)
    np.testing.assert_array_equal(found < 0, offset < 0)


def test_no_points_and_many_points_keep_one_distance_each():
    """Batching neither drops nor reorders points, and accepts none at all."""
    mesh = _sphere(4, 6)
    points = np.random.default_rng(1).uniform(-2.0, 2.0, size=(150, 3))
    assert signed_mesh_distances(np.empty((0, 3)), mesh).shape == (0,)
    single = [signed_mesh_distances(p[None], mesh)[0] for p in points]
    np.testing.assert_array_equal(signed_mesh_distances(points, mesh), single)
