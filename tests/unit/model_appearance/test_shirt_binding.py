"""Exact shirt bindings without repeating the same surface search (#17903)."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from src.shared.python.model_appearance import body_skin_placket as placket
from src.shared.python.model_appearance.body_skin_dress import Layer
from src.shared.python.model_appearance.face_basis_transfer import bind_to_surface
from src.shared.python.model_appearance.geometry import Mesh

pytestmark = pytest.mark.unit


def test_each_distinct_anchor_is_bound_once_in_slab_order() -> None:
    """Both sides share anchors, and all vertices on a button share one."""
    vertices = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0], [1.0, 1, 0]])
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    shirt = Layer(vertices, np.eye(4), faces)
    # Include a tie on the shared edge and two close but distinct anchors.
    anchors = np.array([[0.8, 0.8, 0], [0.5, 0.5, 0], [0.5, 0.5 - 1e-12, 0]])
    under = anchors[[0, 1, 2, 0, 1, 2, 1, 1, 1]]
    slab = Layer(under + [0, 0, 0.01], np.empty((0, 0)), np.arange(9).reshape(3, 3))
    full = bind_to_surface(Mesh(vertices, faces), under)
    expected = np.einsum("nc,ncb->nb", full.weights, shirt.weights[full.vertices])

    with patch.object(placket, "bind_to_surface", wraps=bind_to_surface) as search:
        layer, source = placket.bound_to_shirt(shirt, slab, under)

    np.testing.assert_array_equal(layer.weights, expected)
    np.testing.assert_array_equal(source, [3, 1, 1, 3, 1, 1, 1, 1, 1])
    assert layer.vertices is slab.vertices
    assert layer.faces is slab.faces
    assert sum(len(call.args[1]) for call in search.call_args_list) == len(anchors)


def test_one_anchor_is_required_per_slab_vertex() -> None:
    vertices = np.eye(3)
    layer = Layer(vertices, np.eye(3), np.array([[0, 1, 2]]))
    with pytest.raises(ValueError, match="one.*per.*vertex"):
        placket.bound_to_shirt(layer, layer, vertices[:2])


def test_only_faces_that_can_be_nearest_need_searching() -> None:
    """The nearest face can span the patch without a single corner in it."""
    vertices = np.array(
        [
            [50.0, 0, 0],
            [51, 0, 0],
            [50, 1, 0],  # Remote triangle.
            [-5, -5, 0],
            [5, -5, 0],
            [0, 5, 0],  # Large face under the anchor.
            [0, 0, 0.3],
            [1, 0, 0.3],
            [0, 1, 0.3],  # Closer corners, farther face.
            [0, 0, 0.1],  # Unreferenced vertex at the query is not on the surface.
        ]
    )
    # Coincident faces with different indices pin the original face tie-break.
    vertices = np.vstack([vertices, vertices[3:6]])
    faces = np.array([[0, 1, 2], [10, 11, 12], [3, 4, 5], [6, 7, 8]])
    shirt = Layer(vertices, np.eye(len(vertices)), faces)
    under = vertices[[9, 9, 9]]
    slab = Layer(under.copy(), np.empty((0, 0)), np.array([[0, 1, 2]]))
    with patch.object(placket, "bind_to_surface", wraps=bind_to_surface) as search:
        layer, source = placket.bound_to_shirt(shirt, slab, under)

    np.testing.assert_array_equal(source, [12, 12, 12])
    np.testing.assert_array_equal(layer.weights[:, 10:], [[0.25, 0.25, 0.5]] * 3)
    assert all(len(call.args[0].faces) < len(faces) for call in search.call_args_list)


@pytest.mark.parametrize("index", [-1, 3])
def test_invalid_face_cannot_be_removed_by_the_patch(index: int) -> None:
    vertices = np.eye(3)
    layer = Layer(vertices, np.eye(3), np.array([[0, 1, 2], [0, 1, index]]))
    with pytest.raises(ValueError, match="face"):
        placket.bound_to_shirt(layer, layer, vertices)


def test_patch_keeps_the_nearest_corner_of_a_collapsed_face() -> None:
    """A zero-area face is still a valid binding on its edges or vertices."""
    vertices = np.eye(3)
    shirt = Layer(vertices, np.eye(3), np.array([[1, 1, 1], [2, 2, 2]]))
    under = np.zeros((3, 3))
    slab = Layer(under, np.empty((0, 0)), np.array([[0, 1, 2]]))
    layer, source = placket.bound_to_shirt(shirt, slab, under)
    np.testing.assert_array_equal(source, [1, 1, 1])
    np.testing.assert_array_equal(layer.weights, [[0, 1, 0]] * 3)


@pytest.mark.parametrize("faces", [np.array([[0, 1]]), np.array([[0.0, 1, 2]])])
def test_patch_rejects_malformed_triangles(faces: np.ndarray) -> None:
    layer = Layer(np.eye(3), np.eye(3), faces)
    with pytest.raises(ValueError, match="shirt faces"):
        placket.bound_to_shirt(layer, layer, layer.vertices)


def test_empty_slab_has_no_binding_rows() -> None:
    shirt = Layer(np.eye(3), np.eye(3), np.array([[0, 1, 2]]))
    empty = Layer(np.empty((0, 3)), np.empty((0, 0)), np.empty((0, 3), dtype=int))
    layer, source = placket.bound_to_shirt(shirt, empty, empty.vertices)
    assert layer.weights.shape == (0, 3)
    assert source.shape == (0,)
