"""Row-major face/option selection contract on a non-square distance grid (#17062).

The pre-push type check flags ``bind_to_surface``.  Whatever repair the typing
takes, the winner must stay the C-order (row-major) argmin of the ``(F, 4)``
distance matrix: ``face`` is the face row and ``option`` the option column.  A
square distance grid cannot tell row-major from column-major, so every case here
uses ``F != 4`` faces.  No mocks and no head asset: only synthetic triangles.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.model_appearance.face_basis_transfer import bind_to_surface
from src.shared.python.model_appearance.geometry import Mesh

pytestmark = pytest.mark.unit

# A unit right triangle replicated along +x, ten units apart: its (F, 4)
# distance matrix is non-square for any F != 4, and each query's nearest copy
# is unambiguous, so the winning face index pins the row/column mapping.
_COPIES = 6
_STEP = 10.0
_SQ = math.sqrt(0.5)


def _strip_mesh() -> Mesh:
    base = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    vertices = np.vstack([base + [_STEP * f, 0.0, 0.0] for f in range(_COPIES)])
    faces = np.array([[3 * f, 3 * f + 1, 3 * f + 2] for f in range(_COPIES)])
    return Mesh(vertices, faces)


@pytest.mark.parametrize(
    ("face", "offset", "weights", "gap"),
    [
        (0, (1.0, 1.0, 0.0), (0.0, 0.5, 0.5), _SQ),  # hypotenuse, first strip
        (5, (1.0, 1.0, 0.0), (0.0, 0.5, 0.5), _SQ),  # hypotenuse, last strip
        (3, (0.5, -1.0, 0.0), (0.5, 0.5, 0.0), 1.0),  # bottom edge, middle strip
    ],
)
def test_selected_face_is_the_row_major_argmin(face, offset, weights, gap) -> None:
    """bind_to_surface must return the C-order winner, not a transposed pick.

    divmod(flat, ncols) == unravel_index(flat, (nrows, ncols)) only because the
    argmin indexes the row-major flattening; a fix that swapped the shape or
    reversed the divmod would bind a different triangle and fail this.
    """
    mesh = _strip_mesh()
    query = np.array([[offset[0] + _STEP * face, offset[1], offset[2]]])
    binding = bind_to_surface(mesh, query)
    assert np.array_equal(binding.vertices[0], mesh.faces[face])
    assert np.allclose(binding.weights[0], weights, atol=1e-12)
    assert binding.gaps[0] == pytest.approx(gap)


def test_divmod_matches_unravel_index_on_non_square_grid() -> None:
    """The integer identity the fix leans on holds for every index of (6, 4)."""
    shape = (_COPIES, 4)
    for flat in range(shape[0] * shape[1]):
        assert divmod(flat, shape[1]) == tuple(
            int(x) for x in np.unravel_index(flat, shape)
        )
