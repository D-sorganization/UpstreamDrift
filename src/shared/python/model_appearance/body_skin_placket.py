"""Placket and buttons of the skinned golfer's polo (#17211).

A strip of cloth down the front of the shirt skin from under the collar, with two
flat buttons on its centre line. Each grid point of the strip is at the shirt's
front-most depth, lifted ``gap_m`` along the normal, with the weights of the
shirt's surface there. A button has the one blend under its centre and moves as
one piece, so it sits below the 70 mm over which the neck's share fades out and
the strip bends.

The fitted rest space has x forward, y to the subject's left and z up. Values
are in ``attire_settings.json``. Appearance only; headless.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from src.shared.python.model_appearance.body_skin_dress import Layer
from src.shared.python.model_appearance.body_skin_mesh import (
    Faces,
    open_loops,
    vertex_normals,
)
from src.shared.python.model_appearance.body_skin_trim import (
    Array,
    Ints,
    Trim,
    check_sizes,
    shirt_openings,
)
from src.shared.python.model_appearance.face_basis_transfer import bind_to_surface
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.head_features import front_depth

PLACKET = ("placket", "buttons")
_COLUMNS, _ROWS = 9, 33  # grid of the strip: about 4 mm a cell
_RIM = 32  # points round a button
_LINE_STEP = 0.001  # metres of height between samples of the shirt's front line


@dataclass(frozen=True)
class PlacketSettings:
    """Placket and buttons: sizes in metres, the cloth's shade and a colour."""

    button_rgba: tuple[float, ...]
    shade: float
    start_m: float
    length_m: float
    width_m: float
    gap_m: float
    thickness_m: float
    button_m: float
    button_thickness_m: float
    button_gap_m: float
    button_drop_m: float
    button_spacing_m: float

    def __post_init__(self) -> None:
        """Raises ``ValueError`` for a size that is not positive or cannot fit."""
        if self.button_rgba is None:
            raise ValueError("the placket's buttons need a colour")
        check_sizes(self, "placket")
        if self.thickness_m >= 2.0 * self.gap_m:
            raise ValueError("placket needs thickness_m < 2 gap_m")
        if self.button_m >= min(self.width_m, self.button_spacing_m):
            raise ValueError("placket button_m must be under width_m and the spacing")
        low = self.length_m - self.button_drop_m - self.button_spacing_m
        if 0.5 * self.button_m >= min(self.button_drop_m, low):
            raise ValueError("placket buttons hang over an end of its length_m")

    def rgba(self, name: str, shirt_rgba: Sequence[float]) -> tuple[float, ...]:
        """Colour of ``name``; the placket's is ``shirt_rgba``, ``shade`` as bright."""
        if name not in PLACKET:
            raise ValueError(f"unknown placket piece {name!r}; known: {PLACKET}")
        if name == "buttons":
            return self.button_rgba
        red, green, blue, alpha = shirt_rgba
        return (*(min(1.0, self.shade * v) for v in (red, green, blue)), alpha)


def closed_slab(sheet: Array, faces: Faces, normal: Array, thickness: float) -> Layer:
    """Closed solid of ``thickness`` about an open ``sheet``, without weights.

    ``faces`` turn towards ``normal``. The front vertices come first, then the back's.
    """
    half, count = 0.5 * thickness * normal, len(sheet)
    solid = [faces, faces[:, ::-1] + count]
    for loop in open_loops(sheet, faces):
        a, b = loop.edges.T
        walls = [[b, a, a + count], [b, a + count, b + count]]
        solid += [np.column_stack(wall) for wall in walls]
    points = np.vstack([sheet + half, sheet - half])
    return Layer(points, np.empty((0, 0)), np.vstack(solid))


def shirt_front(shirt: Layer, across_and_up: Array, piece: str) -> Array:
    """The shirt's front-most depth at each (y, z); ``ValueError`` if ``piece`` is off."""
    depth = front_depth(Mesh(shirt.vertices, shirt.faces), across_and_up)
    if not np.isfinite(depth).all():
        raise ValueError(f"the {piece} runs off the shirt's front")
    return depth


def front_neck_height(shirt: Layer) -> float:
    """Height of the frontmost neck vertex in the fitted shirt."""
    neck = shirt.vertices[shirt_openings(shirt.vertices, shirt.faces)["neck"]]
    return float(neck[int(np.argmax(neck[:, 0])), 2])


def _front_line(shirt: Layer, settings: PlacketSettings) -> Array:
    """Heights of the strip's rows, evenly spaced along the shirt's front line."""
    rows = settings.start_m + settings.length_m * np.linspace(0.0, 1.0, _ROWS)
    below = np.arange(0.0, rows[-1] + _LINE_STEP, _LINE_STEP)
    heights = front_neck_height(shirt) - below - 1e-6  # just under the edge
    depth = shirt_front(
        shirt, np.column_stack([np.zeros_like(heights), heights]), "placket"
    )
    along = np.cumsum(np.hypot(np.diff(depth, prepend=depth[0]), _LINE_STEP))
    return np.asarray(np.interp(rows, along - _LINE_STEP, heights))


def _shirt_patch(shirt: Layer, anchors: Array) -> Mesh:
    """Keep all possible nearest faces, in their original tie-breaking order."""
    faces = shirt.faces
    if not len(anchors) or not faces.size:
        return Mesh(shirt.vertices, faces)
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or not np.issubdtype(faces.dtype, np.integer)
    ):
        raise ValueError("shirt faces must be triangles of integer indices")
    if faces.min() < 0 or faces.max() >= len(shirt.vertices):
        raise ValueError("shirt face index out of range")
    triangles = shirt.vertices[faces]
    # Every referenced corner is on the surface, so its distance bounds
    # the distance to the nearest face from above. Expand the anchors' box
    # by the largest such bound and keep even faces that just touch it.
    corners = cKDTree(triangles.reshape(-1, 3))
    distances, _ = corners.query(anchors)
    reach = np.nextafter(np.max(distances), np.inf)
    low, high = anchors.min(axis=0) - reach, anchors.max(axis=0) + reach
    overlap = (triangles.max(axis=1) >= low) & (triangles.min(axis=1) <= high)
    return Mesh(shirt.vertices, faces[overlap.all(axis=1)])


def bound_to_shirt(shirt: Layer, slab: Layer, under: Array) -> tuple[Layer, Ints]:
    """Return shirt weights and dominant source indices in slab vertex order.

    Each slab vertex needs one finite 3-D anchor on the shirt. Both sides of
    the cloth share anchors, as do all vertices of each rigid button.
    """
    if under.shape != (len(slab.vertices), 3):
        raise ValueError("expected one 3-D shirt anchor per slab vertex")
    anchors, inverse = np.unique(under, axis=0, return_inverse=True)
    bound = bind_to_surface(_shirt_patch(shirt, anchors), anchors)
    weights = np.einsum("nc,ncb->nb", bound.weights, shirt.weights[bound.vertices])
    most = bound.weights.argmax(axis=1)[:, None]
    source = np.take_along_axis(bound.vertices, most, axis=1)[:, 0]
    rows = inverse.ravel()  # NumPy 2.0.0 may return a column for axis=0.
    return Layer(slab.vertices, weights[rows], slab.faces), source[rows]


def _button(centre: Array, normal: Array, settings: PlacketSettings) -> Layer:
    """A flat disc about ``centre`` that faces ``normal``."""
    turn = np.linspace(0.0, 2.0 * np.pi, _RIM, endpoint=False)
    rim = 0.5 * settings.button_m * np.column_stack([np.cos(turn), np.sin(turn)])
    flat = np.vstack([np.zeros(2), 0.75 * rim[::2], rim])
    side = np.cross([0.0, 0.0, 1.0], normal)
    side = side / np.linalg.norm(side)
    sheet = centre + flat @ np.stack([side, np.cross(normal, side)])
    faces = Delaunay(flat).simplices.astype(np.int64)
    return closed_slab(sheet, faces, normal, settings.button_thickness_m)


def shirt_placket(shirt: Layer, settings: PlacketSettings) -> dict[str, Trim]:
    """The ``PLACKET`` pieces worn on ``shirt``, by name.

    The layer is in the fitted rest pose. Postconditions: the placket is one
    closed solid and ``buttons`` two of equal size, the upper first, all with
    outward faces; a vertex's weights are the shirt surface's under it, one blend
    per button. Raises ``ValueError`` for a mesh without a shirt's openings or
    a placket that runs off its front.
    """
    rows = _front_line(shirt, settings)
    across = np.linspace(-0.5, 0.5, _COLUMNS) * settings.width_m
    flat = np.stack(np.meshgrid(across, rows), axis=-1).reshape(-1, 2)
    foot = np.column_stack([shirt_front(shirt, flat, "placket"), flat])
    faces = Delaunay(flat).simplices.astype(np.int64)  # y to z turns about +x
    normal = vertex_normals(foot, faces)
    sheet = foot + settings.gap_m * normal
    strip = closed_slab(sheet, faces, normal, settings.thickness_m)
    placket, source = bound_to_shirt(shirt, strip, np.vstack([foot, foot]))

    down = np.linspace(0.0, settings.length_m, _ROWS)
    middle = np.arange(_ROWS) * _COLUMNS + _COLUMNS // 2
    lift = 0.5 * settings.thickness_m + settings.button_gap_m
    discs, unders = [], []
    for at in settings.button_drop_m + settings.button_spacing_m * np.arange(2):
        seat, facing, under = (
            np.array([np.interp(at, down, column) for column in line.T])
            for line in (sheet[middle], normal[middle], foot[middle])
        )
        facing = facing / np.linalg.norm(facing)
        discs.append(_button(seat + lift * facing, facing, settings))
        unders.append(np.broadcast_to(under, discs[-1].vertices.shape))
    points = np.vstack([disc.vertices for disc in discs])
    pair_faces = np.vstack([discs[0].faces, discs[1].faces + len(unders[0])])
    pair = Layer(points, np.empty((0, 0)), pair_faces)
    buttons, held = bound_to_shirt(shirt, pair, np.vstack(unders))
    return {"placket": Trim(placket, source), "buttons": Trim(buttons, held)}
