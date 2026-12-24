"""Polo trim rings grown from the shirt's own open edges (#17211)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.shared.python.model_appearance import body_skin_attire as attire
from src.shared.python.model_appearance import body_skin_dress as dress
from src.shared.python.model_appearance import body_skin_fit as fit
from src.shared.python.model_appearance import body_skin_mesh as mesh
from src.shared.python.model_appearance import body_skin_trim as trim
from src.shared.python.model_appearance.mesh_penetration import signed_mesh_distances
from tests.unit.model_appearance.test_body_skin_fit import _subject

pytestmark = pytest.mark.unit

SKIN = fit.load_body_skin()
FITTED = fit.fit_body_skin(SKIN, _subject(), fit.load_fit_settings())
LAYERS = dress.dress_skin(SKIN, FITTED, SKIN.weights, dress.load_dress_settings())
SHIRT, BARE = LAYERS["shirt"], LAYERS["skin"]
_ATTIRES = attire.load_attire_settings()
SETTINGS = _ATTIRES.attires[_ATTIRES.default].trim
assert SETTINGS is not None
TRIMS = trim.shirt_trims(SHIRT, BARE, SETTINGS)


def _enclosed(points: np.ndarray, layer: dress.Layer) -> np.ndarray:
    """Winding number of ``layer`` about ``points``: 1 inside, 0 outside.

    Each open edge loop is first capped by a fan to its centre, so inside is
    exact (summed solid angles), with no nearest-sample guess.
    """
    vertices, faces = layer.vertices, layer.faces
    for loop in mesh.open_loops(vertices, faces):
        hub = len(vertices)
        vertices = np.vstack([vertices, vertices[loop.vertices].mean(axis=0)])
        cap = [[second, first, hub] for first, second in loop.edges]
        faces = np.vstack([faces, cap])
    total = np.zeros(len(points))
    for row, point in enumerate(points):
        a, b, c = (vertices[faces[:, k]] - point for k in range(3))
        la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
        top = np.einsum("ij,ij->i", a, np.cross(b, c))
        low = la * lb * lc + lc * np.einsum("ij,ij->i", a, b)
        low += la * np.einsum("ij,ij->i", b, c) + lb * np.einsum("ij,ij->i", c, a)
        total[row] = np.arctan2(top, low).sum() / (2.0 * np.pi)
    return total


def test_the_shirt_has_one_neck_and_two_sleeve_openings() -> None:
    loops = trim.shirt_openings(SHIRT.vertices, SHIRT.faces)
    assert sorted(loops) == ["cuff_l", "cuff_r", "neck"]
    centre = {k: SHIRT.vertices[v].mean(axis=0) for k, v in loops.items()}
    assert centre["cuff_r"][1] < -0.1 < abs(centre["neck"][1]) < 0.1
    assert centre["cuff_l"][1] > 0.1 and centre["neck"][2] > centre["cuff_l"][2]
    with pytest.raises(ValueError, match="opening"):
        trim.shirt_openings(BARE.vertices, BARE.faces)


@pytest.mark.parametrize("name", trim.TRIMS)
def test_each_trim_is_one_closed_ring_round_its_opening(name: str) -> None:
    """A closed tube: every edge has two faces, one piece, Euler number zero."""
    layer, source = TRIMS[name].layer, TRIMS[name].source
    loops = trim.shirt_openings(SHIRT.vertices, SHIRT.faces)
    opening = loops[name if name in loops else "neck"]
    assert set(source) == set(opening), "a station is missing: the ring is open"
    sides = np.sort(layer.faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    edges, count = np.unique(sides, axis=0, return_counts=True)
    assert np.all(count == 2) and not mesh.open_loops(layer.vertices, layer.faces)
    assert len(layer.vertices) - len(edges) + len(layer.faces) == 0
    a, b, c = (layer.vertices[layer.faces[:, k]] for k in range(3))
    assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() > 0.0  # faces outward


@pytest.mark.parametrize("name", trim.TRIMS)
def test_no_trim_vertex_is_inside_the_shirt_or_the_body(name: str) -> None:
    points = TRIMS[name].layer.vertices
    assert np.abs(_enclosed(points, SHIRT)).max() < 0.5
    middle = np.array([[0.02, 0.0, 0.3]])  # the check sees the chest as inside
    assert _enclosed(middle, SHIRT)[0] == pytest.approx(1.0, abs=1e-6)
    for solid in (SHIRT, BARE):  # exact distance to the nearest triangle
        apart = signed_mesh_distances(points, trim.closed_solid(solid))
        assert apart.min() >= 0.001, (name, apart.min())


@pytest.mark.parametrize("name", trim.TRIMS)
def test_trim_carries_the_weights_of_its_source_vertices(name: str) -> None:
    made = TRIMS[name]
    assert np.array_equal(made.layer.weights, SHIRT.weights[made.source])


def test_the_collar_stands_and_its_leaf_folds_down_to_a_tipped_edge() -> None:
    neck = trim.shirt_openings(SHIRT.vertices, SHIRT.faces)["neck"]
    collar, tip = (TRIMS[k].layer.vertices for k in ("collar", "collar_tip"))
    back = neck[np.argmin(SHIRT.vertices[neck, 0])]
    rim = SHIRT.vertices[back]
    at_back = collar[TRIMS["collar"].source == back] - rim
    edge = tip[TRIMS["collar_tip"].source == back] - rim
    assert at_back[:, 2].max() > 0.7 * SETTINGS.stand_m  # stands up the neck
    assert edge[:, 2].max() < at_back[:, 2].max() - 0.5 * SETTINGS.leaf_m  # folds
    assert edge[:, 0].mean() < at_back[:, 0].max()  # outside the stand


@pytest.mark.parametrize(
    "change",
    [{"stand_m": 0.0}, {"leaf_m": float("nan")}, {"tip_m": 0.1}, {"opening_deg": 95}],
)
def test_bad_trim_settings_raise(change: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(SETTINGS, **change)
