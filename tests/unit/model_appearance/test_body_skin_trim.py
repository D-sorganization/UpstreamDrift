"""Trim rings grown from the garments' own open edges: polo and belt (#17211)."""

from __future__ import annotations

import dataclasses
import functools

import numpy as np
import pytest
from scipy.spatial import cKDTree

from src.shared.python.model_appearance import body_skin_attire as attire
from src.shared.python.model_appearance import body_skin_dress as dress
from src.shared.python.model_appearance import body_skin_fit as fit
from src.shared.python.model_appearance import body_skin_mesh as mesh
from src.shared.python.model_appearance import body_skin_trim as trim
from src.shared.python.model_appearance.mesh_penetration import (
    count_self_intersections,
    signed_mesh_distances,
)
from tests.unit.model_appearance.test_body_skin_fit import _subject

pytestmark = pytest.mark.unit

SKIN = fit.load_body_skin()
FITTED = fit.fit_body_skin(SKIN, _subject(), fit.load_fit_settings())
LAYERS = dress.dress_skin(SKIN, FITTED, SKIN.weights, dress.load_dress_settings())
SHIRT, BARE, TROUSERS = LAYERS["shirt"], LAYERS["skin"], LAYERS["trousers"]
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
    _assert_closed_ring(layer)


def _assert_closed_ring(layer: dress.Layer) -> None:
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


@pytest.mark.parametrize("name", trim.TRIMS[2:])
def test_a_cuff_carries_the_weights_of_its_source_vertices(name: str) -> None:
    made = TRIMS[name]
    assert np.array_equal(made.layer.weights, SHIRT.weights[made.source])


@pytest.mark.parametrize("name", trim.TRIMS[:2])
def test_the_collar_weights_are_its_sources_evened_round_the_ring(name: str) -> None:
    """No step between stations: the folded collar is one piece when posed."""
    made = TRIMS[name]
    assert np.allclose(made.layer.weights.sum(axis=1), 1.0)
    assert made.layer.weights.min() >= 0.0
    apart = made.layer.weights - SHIRT.weights[made.source]
    assert 0.0 < np.abs(apart).max() < 0.2
    held = SHIRT.weights[made.source] * made.layer.weights
    assert np.all(held.sum(axis=1) > 0.0)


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


def _collar_centre() -> np.ndarray:
    """The collar's centre path, station by station, from its two offset sides.

    ``_tube`` lays each station's outline forward along the path and back on the
    other side of the cloth, so the mean of a step and its reverse is the path.
    """
    made = TRIMS["collar"]
    neck = trim.shirt_openings(SHIRT.vertices, SHIRT.faces)["neck"]
    sides = len(made.layer.vertices) // len(neck)
    ring = made.layer.vertices.reshape(len(neck), sides, 3)
    return 0.5 * (ring[:, : sides // 2] + ring[:, sides // 2 :][:, ::-1])


def test_the_collar_fold_rolls_rather_than_creases() -> None:
    """A tailored collar turns round its fold: no corner of a hand's turn."""
    step = np.diff(_collar_centre(), axis=1)
    along = step / np.linalg.norm(step, axis=2, keepdims=True)
    cosine = np.einsum("ijk,ijk->ij", along[:, 1:], along[:, :-1])
    turn = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    assert turn.max() <= 45.0, turn.max()  # a crease turns by a right angle


def test_the_collar_points_rest_clear_over_the_clavicle() -> None:
    """The front points sit forward of the neck and off the bare body."""
    neck = SHIRT.vertices[trim.shirt_openings(SHIRT.vertices, SHIRT.faces)["neck"]]
    hem = _collar_centre()[:, -1]
    points = hem[hem[:, 0] > neck.mean(axis=0)[0] + 0.02]
    assert len(points) >= 4
    assert signed_mesh_distances(points, trim.closed_solid(BARE)).min() >= 0.001


def test_the_collar_does_not_cross_itself() -> None:
    made = TRIMS["collar"].layer
    assert count_self_intersections(made.vertices, made.faces) == 0


@pytest.mark.parametrize(
    "change",
    [
        {"stand_m": 0.0},
        {"leaf_m": float("nan")},
        {"tip_m": 0.1},
        {"opening_deg": 95},
        {"flare_m": 0.0},
    ],
)
def test_bad_trim_settings_raise(change: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(SETTINGS, **change)


@functools.cache
def _belt() -> dict[str, trim.Trim]:
    return trim.waist_belt(TROUSERS, _ATTIRES.attires[_ATTIRES.default].belt)


@pytest.mark.parametrize("worn", ["trousers", "shirt", "body"])
def test_no_belt_or_buckle_vertex_is_inside_garments_or_body(worn: str) -> None:
    """None is within 2 mm of either garment or of the whole, undressed body."""
    whole = dress.Layer(FITTED.vertices, SKIN.weights, SKIN.faces)
    solid = trim.closed_solid(LAYERS.get(worn, whole))
    for name, made in _belt().items():
        apart = signed_mesh_distances(made.layer.vertices, solid)
        assert apart.min() >= 0.002, (name, apart.min())


def test_belt_and_buckle_are_closed_rings_apart_from_each_other() -> None:
    assert sorted(_belt()) == ["belt", "buckle"]
    for made in _belt().values():
        _assert_closed_ring(made.layer)
    belt = trim.closed_solid(_belt()["belt"].layer)
    for points in (TROUSERS.vertices, _belt()["buckle"].layer.vertices):
        near = points[points[:, 2] > 0.0]
        assert signed_mesh_distances(near, belt).min() >= 0.001


def test_the_belt_covers_the_waist_edge_and_the_shirt_ends_inside() -> None:
    """The junction that shows is the trousers' edge; the shirt's hem is within."""
    waist = mesh.open_loops(TROUSERS.vertices, TROUSERS.faces)[0].vertices
    belt = _belt()["belt"].layer.vertices.reshape(len(waist), -1, 3)
    edge = TROUSERS.vertices[waist]
    assert np.all(belt[:, :, 2].min(axis=1) < edge[:, 2] - 0.02)
    cloth = TROUSERS.vertices[TROUSERS.vertices[:, 2] > edge[:, 2].min()]
    near = cKDTree(belt.mean(axis=1)[:, :2]).query(cloth[:, :2])[1]
    assert np.all(cloth[:, 2] < belt[near, :, 2].max(axis=1))  # the cloth's rim too
    hem = min(mesh.open_loops(SHIRT.vertices, SHIRT.faces), key=lambda o: o.height_m)
    inside = SHIRT.vertices[hem.vertices]
    assert signed_mesh_distances(inside, trim.closed_solid(TROUSERS)).max() < 0.0


def test_the_buckle_sits_at_the_front_centre_and_moves_as_one_piece() -> None:
    belt, buckle = _belt()["belt"], _belt()["buckle"]
    middle = buckle.layer.vertices.mean(axis=0)
    assert abs(middle[1]) < 0.003 and middle[0] > belt.layer.vertices[:, 0].max()
    assert len(set(buckle.source)) == 1
    assert np.array_equal(buckle.layer.weights, TROUSERS.weights[buckle.source])
    # the belt's are the trousers' too, evened along the ring: each row's mean stays
    apart = belt.layer.weights - TROUSERS.weights[belt.source]
    waist = mesh.open_loops(TROUSERS.vertices, TROUSERS.faces)[0].vertices
    rows = apart.reshape(len(waist), -1, apart.shape[1]).mean(axis=0)
    assert np.abs(rows).max() < 1e-12 and np.abs(apart).max() < 0.2
    assert belt.layer.weights.min() >= 0.0
    with pytest.raises(ValueError, match="waist"):
        trim.waist_belt(BARE, _ATTIRES.attires[_ATTIRES.default].belt)
