"""The polo's chest crest: a shield and its mark on the left chest (#17211)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.shared.python.model_appearance import body_skin_crest as crest
from src.shared.python.model_appearance import body_skin_dress as dress
from src.shared.python.model_appearance import body_skin_mesh as mesh
from src.shared.python.model_appearance import body_skin_trim as trim
from tests.unit.model_appearance.test_body_skin_placket import MADE as PLACKET
from tests.unit.model_appearance.test_body_skin_placket import NECK, _apart
from tests.unit.model_appearance.test_body_skin_trim import (
    _ATTIRES,
    BARE,
    SHIRT,
    TRIMS,
)

pytestmark = pytest.mark.unit

SETTINGS = _ATTIRES.attires[_ATTIRES.default].crest
assert SETTINGS is not None
MADE = crest.shirt_crest(SHIRT, SETTINGS)
SHIELD, MARK = (MADE[name].layer for name in crest.CREST)


@pytest.mark.parametrize("name", crest.CREST)
def test_no_crest_vertex_is_inside_the_shirt_or_the_body(name: str) -> None:
    for solid in (SHIRT, BARE):
        apart = _apart(MADE[name].layer.vertices, solid)
        assert apart.min() >= 0.0005, (name, apart.min())
    assert _apart(MADE[name].layer.vertices, SHIRT).max() < 0.004  # nor afloat


@pytest.mark.parametrize("name", crest.CREST)
def test_each_piece_is_one_closed_solid_facing_outward(name: str) -> None:
    layer = MADE[name].layer
    sides = np.sort(layer.faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    edges, count = np.unique(sides, axis=0, return_counts=True)
    assert np.all(count == 2) and not mesh.open_loops(layer.vertices, layer.faces)
    assert set(layer.faces.ravel()) == set(range(len(layer.vertices)))
    assert len(layer.vertices) - len(edges) + len(layer.faces) == 2
    a, b, c = (layer.vertices[layer.faces[:, k]] for k in range(3))
    centred = a - layer.vertices.mean(axis=0)
    assert np.einsum("ij,ij->i", centred, np.cross(b - a, c - a)).sum() > 0.0


def test_the_crest_is_a_few_centimetres_on_the_golfers_left_chest() -> None:
    """The rest space has x forward and z up, so the golfer's left is +y."""
    left_sleeve = trim.shirt_openings(SHIRT.vertices, SHIRT.faces)["cuff_l"]
    assert SHIRT.vertices[left_sleeve][:, 1].min() > 0.1
    points = SHIELD.vertices
    assert points[:, 1].min() > 0.05 and points[:, 1].max() < 0.12
    assert points[:, 0].min() > 0.09  # on the front
    below = NECK[NECK[:, 0].argmax(), 2] - points[:, 2]
    assert below.min() > 0.05 and below.max() < 0.16
    _, _, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    long, wide = np.ptp(points @ axes.T, axis=0)[:2]
    assert wide == pytest.approx(SETTINGS.width_m, rel=0.05)
    assert 0.03 < long < 0.05 and long == pytest.approx(1.52 * wide, rel=0.05)


def test_the_mark_lies_on_the_shield_and_inside_its_rim() -> None:
    seat = _apart(MARK.vertices, SHIELD)
    assert seat.min() > 0.0 and seat.max() < 0.002
    for axis in (1, 2):
        inner, outer = MARK.vertices[:, axis], SHIELD.vertices[:, axis]
        assert outer.min() + 0.002 < inner.min() < inner.max() < outer.max() - 0.002


def test_the_crest_keeps_clear_of_the_placket_and_the_collar() -> None:
    for made in MADE.values():
        for other in PLACKET.values():
            assert _apart(made.layer.vertices, other.layer).min() > 0.02
        for part in ("collar", "collar_tip"):
            assert _apart(made.layer.vertices, TRIMS[part].layer).min() > 0.01


def test_weights_are_the_shirts() -> None:
    """Weights that vary evenly over the shirt are read back between its vertices."""
    across = 0.5 + SHIRT.vertices[:, 1]  # affine: exact on every face
    plain = dress.Layer(
        SHIRT.vertices, np.column_stack([across, 1.0 - across]), SHIRT.faces
    )
    made = crest.shirt_crest(plain, SETTINGS)["crest"].layer
    assert made.weights[:, 0] == pytest.approx(0.5 + made.vertices[:, 1], abs=2e-3)
    near = np.linalg.norm(SHIRT.vertices - SHIELD.vertices.mean(axis=0), axis=1) < 0.05
    bones = SHIRT.weights[near].max(axis=0) > 0.0
    for name in crest.CREST:
        weights = MADE[name].layer.weights
        assert weights.min() >= 0.0
        assert weights.sum(axis=1) == pytest.approx(1.0, abs=1e-9)
        assert not weights[:, ~bones].any()  # only bones of the shirt there
        held = SHIRT.weights[MADE[name].source] * weights
        assert np.all(held.sum(axis=1) > 0.0), name


@pytest.mark.parametrize(
    "change",
    [
        {"width_m": 0.0},
        {"drop_m": float("nan")},
        {"left_m": -0.08},  # the golfer's right
        {"left_m": 0.01},  # over the midline
        {"width_m": "wide"},
        {"gap_m": 0.0004},  # the shield's back would lie in the shirt
        {"mark_gap_m": 0.0002},  # the mark's back would lie in the shield
        {"shield_rgba": None},
        {"mark_rgba": None},
    ],
)
def test_bad_crest_settings_raise(change: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="crest"):
        dataclasses.replace(SETTINGS, **change)


def test_a_crest_off_the_shirt_or_over_the_placket_raises() -> None:
    with pytest.raises(ValueError, match="crest"):
        crest.shirt_crest(SHIRT, dataclasses.replace(SETTINGS, drop_m=0.9))
    with pytest.raises(ValueError, match="crest"):
        SETTINGS.rgba("placket")
    near = dataclasses.replace(SETTINGS, left_m=0.02)
    with pytest.raises(ValueError, match="crest.*placket"):
        dataclasses.replace(_ATTIRES.attires[_ATTIRES.default], crest=near)
