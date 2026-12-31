"""The polo's front placket and its two buttons, laid on the shirt (#17211)."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from src.shared.python.model_appearance import body_skin_dress as dress
from src.shared.python.model_appearance import body_skin_mesh as mesh
from src.shared.python.model_appearance import body_skin_placket as placket
from src.shared.python.model_appearance import body_skin_trim as trim
from src.shared.python.model_appearance.mesh_penetration import signed_mesh_distances
from tests.unit.model_appearance.test_body_skin_trim import (
    _ATTIRES,
    BARE,
    SHIRT,
    TRIMS,
)

pytestmark = pytest.mark.unit

_settings = _ATTIRES.attires[_ATTIRES.default].placket
if _settings is None:
    raise AssertionError("the default polo requires placket settings")
SETTINGS = _settings
MADE = placket.shirt_placket(SHIRT, SETTINGS)
STRIP, BUTTONS = (MADE[name].layer for name in placket.PLACKET)
DISCS = np.split(np.arange(len(BUTTONS.vertices)), 2)
NECK = SHIRT.vertices[trim.shirt_openings(SHIRT.vertices, SHIRT.faces)["neck"]]


def _apart(points: np.ndarray, layer: dress.Layer) -> np.ndarray:
    return signed_mesh_distances(points, trim.closed_solid(layer))


@pytest.mark.parametrize("name", placket.PLACKET)
def test_no_placket_or_button_vertex_is_inside_the_shirt_or_the_body(
    name: str,
) -> None:
    for solid in (SHIRT, BARE):
        apart = _apart(MADE[name].layer.vertices, solid)
        assert apart.min() >= 0.0005, (name, apart.min())


@pytest.mark.parametrize(("name", "pieces"), [("placket", 1), ("buttons", 2)])
def test_each_piece_is_a_closed_solid_facing_outward(name: str, pieces: int) -> None:
    """Every edge has two faces; each piece is a ball: Euler number two."""
    layer = MADE[name].layer
    sides = np.sort(layer.faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    edges, count = np.unique(sides, axis=0, return_counts=True)
    assert np.all(count == 2) and not mesh.open_loops(layer.vertices, layer.faces)
    assert len(layer.vertices) - len(edges) + len(layer.faces) == 2 * pieces
    a, b, c = (layer.vertices[layer.faces[:, k]] for k in range(3))
    assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() > 0.0


def test_the_placket_is_a_strip_down_the_front_from_under_the_collar() -> None:
    points = STRIP.vertices
    assert np.ptp(points[:, 1]) == pytest.approx(SETTINGS.width_m, abs=1e-3)
    assert abs(points[:, 1].mean()) < 1e-3 and points[:, 0].min() > 0.0
    middle = points[np.abs(points[:, 1]) < 1e-3]
    ends = middle[[middle[:, 2].argmax(), middle[:, 2].argmin()]]
    long = np.linalg.norm(ends[0] - ends[1])
    assert long == pytest.approx(SETTINGS.length_m, abs=0.05 * SETTINGS.length_m)
    front = NECK[NECK[:, 0].argmax()]
    assert front[2] - 0.02 < points[:, 2].max() <= front[2]  # at or below the edge
    collar = TRIMS["collar"].layer.vertices
    low = collar[collar[:, 0] > 0.09][:, 2].min()
    assert points[:, 2].min() < low - 0.05  # shows well below the collar points


def test_placket_and_buttons_keep_clear_of_the_collar() -> None:
    for made in MADE.values():
        assert _apart(made.layer.vertices, TRIMS["collar"].layer).min() >= 0.0005


def test_stitches_run_down_both_edges_and_leave_the_button_seats_flat() -> None:
    """The front rises in two rows of discrete stitches over the plain backing."""
    front, back = np.split(STRIP.vertices, 2)
    relief = np.linalg.norm(front - back, axis=1) - SETTINGS.thickness_m
    raised = front[relief > 0.0001]
    assert 0.0001 < relief.max() < 0.0004
    assert np.all(np.abs(raised[:, 1]) > SETTINGS.button_m / 2)
    for side in (-1, 1):
        line = raised[side * raised[:, 1] > 0]
        assert np.ptp(line[:, 2]) > 0.8 * SETTINGS.length_m
        assert np.ptp(line[:, 1]) < 0.001
        pitch = np.linalg.norm(np.diff(line, axis=0), axis=1)
        assert np.all((pitch > 0.002) & (pitch < 0.006))


def test_two_flat_buttons_sit_on_the_placket_centre_line() -> None:
    centres = [BUTTONS.vertices[ids].mean(axis=0) for ids in DISCS]
    for ids, centre in zip(DISCS, centres, strict=True):
        assert abs(centre[1]) < 1e-4
        spread = BUTTONS.vertices[ids] - centre
        across, thick = (np.linalg.svd(spread)[2] @ spread.T)[[0, 2]]
        assert np.ptp(across) == pytest.approx(SETTINGS.button_m, rel=0.02)
        assert np.ptp(thick) == pytest.approx(SETTINGS.button_thickness_m, abs=1e-6)
    apart = np.linalg.norm(centres[0] - centres[1])
    assert apart == pytest.approx(SETTINGS.button_spacing_m, rel=0.05)
    seat = _apart(BUTTONS.vertices, STRIP)  # on the cloth, neither in it nor afloat
    assert 0.0 < seat.min() < 0.001 and seat.max() < 0.004


def test_weights_are_the_shirts_and_each_button_is_one_piece() -> None:
    """Weights that vary evenly over the shirt are read back between its vertices."""
    across = 0.5 + SHIRT.vertices[:, 1]  # 0.5 + y, affine: exact on every face
    plain = dress.Layer(
        SHIRT.vertices, np.column_stack([across, 1.0 - across]), SHIRT.faces
    )
    made = placket.shirt_placket(plain, SETTINGS)["placket"].layer
    assert made.weights[:, 0] == pytest.approx(0.5 + made.vertices[:, 1], abs=1e-3)
    assert made.weights.sum(axis=1) == pytest.approx(1.0, abs=1e-12)
    for name in placket.PLACKET:  # the nearest shirt vertex is a source of each
        held = SHIRT.weights[MADE[name].source] * MADE[name].layer.weights
        assert np.all(held.sum(axis=1) > 0.0), name
    for ids in DISCS:
        assert np.ptp(BUTTONS.weights[ids], axis=0).max() == 0.0


@pytest.mark.parametrize(
    "change",
    [
        {"width_m": 0.0},
        {"length_m": float("nan")},
        {"button_m": 0.04},  # wider than the placket
        {"button_spacing_m": 0.2},  # the lower button would hang off the end
        {"button_spacing_m": 0.005},  # the buttons would overlap
        {"button_drop_m": 0.001},  # the upper button would hang off the top
        {"gap_m": 0.0005},  # the placket's back would lie in the shirt
        {"button_rgba": None},
    ],
)
def test_bad_placket_settings_raise(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="placket"):
        dataclasses.replace(SETTINGS, **change)


def test_a_placket_that_runs_off_the_shirt_raises() -> None:
    with pytest.raises(ValueError, match="placket"):
        placket.shirt_placket(SHIRT, dataclasses.replace(SETTINGS, length_m=0.9))
