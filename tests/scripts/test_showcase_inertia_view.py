"""Blender flag for the inertia view; no Blender or private assets needed (#18129)."""

import numpy as np
import pytest

from scripts.showcase_inertia_view import ellipsoid_matrix, parse_args, visible_layers

pytestmark = pytest.mark.unit


def test_view_is_off_by_default_and_scene_arguments_pass_through() -> None:
    options, scene = parse_args(["--scene", "s.py", "--out", "o", "--", "swing", "24"])
    assert options.inertia_view == "off"
    assert scene == ["swing", "24"]
    assert visible_layers("off") == {"skin": "unchanged", "solids": False}


def test_modes_need_the_exported_view() -> None:
    base = ["--scene", "s.py", "--out", "o", "--inertia-view"]
    with pytest.raises(SystemExit):
        parse_args([*base, "ghost"])
    options, _ = parse_args([*base, "solid", "--view", "v"])
    assert visible_layers(options.inertia_view) == {"skin": "hidden", "solids": True}
    assert visible_layers("ghost") == {"skin": "ghost", "solids": True}
    with pytest.raises(ValueError):
        visible_layers("x-ray")


def test_matrix_maps_the_unit_sphere_onto_the_true_ellipsoid() -> None:
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    matrix = ellipsoid_matrix(
        np.array([1.0, 2.0, 3.0]), turn, np.array([0.3, 0.2, 0.001])
    )
    np.testing.assert_allclose(matrix @ [1, 0, 0, 1], [1.0, 2.3, 3.0, 1.0])
    np.testing.assert_allclose(matrix @ [0, 0, 1, 1], [1.0, 2.0, 3.001, 1.0])
    with pytest.raises(ValueError, match="positive"):
        ellipsoid_matrix(np.zeros(3), turn, np.array([0.3, np.nan, 0.1]))
