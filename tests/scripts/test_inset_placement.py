"""Video 09 recoil-inset placement contract, in 3D-pane pixels."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.inset_placement import inset_alpha, overlaps, place_inset
from scripts.shaft_overlay import rendered_mesh

pytestmark = pytest.mark.unit

PANE = (1304, 952)
SIZE = (430, 268)
BOTTOM_LEFT = (18, 666, 448, 934)
LEGEND = (14, 14, 598, 54)
BADGE = (944, 14, 1290, 54)
# Frame 90 (-23.7 ms) of the December 29 render: clubhead bounds and one curve.
HEAD = (180.0, 645.0, 254.0, 691.0)
CURVE = [(608.0, 493.0), (430.0, 590.0), (249.0, 675.0)]


def test_bottom_left_is_rejected_when_it_hides_head_and_curve() -> None:
    assert overlaps(BOTTOM_LEFT, boxes=[HEAD], polylines=[])
    assert overlaps(BOTTOM_LEFT, boxes=[], polylines=[CURVE])


def test_segment_crossing_without_a_vertex_inside_is_an_overlap() -> None:
    assert overlaps((10, 10, 20, 20), boxes=[], polylines=[[(0, 15), (30, 15)]])
    assert not overlaps((10, 10, 20, 20), boxes=[], polylines=[[(0, 40), (30, 40)]])


def test_margin_covers_stroke_width() -> None:
    line = [[(0, 24), (30, 24)]]
    assert not overlaps((10, 10, 20, 20), boxes=[], polylines=line, margin=3)
    assert overlaps((10, 10, 20, 20), boxes=[], polylines=line, margin=5)


def test_placement_clears_obstacles_and_reserved_inside_pane() -> None:
    rect = place_inset(
        PANE, SIZE, boxes=[HEAD], polylines=[CURVE], reserved=[LEGEND, BADGE]
    )
    assert rect[2] - rect[0] == SIZE[0] and rect[3] - rect[1] == SIZE[1]
    assert rect[0] >= 0 and rect[1] >= 0
    assert rect[2] <= PANE[0] and rect[3] <= PANE[1]
    assert not overlaps(rect, boxes=[HEAD, LEGEND, BADGE], polylines=[CURVE])


def test_preferred_bottom_left_is_kept_when_clear() -> None:
    assert place_inset(PANE, SIZE, boxes=[], polylines=[], reserved=[]) == BOTTOM_LEFT


def test_no_clear_position_raises_instead_of_hiding() -> None:
    with pytest.raises(ValueError, match="no clear"):
        place_inset(PANE, SIZE, boxes=[(0, 0, *PANE)], polylines=[], reserved=[])


@pytest.mark.parametrize(("pane", "size"), [((400, 952), SIZE), (PANE, (0, 268))])
def test_invalid_sizes_raise(pane: tuple[int, int], size: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="size"):
        place_inset(pane, size, boxes=[], polylines=[], reserved=[])


def test_nonfinite_obstacle_raises() -> None:
    with pytest.raises(ValueError, match="finite"):
        overlaps((0, 0, 1, 1), boxes=[], polylines=[[(0, float("nan")), (1, 1)]])


@pytest.mark.parametrize(
    ("ms", "tb", "expected"),
    [(-120.0, 0.0, 0.0), (-23.7, 0.0, 1.0), (6.0, 0.13, 0.5), (30.0, 0.25, 0.0)],
)
def test_inset_alpha(ms: float, tb: float, expected: float) -> None:
    assert inset_alpha(ms, tb) == pytest.approx(expected)


def test_rendered_mesh_follows_blender_pose(tmp_path: Path) -> None:
    geoms = [{"name": "visual_vmesh_10_head", "verts": [[1.0, 0.0, 0.0]]}]
    (tmp_path / "static_fitting.json").write_text(
        json.dumps({"geoms": geoms}), encoding="utf-8"
    )
    quarter_turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.savez(
        tmp_path / "mesh_fitting.npz",
        us=[1.0],
        X=np.array([[[0.0, 0.0, 2.0]]]),
        R=quarter_turn.reshape(1, 1, 9),
    )
    _, verts = rendered_mesh(tmp_path, "10_head", np.eye(3), np.array([0.0, 0.0, 1.0]))
    np.testing.assert_allclose(verts, [[[0.0, 1.0, 1.0]]], atol=1e-12)
    with pytest.raises(ValueError):
        rendered_mesh(tmp_path, "absent", np.eye(3), np.zeros(3))
