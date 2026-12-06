"""Mesh steps of the CC0 body skin layers (#15299)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance import body_skin_mesh as mesh

pytestmark = pytest.mark.unit


def test_clip_mesh_cuts_on_the_level_set() -> None:
    points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    kept, cut = mesh.clip_mesh(points, faces, 0.25 - points[:, 0])
    assert np.isclose(kept[:, 0].max(), 0.25) and len(cut) == 3
    area = np.cross(
        kept[cut[:, 1]] - kept[cut[:, 0]], kept[cut[:, 2]] - kept[cut[:, 0]]
    )
    assert np.isclose(0.5 * area[:, 2].sum(), 0.25) and (area[:, 2] > 0).all()
    with pytest.raises(ValueError):
        mesh.clip_mesh(points, faces, -np.ones(4))
    with pytest.raises(ValueError):
        mesh.clip_mesh(points, faces, np.ones(3))


def test_split_mesh_keeps_the_whole_mesh_and_makes_the_level_set_edges() -> None:
    points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    level = 0.25 - points[:, 0]
    whole, split = mesh.split_mesh(points, faces, level)
    area = np.cross(
        whole[split[:, 1]] - whole[split[:, 0]], whole[split[:, 2]] - whole[split[:, 0]]
    )
    assert np.isclose(0.5 * area[:, 2].sum(), 1.0) and (area[:, 2] > 0).all()
    assert len(whole) == 7 and len(mesh.boundary_edges(split)) == 6  # one sheet
    on_line = np.isclose(whole[:, 0], 0.25)
    assert on_line.sum() == 3
    crossing = (whole[split][:, :, 0].min(axis=1) < 0.25 - 1e-9) & (
        whole[split][:, :, 0].max(axis=1) > 0.25 + 1e-9
    )
    assert not crossing.any()  # no face lies across the line
    kept, _ = mesh.clip_mesh(points, faces, level)
    line = kept[np.isclose(kept[:, 0], 0.25)]
    assert all((whole == row).all(axis=1).any() for row in line)  # the same rows
    with pytest.raises(ValueError):
        mesh.split_mesh(points, faces, np.ones(4))


def test_cut_mesh_labels_every_row_it_made() -> None:
    """Each created row keeps the input edge and fraction it was cut at."""
    points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    level = 0.25 - points[:, 0]
    cut = mesh.cut_mesh(points, faces, level)
    assert np.array_equal(cut.edge, [[1, 2], [0, 1], [2, 3]])
    assert np.allclose(cut.share, [0.75, 0.25, 0.25])
    assert np.array_equal(cut.row, [2, 3, 4])
    ends = points[cut.edge]
    assert np.allclose(
        cut.rows[cut.row], ends[:, 0] + cut.share[:, None] * (ends[:, 1] - ends[:, 0])
    )
    assert np.array_equal(cut.kept, [0, -1, 1, -1])
    # clip_mesh is this cut with the labels dropped, row for row
    rows, made = mesh.clip_mesh(points, faces, level)
    assert np.array_equal(rows, cut.rows) and np.array_equal(made, cut.faces)
    with pytest.raises(ValueError):
        mesh.cut_mesh(points, faces, np.ones(3))


def test_cut_rows_carry_the_weights_of_their_own_source_edge() -> None:
    """A cut row's whole column is the convex blend of that edge's two rows."""
    points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    weights = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.2], [0.2, 0.8]])
    columns = np.column_stack([points, weights])
    cut = mesh.cut_mesh(columns, faces, 0.25 - points[:, 0])
    first, last = weights[cut.edge[:, 0]], weights[cut.edge[:, 1]]
    blend = first + cut.share[:, None] * (last - first)
    assert np.allclose(cut.rows[cut.row, 3:], blend)
    assert np.allclose(cut.rows[cut.row, 3:].sum(axis=1), 1.0)


def test_open_loops_walks_a_closed_boundary_by_edge_connectivity() -> None:
    points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0]])
    faces = np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4]])
    (loop,) = mesh.open_loops(points, faces)
    assert loop.closed and not loop.branching
    assert sorted(loop.vertices.tolist()) == [0, 1, 2, 3, 4]
    order = loop.vertices.tolist()
    ring = list(zip(order, np.roll(order, -1), strict=True))
    walked = {(min(a, b), max(a, b)) for a, b in ring}
    assert walked == {(min(a, b), max(a, b)) for a, b in loop.edges.tolist()}
    assert len(loop.edges) == len(loop.vertices)  # a ring: one step per vertex
    steps = np.linalg.norm(points[loop.edges[:, 1]] - points[loop.edges[:, 0]], axis=1)
    assert np.isclose(loop.length_m, steps.sum())
    assert len(mesh.open_loops(points, np.array([[0, 1, 2], [1, 0, 2]]))) == 0


def test_open_loops_separate_a_crack_from_a_pinch() -> None:
    """Free ends leave a chain open; a vertex of four ends makes it branch."""
    points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    crack = np.array([[0, 1, 2], [1, 0, 2], [0, 2, 3]])  # one edge lies on three faces
    (chain,) = mesh.open_loops(points, crack)
    assert chain.vertices.tolist() == [0, 3, 2]
    assert not chain.closed and not chain.branching

    pinched = np.array(
        [[0.0, 0, 1], [1, 0, 0.9], [0, 1, 0.95], [0, -1, 0.9], [1, 1, 0.85]]
    )
    (bud,) = mesh.open_loops(pinched, np.array([[0, 1, 2], [0, 3, 4]]))
    assert bud.branching and not bud.closed
    assert set(bud.vertices.tolist()) <= {0, 1, 2, 3, 4}
    assert np.isclose(bud.height_m, 1.0)


def test_open_loops_shortest_step_finds_a_degenerate_cut() -> None:
    """A step of no width is reported: it cannot carry a shared boundary."""
    points = np.array(
        [[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.4], [2, 0, 0], [2, 0.0004, 0]]
    )
    faces = np.array([[0, 1, 2], [1, 3, 2], [1, 4, 3], [4, 5, 3]])
    (loop,) = mesh.open_loops(points, faces)
    assert loop.closed and loop.shortest_m < 1e-3 and loop.length_m > 5.0
    assert loop.vertices.tolist() == [0, 1, 4, 5, 3, 2]


def test_open_loops_report_each_ring_of_a_tube_in_height_order() -> None:
    turn = np.array([[1.0, 0], [0, 1], [-1, 0], [0, -1]]) * 0.03
    low = np.column_stack([turn, np.zeros(4)])
    high = np.column_stack([turn, np.full(4, 0.5)])
    points = np.vstack([low, high])
    sides = [
        edge
        for i in range(4)
        for edge in ([i, (i + 1) % 4, 4 + (i + 1) % 4], [i, 4 + (i + 1) % 4, 4 + i])
    ]
    rings = mesh.open_loops(points, np.array(sides))
    assert [len(r.vertices) for r in rings] == [4, 4]
    assert all(r.closed and not r.branching for r in rings)
    assert np.isclose(rings[0].height_m, 0.5) and np.isclose(rings[1].height_m, 0.0)
    assert np.isclose(rings[0].length_m, 4 * 0.03 * np.sqrt(2.0))


def test_open_edges_normals_and_relaxation_of_a_fan() -> None:
    rim = np.array([[1.0, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
    points = np.vstack([[[0.3, 0.2, 0.0]], rim])
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]])
    edges = mesh.boundary_edges(faces)
    assert sorted(map(tuple, edges.tolist())) == [(1, 2), (2, 3), (3, 4), (4, 1)]
    assert np.allclose(mesh.vertex_normals(points, faces), [0.0, 0.0, 1.0])
    fixed = np.zeros(5, dtype=bool)
    fixed[edges] = True
    moved = mesh.relax(points, faces, fixed, 1.0)
    assert np.allclose(moved[0], 0.0) and np.array_equal(moved[1:], rim)
    assert np.array_equal(mesh.relax(points, faces, ~fixed | fixed, 1.0), points)


def test_folded_and_stretched_faces_of_a_posed_sheet() -> None:
    points = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0]])
    points = np.vstack([points, [[2.0, 1, 0]]])
    faces = np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4]])
    assert not mesh.folded_faces(points, faces).any()
    assert np.allclose(mesh.area_ratio(points, points, faces), 1.0)
    posed = points.copy()
    posed[5] = [0.9, 0.2, 0.0]  # the corner pulled back across its own face
    assert mesh.folded_faces(posed, faces).tolist() == [False, False, False, True]
    wide = points * [3.0, 1.0, 1.0]
    assert np.allclose(mesh.area_ratio(points, wide, faces), 3.0)
    assert not mesh.folded_faces(wide[:, [1, 0, 2]], faces[:, ::-1]).any()
    with pytest.raises(ValueError):
        mesh.area_ratio(points, points[:4], faces)


def test_inward_thickness_is_the_depth_of_a_tube() -> None:
    turn = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    ring = np.column_stack([0.03 * np.cos(turn), 0.03 * np.sin(turn)])
    rows = [np.column_stack([ring, np.full(24, z)]) for z in (0.0, 0.02, 0.04)]
    quads = [
        (r * 24 + i, r * 24 + (i + 1) % 24, r * 24 + 24 + (i + 1) % 24, r * 24 + 24 + i)
        for r in range(2)
        for i in range(24)
    ]
    faces = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    tube, middle = np.vstack(rows), np.arange(24, 48)
    depth = mesh.inward_thickness(tube, faces, middle)
    assert depth == pytest.approx(0.06, rel=0.02)
    flat = tube * [1.0, 0.5, 1.0]  # pressed to half its depth one way
    pressed = mesh.inward_thickness(flat, faces, middle)
    assert pressed.max() == pytest.approx(0.06, rel=0.02)
    assert pressed.min() == pytest.approx(0.03, rel=0.1)  # normals of the facets
    far = mesh.inward_thickness(tube, faces[:1], np.array([40]))
    assert np.isinf(far).all()
    with pytest.raises(ValueError, match="ids"):
        mesh.inward_thickness(tube, faces, np.array([72]))
