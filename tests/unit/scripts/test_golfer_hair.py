"""Strand-hair maths for the canonical Blender golfer (#18391)."""

import numpy as np
import pytest

from scripts.showcase_frames import golfer_hair as gh

pytestmark = pytest.mark.unit

EYE_L = np.array([0.08, 0.03, 0.0])
EYE_R = np.array([0.08, -0.03, 0.0])


def _frame() -> gh.HeadFrame:
    return gh.head_frame(EYE_L, EYE_R, np.zeros(3))


def _octahedron():
    v = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float
    )
    t = np.array(
        [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4]]
        + [[2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
    )
    return v * 0.1, t


def test_head_frame_is_orthonormal_and_faces_the_eyes():
    f = _frame()
    axes = np.stack([f.forward, f.right, f.up])
    assert np.allclose(axes @ axes.T, np.eye(3))
    assert np.allclose(f.forward, [1, 0, 0])
    assert np.allclose(f.up, [0, 0, 1])


def test_head_frame_rejects_coincident_eyes():
    with pytest.raises(ValueError, match="distinct"):
        gh.head_frame(EYE_L, EYE_L, np.zeros(3))


def test_outward_triangles_drops_inward_winding():
    v, t = _octahedron()
    mixed = np.vstack([t, t[:, ::-1]])
    assert len(gh.outward_triangles(v, mixed, np.zeros(3))) == len(t)


def test_roots_lie_on_the_surface_with_outward_unit_normals():
    v, t = _octahedron()
    roots, normals = gh.sample_roots(v, t, 500, np.random.default_rng(0))
    assert np.allclose(np.abs(roots).sum(1), 0.1)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)
    assert ((roots * normals).sum(1) > 0).all()


def test_strands_start_at_roots_and_never_sink_into_the_surface():
    rng = np.random.default_rng(0)
    normals = gh._unit(rng.standard_normal((200, 3)))
    roots = normals * 0.1

    def sphere(p):
        n = gh._unit(p)
        return n * 0.1, n

    strands = gh.grow_strands(
        roots,
        normals,
        np.tile([0.0, 0.0, -1.0], (200, 1)),
        np.full(200, 0.04),
        points=6,
        lift=0.005,
        project=sphere,
        rng=rng,
    )
    assert strands.shape == (200, 6, 3)
    assert np.allclose(strands[:, 0], roots)
    assert (np.linalg.norm(strands, axis=2) >= 0.1 - 1e-9).all()


def test_lengths_are_longer_on_top_and_short_at_the_front_hairline():
    roots = np.array(
        [[-0.1, 0.08, -0.05], [-0.06, 0.0, 0.1], [0.09, 0.0, 0.08]]
        + [[-0.02 * i, 0.0, 0.09] for i in range(1, 6)]
    )
    lengths = gh.strand_lengths(roots, _frame(), 0.01, 0.05)
    assert lengths[0] == pytest.approx(0.01)
    assert lengths[1] == pytest.approx(0.05)
    assert lengths[2] < 0.6 * lengths[1]


def test_lengths_reject_inverted_range():
    with pytest.raises(ValueError):
        gh.strand_lengths(np.zeros((1, 3)), _frame(), 0.05, 0.01)


def test_radii_taper_per_strand():
    r = gh.strand_radii(2, 3, 0.001)
    assert r.shape == (6,)
    assert r[0] == pytest.approx(0.001) and r[2] < r[1] < r[0]


def test_face_tint_reddens_lips_and_leaves_the_crown_alone():
    mouth = np.array([0.085, 0.0, -0.07])
    verts = np.array([mouth, [0.0, 0.0, 0.12]])
    tint = gh.face_tint(verts, _frame(), np.stack([EYE_L, EYE_R]), mouth)
    assert tint[0, 0] > tint[0, 1] + 0.2
    assert np.allclose(tint[1], 1)
