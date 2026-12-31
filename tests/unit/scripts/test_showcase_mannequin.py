"""The mannequin shares topology, weights and joints with the body it replaces."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.showcase_render import mannequin

pytestmark = pytest.mark.unit


def _tube(segments: int = 12, rings: int = 21) -> tuple[np.ndarray, np.ndarray]:
    """A bumpy open tube along +z, 1 m long, radius about 0.1 m."""
    rng = np.random.default_rng(0)
    angle = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    verts = []
    for z in np.linspace(0, 1, rings):
        radius = 0.1 + rng.normal(0, 0.008, segments)
        verts.append(
            np.c_[radius * np.cos(angle), radius * np.sin(angle), np.full(segments, z)]
        )
    faces = [
        (
            r * segments + s,
            r * segments + (s + 1) % segments,
            (r + 1) * segments + (s + 1) % segments,
            (r + 1) * segments + s,
        )
        for r in range(rings - 1)
        for s in range(segments)
    ]
    return np.concatenate(verts), np.array(faces)


def test_smoothing_keeps_topology_and_stays_near_the_body() -> None:
    verts, faces = _tube()
    out = mannequin.smooth(verts, faces, iterations=10)
    assert out.shape == verts.shape
    assert (
        np.abs(np.linalg.norm(out[:, :2], axis=1) - 0.1).std()
        < np.abs(np.linalg.norm(verts[:, :2], axis=1) - 0.1).std()
    )
    assert np.linalg.norm(out - verts, axis=1).max() < 0.03
    assert np.ptp(out[:, 2]) == pytest.approx(np.ptp(verts[:, 2]), abs=0.02)


def test_build_preserves_weights_faces_and_leaves_input_untouched() -> None:
    verts, faces = _tube()
    weights = np.random.default_rng(1).random((len(verts), 3))
    original = verts.copy()
    body = mannequin.build(verts, faces, weights, iterations=8)
    assert np.array_equal(body.faces, faces)
    assert np.array_equal(body.weights, weights)
    assert np.array_equal(verts, original)


def test_build_rejects_weights_of_another_mesh() -> None:
    verts, faces = _tube()
    with pytest.raises(ValueError, match="weights"):
        mannequin.build(verts, faces, np.ones((len(verts) - 1, 2)))


def test_colours_are_neutral_stepped_and_side_tinted() -> None:
    bones = ["upperarm01.L", "upperarm01.R", "spine01"]
    weights = np.eye(3)
    colours = mannequin.segment_colours(weights, bones, grey=0.2, side_tint=0.15)
    left, right, spine = colours
    assert np.ptp(spine) == pytest.approx(0)
    assert left[0] > left[2] and right[2] > right[0]
    assert max(np.ptp(left), np.ptp(right)) <= 0.2 * 0.15 + 1e-9


def test_joint_ring_marks_only_the_band_around_the_joint() -> None:
    verts, _ = _tube(rings=101)
    mask = mannequin.ring_mask(
        verts, joint=(0, 0, 0.5), axis=(0, 0, 1), half_width=0.006, radius=0.2
    )
    assert mask.any()
    assert np.abs(verts[mask, 2] - 0.5).max() <= 0.006


def test_projection_matches_a_calibrated_pinhole() -> None:
    camera = {
        "eye": [0, -2, 0],
        "axes": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
        "f": [1000, 1000],
        "c": [500, 400],
    }
    pixels = mannequin.project(np.array([[0, 0, 0], [0.2, 0, 0.1]]), camera)
    assert pixels[0] == pytest.approx([500, 400])
    assert pixels[1] == pytest.approx([600, 350])
