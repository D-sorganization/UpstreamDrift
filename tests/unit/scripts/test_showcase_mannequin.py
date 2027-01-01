"""The mannequin shares topology, weights and joints with the body it replaces."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from scripts.showcase_render import mannequin

pytestmark = pytest.mark.unit
_AXES = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
_CAMERA = {"eye": [0, -2, 0], "axes": _AXES, "f": [1000, 1000], "c": [500, 400]}


def _tube(segments: int = 12, rings: int = 21) -> tuple[np.ndarray, np.ndarray]:
    """A bumpy open tube along +z, 1 m long, radius about 0.1 m."""
    radius = np.random.default_rng(0).normal(0.1, 0.008, (rings, segments))
    angle = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    x, y = radius * np.cos(angle), radius * np.sin(angle)
    z = np.repeat(np.linspace(0, 1, rings), segments)
    low = np.arange(rings * segments).reshape(rings, segments)
    side = np.roll(low, -1, axis=1)
    faces = np.stack([low[:-1], side[:-1], side[1:], low[1:]], axis=-1)
    return np.c_[x.ravel(), y.ravel(), z], faces.reshape(-1, 4)


def test_smoothing_keeps_topology_and_stays_near_the_body() -> None:
    verts, faces = _tube()
    out = mannequin.smooth(verts, faces, iterations=10)
    assert out.shape == verts.shape
    before, after = (np.linalg.norm(v[:, :2], axis=1).std() for v in (verts, out))
    assert after < before
    assert np.linalg.norm(out - verts, axis=1).max() < 0.03
    assert np.ptp(out[:, 2]) == pytest.approx(np.ptp(verts[:, 2]), abs=0.02)


def test_build_preserves_weights_faces_and_leaves_input_untouched() -> None:
    verts, faces = _tube()
    weights = np.random.default_rng(1).random((len(verts), 3))
    original = verts.copy()
    body = mannequin.build(verts, faces, weights, iterations=8)
    assert np.array_equal(body.faces, faces) and np.array_equal(body.weights, weights)
    assert np.array_equal(verts, original)


def test_colours_are_neutral_stepped_and_side_tinted() -> None:
    bones = ["upperarm01.L", "upperarm01.R", "spine01"]
    left, right, spine = mannequin.segment_colours(np.eye(3), bones, 0.2, 0.15)
    assert np.ptp(spine) == pytest.approx(0)
    assert left[0] > left[2] and right[2] > right[0]
    assert max(np.ptp(left), np.ptp(right)) <= 0.2 * 0.15 + 1e-9


def test_joint_ring_marks_only_the_band_around_the_joint() -> None:
    verts, _ = _tube(rings=101)
    mask = mannequin.ring_mask(verts, (0, 0, 0.5), (0, 0, 1), 0.006, radius=0.2)
    assert mask.any() and np.abs(verts[mask, 2] - 0.5).max() <= 0.006


def test_projection_matches_a_calibrated_pinhole() -> None:
    pixels = mannequin.project(np.array([[0, 0, 0], [0.2, 0, 0.1]]), _CAMERA)
    assert pixels == pytest.approx(np.array([[500, 400], [600, 350]]))


_TUBE = _tube()
_RING = {"joint": [0] * 3, "axis": [0, 0, 1], "half_width": 1, "radius": 1}
_MESH = {"vertices": _TUBE[0], "faces": _TUBE[1]}
_CALLS: dict[str, tuple[Any, dict[str, Any]]] = {
    "smooth": (mannequin.smooth, _MESH),
    "build": (mannequin.build, {**_MESH, "weights": np.ones((len(_TUBE[0]), 2))}),
    "colours": (mannequin.segment_colours, {"weights": np.eye(1), "bones": ["a"]}),
    "ring": (mannequin.ring_mask, {"vertices": _TUBE[0], **_RING}),
    "project": (mannequin.project, {"points": [[0, 0, 1]], "camera": _CAMERA}),
}
_BAD: dict[tuple[str, str], list[Any]] = {
    ("smooth", "iterations"): [True, 1.5, -1],
    ("smooth", "vertices"): [_TUBE[0] * np.nan, _TUBE[0][:, :2], "x"],
    ("smooth", "faces"): [_TUBE[1] * 1.0, _TUBE[1] + 99999, _TUBE[1][:0]],
    ("smooth", "strength"): [np.ones(3), np.full(len(_TUBE[0]), 1.5)],
    ("build", "vertices"): [None, 5],
    ("build", "weights"): [None, np.ones((3, 2)), _TUBE[0] * np.nan],
    ("colours", "weights"): [[[np.nan]], [[-1.0]], [[True]], [1.0]],
    ("colours", "grey"): [True, np.nan, np.inf, -0.1, 1.1, "0.2"],
    ("colours", "side_tint"): [True, np.nan, 2],
    ("colours", "bones"): [None, [123], "a", 5],
    ("colours", "steps"): [{"a": np.nan}, {"a": True}, {"a": -2}, [1], [], {1: 0.1}],
    ("ring", "axis"): [(0, 0, 0), (0, 0, np.nan), (0, 0, True), (0, 1)],
    ("ring", "radius"): [True, np.inf, -1],
    ("project", "points"): [[[0, 0, np.nan]], [0, 0, 1]],
    ("project", "camera"): [
        *(None, [], {}, _CAMERA | {"f": [0, 1]}, _CAMERA | {"eye": [True] * 3}),
        # Singular, scaled and mirrored bases; each keeps the point in front.
        *(_CAMERA | {"axes": np.diag(d)} for d in ([1, 0, 1], [2, 2, 2], [-1, 1, 1])),
    ],
}


@pytest.mark.parametrize(
    ("call", "key", "bad"), [(*k, bad) for k, values in _BAD.items() for bad in values]
)
def test_invalid_input_is_rejected(call: str, key: str, bad: Any) -> None:
    function, good = _CALLS[call]
    function(**good)
    with pytest.raises(ValueError):
        function(**good | {key: bad})
