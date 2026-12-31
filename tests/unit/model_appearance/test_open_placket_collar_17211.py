"""The polo's collar is open at the placket, narrow and held to neck and chest (#17211)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from tests.unit.model_appearance.test_body_skin_trim import (
    SETTINGS as _settings,
    SHIRT,
    SKIN,
    TRIMS,
    trim,
)

pytestmark = pytest.mark.unit

if _settings is None:
    raise AssertionError("the default polo needs a trim")
SETTINGS = _settings
COLLAR = TRIMS["collar"].layer
NECK = SHIRT.vertices[trim.shirt_openings(SHIRT.vertices, SHIRT.faces)["neck"]]


def _off_front(points: np.ndarray) -> np.ndarray:
    """Signed angle (degrees) of ``points`` from dead ahead, about the neck."""
    spoke = points - NECK.mean(axis=0)
    return np.degrees(np.arctan2(spoke[:, 1], spoke[:, 0]))


def test_the_tipping_follows_the_open_collar_leaf() -> None:
    assert SETTINGS.opening_deg == 28.0
    leaf = COLLAR.vertices.reshape(-1, 18, 3)
    tip = TRIMS["collar_tip"].layer.vertices.reshape(-1, 4, 3)
    np.testing.assert_allclose(tip[:, 0] + tip[:, 3], leaf[:, 8] + leaf[:, 9])
    width = np.linalg.norm(tip[:, 1:3].mean(1) - tip[:, [0, 3]].mean(1), axis=1)
    np.testing.assert_allclose(width, SETTINGS.tip_m)
    # Each narrow section of the stripe moves with its attachment to the leaf.
    weights = TRIMS["collar_tip"].layer.weights.reshape(len(tip), 4, -1)
    assert np.ptp(weights, axis=1).max() == 0


def test_the_collar_is_one_watertight_manifold_with_capped_ends() -> None:
    """Each directed edge once and its reverse once; Euler number of a ball."""
    faces = COLLAR.faces
    directed = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    unique = {tuple(edge) for edge in directed.tolist()}
    assert len(unique) == len(directed)
    assert all((second, first) in unique for first, second in unique)
    count = len(COLLAR.vertices)
    assert set(faces.ravel().tolist()) == set(range(count))
    assert count - len(directed) // 2 + len(faces) == 2
    graph = coo_matrix((np.ones(len(directed)), directed.T), shape=(count, count))
    assert connected_components(graph, directed=False)[0] == 1
    a, b, c = (COLLAR.vertices[faces[:, k]] for k in range(3))
    assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() > 0.0
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    assert area.min() > 1e-10  # no collapsed face where an end is capped


def test_the_collar_is_split_at_the_front_placket() -> None:
    """Nothing crosses the midline ahead; both ends come close to the placket."""
    angle = _off_front(COLLAR.vertices)
    half = 0.5 * SETTINGS.opening_deg
    assert np.abs(angle).min() > 0.6 * half
    for side in (angle[angle > 0.0], -angle[angle < 0.0]):
        assert side.min() < half + 8.0
    assert np.abs(angle).max() > 170.0  # still closed round the nape


def test_the_collar_hugs_the_neck() -> None:
    """The old bib reached 52 mm out from the neck edge of the shirt."""
    apart = np.linalg.norm(COLLAR.vertices[:, None] - NECK[None], axis=2).min(axis=1)
    assert apart.max() < 0.040


def test_the_collar_follows_only_the_neck_and_upper_thorax() -> None:
    used = {SKIN.groups[k] for k in np.flatnonzero(COLLAR.weights.any(axis=0))}
    assert used <= {"neck_lower", "neck_middle", "neck_upper", "thorax"}
    assert COLLAR.weights.min() >= 0.0
    assert COLLAR.weights.sum(axis=1) == pytest.approx(1.0)


def test_the_collar_needs_a_neck_or_thorax_to_follow() -> None:
    with pytest.raises(ValueError, match="thorax"):
        trim.shirt_trims(SHIRT, SHIRT, SETTINGS, ["pelvis"] * SHIRT.weights.shape[1])
