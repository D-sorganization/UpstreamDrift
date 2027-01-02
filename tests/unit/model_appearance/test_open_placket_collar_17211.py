"""The polo's collar is open at the placket, narrow and held to neck and chest (#17211)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src.shared.python.model_appearance.body_skin_pose import (
    NECK_GROUPS,
    load_pose_settings,
)
from tests.unit.model_appearance.test_body_skin_trim import (
    SETTINGS,
    SHIRT,
    SKIN,
    TRIMS,
    trim,
)

pytestmark = pytest.mark.unit

COLLAR = TRIMS["collar"].layer
NECK = SHIRT.vertices[trim.shirt_openings(SHIRT.vertices, SHIRT.faces)["neck"]]


def _off_front(points: np.ndarray) -> np.ndarray:
    """Signed angle (degrees) of ``points`` from dead ahead, about the neck."""
    spoke = points - NECK.mean(axis=0)
    return np.degrees(np.arctan2(spoke[:, 1], spoke[:, 0]))


def test_the_collar_has_the_tailored_proportions_and_no_tipping() -> None:
    sizes = (SETTINGS.opening_deg, SETTINGS.leaf_m, SETTINGS.front_leaf_m)
    assert sizes == (28.0, 0.030, 0.026)
    assert (SETTINGS.point_m, SETTINGS.tip_m) == (0.018, 0.0)
    assert "collar_tip" not in TRIMS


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


def test_the_collar_turns_with_the_head_as_far_as_the_cloth_beneath() -> None:
    """The head's share is kept, up to the whole of the upper neck's.

    A collar that turns less than the neck is drawn into it: the blend of two
    rotations shrinks towards their axis, most where the shares are even.
    """
    follow = dict(zip(NECK_GROUPS, load_pose_settings().neck_follow, strict=True))
    turn = np.array([{"head": 1.0, **follow}.get(name, 0.0) for name in SKIN.groups])
    rng = np.random.default_rng(17211)
    weights = rng.dirichlet(np.full(len(turn), 0.3), size=200)
    moved = trim.collar_weights(weights, SKIN.groups)
    kept = np.minimum(weights @ turn, follow["neck_upper"])
    assert moved @ turn == pytest.approx(kept)
    assert moved.min() >= 0.0 and moved.sum(axis=1) == pytest.approx(1.0)


def test_the_collar_needs_a_neck_or_thorax_to_follow() -> None:
    with pytest.raises(ValueError, match="thorax"):
        trim.shirt_trims(SHIRT, SHIRT, SETTINGS, ["pelvis"] * SHIRT.weights.shape[1])
