"""The shirt may shade the torso but not enlarge its silhouette (#18318)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance import body_skin_dress as dress
from src.shared.python.model_appearance import body_skin_fit as fit
from src.shared.python.model_appearance import torso_silhouette as silhouette
from tests.unit.model_appearance.test_body_skin_fit import _subject

pytestmark = pytest.mark.unit


def _box(width: float, depth: float) -> np.ndarray:
    """Corner points of a slab about z = 1."""
    xs, ys = (-depth / 2, depth / 2), (-width / 2, width / 2)
    return np.array([[x, y, z] for x in xs for y in ys for z in (0.99, 1.01)])


def test_excess_is_shirt_extent_less_body_extent() -> None:
    got = silhouette.silhouette_excess(_box(0.41, 0.23), _box(0.40, 0.20), [1.0])
    assert np.array(got) == pytest.approx(np.array([[0.01, 0.03]]))


def test_arms_outside_the_half_width_are_ignored() -> None:
    arm = np.array([[0.0, 0.6, 1.0]])
    shirt = np.vstack([_box(0.40, 0.20), arm])
    body = np.vstack([_box(0.40, 0.20), arm])
    got = silhouette.silhouette_excess(shirt, body, [1.0])
    assert np.array(got) == pytest.approx(np.zeros((1, 2)))


def test_a_height_with_no_points_is_an_error() -> None:
    with pytest.raises(ValueError, match="no points"):
        silhouette.silhouette_excess(_box(0.4, 0.2), _box(0.4, 0.2), [2.0])


@pytest.mark.parametrize("profile", [None, "showpiece"])
def test_default_shirt_stays_within_the_stated_maximum(profile: str | None) -> None:
    skin = fit.load_body_skin()
    fitted = fit.fit_body_skin(skin, _subject(), fit.load_fit_settings(profile=profile))
    settings = dress.load_dress_settings()
    shirt = dress.dress_skin(skin, fitted, skin.weights, settings)["shirt"].vertices
    body = dress.shaped_body(skin, fitted, settings)
    heights = silhouette.chest_and_shoulder_heights(fitted.joints)
    excess = silhouette.silhouette_excess(shirt, body, heights)
    assert max(max(pair) for pair in excess) <= silhouette.MAX_EXCESS_M
