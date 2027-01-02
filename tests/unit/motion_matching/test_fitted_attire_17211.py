"""Collar, belt and crest on the fitted driver swing (#17211).

The head turns up to 80 degrees from the chest in the fitted swing, more than
in the synthetic swing poses the other attire tests use.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance import body_skin_mesh
from tests.unit.motion_matching.test_fitted_polo_placket import (
    FRAMES,
    fitted_model,
    fitted_surfaces,
)
from tests.unit.motion_matching.test_mujoco_body_attire_17211 import _apart

mujoco = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit

NECK_REACH_M = 0.16  # skin this near the collar at rest: the neck, not the arms


def _rest(name: str) -> np.ndarray:
    model, _ = fitted_model()
    skin = model.skin(name)
    start = int(skin.vertadr[0])
    return model.skin_vert.reshape(-1, 3)[start : start + int(skin.vertnum[0])]


@pytest.mark.parametrize("row", [*FRAMES.values(), 400, 520, 560])
def test_the_collar_stays_out_of_the_neck_in_the_fitted_swing(row: int) -> None:
    """An arm that crosses the collar at the finish is not the neck."""
    centre = _rest("body_skin_collar").mean(axis=0)
    near = NECK_REACH_M - np.linalg.norm(_rest("body_skin_skin") - centre, axis=1)
    drawn = fitted_surfaces(row)
    neck = body_skin_mesh.clip_mesh(*drawn["body_skin_skin"], near)
    apart = _apart(drawn["body_skin_collar"][0], neck)
    assert apart.min() >= 0.0, (apart.min(), int((apart < 0.0).sum()))


@pytest.mark.parametrize("row", FRAMES.values(), ids=FRAMES)
def test_the_belt_covers_the_waist_in_the_fitted_swing(row: int) -> None:
    """Its inner face may sink into the cloth by less than its 3 mm thickness."""
    drawn = fitted_surfaces(row)
    belt, buckle = (drawn[f"body_skin_{name}"] for name in ("belt", "buckle"))
    assert _apart(belt[0], drawn["body_skin_trousers"]).min() > -0.002
    assert _apart(belt[0], drawn["body_skin_shirt"]).min() >= 0.0
    for name in ("belt", "trousers", "shirt"):
        assert _apart(buckle[0], drawn[f"body_skin_{name}"]).min() >= 0.0, name


@pytest.mark.parametrize("row", FRAMES.values(), ids=FRAMES)
def test_the_crest_lies_on_the_shirt_in_the_fitted_swing(row: int) -> None:
    drawn = fitted_surfaces(row)
    shield, mark = drawn["body_skin_crest"], drawn["body_skin_crest_mark"]
    shirt = _apart(shield[0], drawn["body_skin_shirt"])
    assert shirt.min() >= 0.0 and shirt.max() < 0.005, (shirt.min(), shirt.max())
    assert _apart(mark[0], shield).min() >= 0.0
