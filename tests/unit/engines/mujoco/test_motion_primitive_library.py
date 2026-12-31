"""Blend synthetic joint trajectories through the motion optimization API."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.motion_optimization import (
    MotionPrimitiveLibrary,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def library() -> MotionPrimitiveLibrary:
    motions = MotionPrimitiveLibrary()
    motions.add_primitive("a", np.array([[2.0, 4.0], [8.0, 10.0], [11.0, 14.0]]))
    motions.add_primitive("b", np.array([[4.0, 0.0], [2.0, 2.0]]))
    return motions


def test_missing_name_preserves_weight_association_after_reload(
    library: MotionPrimitiveLibrary, tmp_path: Path
) -> None:
    path = str(tmp_path / "motions.npz")
    library.save_library(path)
    restored = MotionPrimitiveLibrary()
    restored.load_library(path)
    blended = restored.blend_primitives(
        ["a", "missing", "b"], np.array([0.25, 0.25, 0.5])
    )
    assert blended is not None
    np.testing.assert_array_equal(blended, [[2.5, 1.0], [3.0, 3.5]])


def test_equal_weights_average_only_present_tracks(
    library: MotionPrimitiveLibrary,
) -> None:
    blended = library.blend_primitives(["missing", "a", "b"])
    assert blended is not None
    np.testing.assert_array_equal(blended, [[3, 2], [5, 6]])
    assert library.blend_primitives(["missing"]) is None
    assert library.blend_primitives([]) is None


def test_integer_tracks_allow_fractional_blending(
    library: MotionPrimitiveLibrary,
) -> None:
    values = np.array([[1, 3], [2, 5]], dtype=np.int16)
    library.add_primitive("integer", values)
    blended = library.blend_primitives(["integer", "b"])
    assert blended is not None
    np.testing.assert_array_equal(blended, [[2.5, 1.5], [2, 3.5]])
    np.testing.assert_array_equal(values, [[1, 3], [2, 5]])


@pytest.mark.parametrize(
    "weights",
    [
        np.array([0.5]),
        np.array([0.5, 0.5, 0.0]),
        np.array([[0.5, 0.5]]),
        np.array([0.0, np.nan]),
        np.array([np.inf, 0.5]),
        np.array([True, False]),
        np.array([10**400, 1]),
    ],
)
def test_invalid_weights_cannot_silently_drop_tracks(
    library: MotionPrimitiveLibrary, weights: np.ndarray
) -> None:
    with pytest.raises(ValueError, match="weights"):
        library.blend_primitives(["a", "b"], weights)


def test_joint_dimensions_must_match_even_if_broadcastable(
    library: MotionPrimitiveLibrary,
) -> None:
    library.add_primitive("single", np.ones((3, 1)))
    with pytest.raises(ValueError, match="shape"):
        library.blend_primitives(["a", "single"])
