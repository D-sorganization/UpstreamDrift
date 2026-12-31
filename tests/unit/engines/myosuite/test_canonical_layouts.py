"""MyoSuite fixed and floating base layout regressions."""

import numpy as np
import pytest

from src.engines.physics_engines.myosuite.python import (
    MyoSuiteCanonicalAdapter,
    MyoSuiteCanonicalState,
    NativeMyoSuiteState,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("q", [np.zeros(7), np.arange(8) * 0.1, np.linspace(-1, 1, 23)])
def test_fixed_base_preserves_all_joint_coordinates(q: np.ndarray) -> None:
    adapter = MyoSuiteCanonicalAdapter()
    expected = q.copy()
    v = np.linspace(0.1, 1, len(q), dtype=np.float64)
    a = -v
    native = NativeMyoSuiteState(q, v, a, time=0.25)
    for state in (
        MyoSuiteCanonicalState(q, v, a, t=0.25),
        adapter.to_canonical_state(native),
    ):
        np.testing.assert_array_equal(state.q, expected)
        restored = adapter.from_canonical_state(state)
        np.testing.assert_array_equal(restored.qpos, expected)
        np.testing.assert_array_equal(restored.qvel, v)
        np.testing.assert_array_equal(restored.qacc, a)
        assert restored.time == 0.25
    np.testing.assert_array_equal(q, expected)
    np.testing.assert_array_equal(native.qpos, expected)


@pytest.mark.parametrize("scale", [1.0, 1e-200, 1e200])
def test_only_the_free_base_quaternion_is_normalized(scale: float) -> None:
    q = np.array([1.0, 2.0, 3.0, 3 * scale, 0.0, -4 * scale, 0.0, 0.1])
    native = NativeMyoSuiteState(q, np.zeros(7))
    state = MyoSuiteCanonicalAdapter().to_canonical_state(native)
    np.testing.assert_allclose(state.q, [1, 2, 3, 0.6, 0, -0.8, 0, 0.1])
    np.testing.assert_array_equal(native.qpos, q)


def test_zero_free_base_quaternion_is_still_invalid() -> None:
    native = NativeMyoSuiteState(np.zeros(7), np.zeros(6))
    with pytest.raises(ValueError, match="non-zero norm"):
        MyoSuiteCanonicalAdapter().to_canonical_state(native)
