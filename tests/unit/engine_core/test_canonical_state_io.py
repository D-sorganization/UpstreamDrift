"""Check the canonical-v2 engine boundary without native solvers."""

from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

# pose_interchange imports the reference-pose diagnostics package.
pytest.importorskip("matplotlib.figure")

from src.shared.python.engine_core.base_physics_engine import BasePhysicsEngine
from src.shared.python.engine_core.canonical_state_io import (
    apply_canonical_state,
    engine_supports_canonical_state,
    read_canonical_state,
)
from src.shared.python.pose_interchange.canonical_state import CanonicalState

pytestmark = pytest.mark.unit


class _ArrayEngine:
    """Only the native array storage and clock used by the real adapters."""

    def __init__(self, name: str) -> None:
        self.engine_type = name
        self.time = 0.0
        self.writes = 0
        self.q = np.zeros(8)
        self.v = np.zeros(7)
        self.a = np.zeros(7)
        self.data = SimpleNamespace(qacc=np.zeros(7), time=0.0)

    def get_time(self) -> float:
        return self.data.time if self.engine_type == "mujoco" else self.time

    def get_state(self) -> tuple[np.ndarray, np.ndarray]:
        return self.q, self.v

    def set_state(self, q: np.ndarray, v: np.ndarray) -> None:
        self.writes += 1
        self.q, self.v = q.copy(), v.copy()


@pytest.fixture(params=["mujoco", "pinocchio"])
def engine(request: pytest.FixtureRequest) -> _ArrayEngine:
    return _ArrayEngine(request.param)


@pytest.fixture
def state() -> CanonicalState:
    # A quarter turn around world Z with a single moving joint.
    h = np.sqrt(0.5)
    return CanonicalState(
        q=np.array([1, 2, 3, h, 0, 0, h, 0.25]),
        v=np.array([2, 0, 0, 0, 0, 3, 0.5]),
        a=np.array([0, 4, 0, 0, 0, 0, 0.75]),
        t=2.375,
    )


def test_native_arrays_and_clock(engine: _ArrayEngine, state: CanonicalState) -> None:
    boundary = cast(BasePhysicsEngine, engine)
    assert engine_supports_canonical_state(engine.engine_type)
    apply_canonical_state(boundary, state)
    assert engine.writes == 1
    assert engine.get_time() == state.t
    if engine.engine_type == "mujoco":
        np.testing.assert_array_equal(engine.q, state.q)
        np.testing.assert_array_equal(engine.v, state.v)
        np.testing.assert_array_equal(engine.data.qacc, state.a)
    else:
        h = np.sqrt(0.5)
        np.testing.assert_allclose(engine.q, [1, 2, 3, 0, 0, h, h, 0.25])
        np.testing.assert_allclose(engine.v, [0, -2, 0, 0, 0, 3, 0.5], atol=1e-14)
        # Local linear acceleration is R.T @ a_world - omega x v_local.
        np.testing.assert_allclose(engine.a, [-2, 0, 0, 0, 0, 0, 0.75], atol=1e-14)

    restored = read_canonical_state(boundary)
    for name in ("q", "v", "a"):
        np.testing.assert_allclose(
            getattr(restored, name), getattr(state, name), atol=1e-14
        )
    assert restored.t == state.t


@pytest.mark.parametrize(
    ("frame", "units", "time"),
    [
        ("world_Yup", "SI", 1.0),
        ("world_Zup", "cm", 1.0),
        ("world_Zup", "SI", np.nan),
        ("world_Zup", "SI", np.inf),
        ("world_Zup", "SI", -np.inf),
    ],
)
def test_incompatible_import_cannot_mutate_native_state(
    engine: _ArrayEngine, state: CanonicalState, frame: str, units: str, time: float
) -> None:
    incompatible = replace(state, frame=frame, units=units, t=time)
    with pytest.raises(ValueError, match="frame|units|time"):
        apply_canonical_state(cast(BasePhysicsEngine, engine), incompatible)
    assert engine.writes == 0
    assert engine.get_time() == 0.0
    assert not engine.a.any() and not engine.data.qacc.any()


@pytest.mark.parametrize("time", [np.nan, np.inf, -np.inf, True, 10**400])
def test_invalid_native_clock_cannot_be_exported(
    engine: _ArrayEngine, state: CanonicalState, time: float
) -> None:
    engine.q[:] = state.q
    engine.time = engine.data.time = time
    with pytest.raises(ValueError, match="time"):
        read_canonical_state(cast(BasePhysicsEngine, engine))


def test_unsupported_engine_fails_before_array_access(state: CanonicalState) -> None:
    engine = cast(BasePhysicsEngine, _ArrayEngine("unknown"))
    assert not engine_supports_canonical_state(engine.engine_type)
    with pytest.raises(NotImplementedError, match="unknown"):
        read_canonical_state(engine)
    with pytest.raises(NotImplementedError, match="unknown"):
        apply_canonical_state(engine, state)
