"""``largest_safe_scale`` must finish in bounded time near the neck seal (#16719).

The seal test is a floating-point comparison, so a push that leaves the
permitted region can still read as crossing at the analytic exit scale. Backing
off one ULP at a time then takes millions of steps when the push is slow
against the seal (the review's named case), and effectively never ends when the
rate rounds to exactly zero. These tests count ``_crosses_seal`` calls and stop
at a fixed budget, so an unbounded search fails instead of hanging.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance import head_identity
from src.shared.python.model_appearance.head_identity import (
    HeadIdentity,
    IdentityBoundary,
    face_weights,
    largest_safe_scale,
)

pytestmark = pytest.mark.unit

CALL_BUDGET = 100

# Review 6374603415: strictly above the neck seal, with a push far below
# max_shift whose exit rate against the plane is ~1.65e-9.
SLOW_POINT = np.array([[0.16501986773156896, 0.0, 0.16749006676233202]])
SLOW_PUSH = np.array([[6.509756267871116e-07, 0.0, -3.2713372155103034e-07]])

# A push along the sloped neck plane whose rate d_z + slope * d_x rounds to
# exactly 0.0, from a point on the plane, that still reads as crossing at t = 1.
PARALLEL_POINT = np.array([[0.2555934568857676, 0.0, 0.12220327155711619]])
PARALLEL_DX = 0.0002324496823473399
PARALLEL_PUSH = np.array([[PARALLEL_DX, 0.0, -0.5 * PARALLEL_DX]])

# With slope 0.7 this point's clearance z - ring + slope * x reads as >= 0 while
# z < ring - slope * x, so it already crosses the seal at t = 0.
STEEP_BOUNDARY = IdentityBoundary(neck_slope=0.7)
CROSSING_POINT = np.array([[0.20954179416866076, 0.0, 0.10332074408193746]])
DOWN_PUSH = np.array([[0.0, 0.0, -1.0e-3]])


@pytest.fixture
def counted_seal_checks(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count ``_crosses_seal`` calls; fail once the budget is spent."""
    calls = [0]
    original = head_identity._crosses_seal

    def counted(*args: object) -> bool:
        calls[0] += 1
        if calls[0] > CALL_BUDGET:
            raise AssertionError(
                f"largest_safe_scale made over {CALL_BUDGET} seal checks"
            )
        return original(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(head_identity, "_crosses_seal", counted)
    return calls


def _crosses(points: np.ndarray, deltas: np.ndarray, t: float, b: object) -> bool:
    moved = points + t * deltas
    return bool(np.any(moved[:, 2] < b.seal_z(moved)))  # type: ignore[attr-defined]


def test_named_input_sits_just_above_the_seal_with_face_authority() -> None:
    boundary = IdentityBoundary()
    clearance = SLOW_POINT[0, 2] - boundary.seal_z(SLOW_POINT)[0]
    assert 0.0 < clearance < 1e-9
    assert face_weights(SLOW_POINT, boundary)[0] > 0.0


@pytest.mark.parametrize(
    ("points", "deltas"),
    [(SLOW_POINT, SLOW_PUSH), (PARALLEL_POINT, PARALLEL_PUSH)],
    ids=["slow-exit-rate", "zero-exit-rate"],
)
def test_largest_safe_scale_is_bounded_and_safe(
    points: np.ndarray, deltas: np.ndarray, counted_seal_checks: list[int]
) -> None:
    boundary = IdentityBoundary()
    t = largest_safe_scale(points, deltas, boundary)
    assert isinstance(t, float)
    assert 0.0 <= t < 1.0
    assert not _crosses(points, deltas, t, boundary)
    assert counted_seal_checks[0] <= CALL_BUDGET


def test_slow_exit_scale_is_close_to_the_largest_safe_float(
    counted_seal_checks: list[int],
) -> None:
    t = largest_safe_scale(SLOW_POINT, SLOW_PUSH, IdentityBoundary())
    assert t == pytest.approx(0.38162305704052174, rel=1e-9)


@pytest.mark.parametrize(
    ("points", "deltas"),
    [(SLOW_POINT, SLOW_PUSH), (PARALLEL_POINT, PARALLEL_PUSH)],
    ids=["slow-exit-rate", "zero-exit-rate"],
)
def test_head_identity_rejects_the_push_in_bounded_time(
    points: np.ndarray, deltas: np.ndarray, counted_seal_checks: list[int]
) -> None:
    with pytest.raises(ValueError, match="seal"):
        HeadIdentity(points, deltas, IdentityBoundary())
    assert counted_seal_checks[0] <= CALL_BUDGET


def test_a_point_already_crossing_at_zero_returns_zero(
    counted_seal_checks: list[int],
) -> None:
    assert _crosses(CROSSING_POINT, DOWN_PUSH, 0.0, STEEP_BOUNDARY)
    assert largest_safe_scale(CROSSING_POINT, DOWN_PUSH, STEEP_BOUNDARY) == 0.0
    assert counted_seal_checks[0] <= CALL_BUDGET
