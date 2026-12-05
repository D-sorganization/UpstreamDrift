"""Argument forwarding of ``ContactForceAllocator.allocate`` across its budget split (#15029).

``allocate_contact_frame`` is replaced by a recorder, so these tests pin exactly
which ``FrameInputs`` and ``atol`` every call shape hands the conic core, and that
an unknown keyword still fails loudly instead of being dropped.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching import contact_force_allocator as subject
from src.shared.python.motion_matching.contact_force_allocator import (
    AllocationObjective,
    ContactForceAllocator,
    FrameInputs,
)

pytestmark = pytest.mark.unit

_NV, _SPHERES = 10, 2


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> list[tuple[FrameInputs, float]]:
    calls: list[tuple[FrameInputs, float]] = []

    def fake(allocator: Any, frame: FrameInputs, *, atol: float = 1e-4) -> str:
        calls.append((frame, atol))
        return "allocation"

    monkeypatch.setattr(subject, "allocate_contact_frame", fake)
    return calls


def _allocate(*args: Any, **kwargs: Any) -> Any:
    allocator = ContactForceAllocator(
        nv=_NV, actuated_indices=np.arange(6, _NV), n_contact_spheres=_SPHERES
    )
    tau = np.arange(_NV, dtype=float)
    j_ground = np.ones((allocator.n_ground_vars, _NV))
    j_grip = np.zeros((allocator.n_grip_vars, _NV))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return allocator.allocate(tau, j_ground, j_grip, *args, **kwargs), (
            tau,
            j_ground,
            j_grip,
        )


def test_defaults_reach_the_conic_core_unchanged(recorded: list[Any]) -> None:
    """Only the three required arrays: every optional frame input is None."""
    result, (tau, j_ground, j_grip) = _allocate()
    assert result == "allocation"
    [(frame, atol)] = recorded
    assert (
        frame.tau_rnea is tau and frame.j_ground is j_ground and frame.j_grip is j_grip
    )
    assert frame.objective is AllocationObjective.MINIMUM_EFFORT
    optional = ("trail_arm_indices", "tau_bounds", "grip_bounds", "contact_mask")
    assert all(getattr(frame, name) is None for name in (*optional, "ground_normal"))
    assert atol == 1e-4


def test_every_option_is_forwarded(recorded: list[Any]) -> None:
    """Objective (by string or position), all five frame options and atol pass through."""
    options = {
        "trail_arm_indices": [7, 8],
        "tau_bounds": (-np.ones(4), np.ones(4)),
        "grip_bounds": (-np.ones(6), np.ones(6)),
        "contact_mask": [True, False],
        "ground_normal": np.array([0.0, 0.0, 1.0]),
    }
    _allocate("minimum_trail_arm", atol=1e-6, **options)
    _allocate(AllocationObjective.MINIMUM_EFFORT, **options)
    for (frame, atol), expected_atol in zip(recorded, (1e-6, 1e-4), strict=True):
        assert all(getattr(frame, key) is value for key, value in options.items())
        assert atol == expected_atol
    assert recorded[0][0].objective is AllocationObjective.MINIMUM_TRAIL_ARM
    assert recorded[1][0].objective is AllocationObjective.MINIMUM_EFFORT


def test_unknown_keyword_is_rejected(recorded: list[Any]) -> None:
    """A misspelt option raises before any solve, as an unknown keyword always did."""
    with pytest.raises(TypeError, match="trail_arm_index"):
        _allocate(trail_arm_index=[7])
    assert recorded == []
