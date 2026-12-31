"""Synthetic, single-patch tests for margin hysteresis and dwell time (#15128)."""

from __future__ import annotations

import math

import pytest
from src.shared.python.grip_contact.grip_loss_config import GripBreakawayThresholds
from src.shared.python.grip_contact.grip_loss_state import (
    GripPatchState,
    PatchTransition,
    _PatchRuntime,
    advance_patch_state,
)

pytestmark = pytest.mark.unit

# Binary fractions make equality at a dwell boundary exact.
THRESHOLDS = GripBreakawayThresholds(
    slip_enter_margin=0.0,
    slip_exit_margin=0.25,
    release_enter_margin=-0.5,
    min_slip_dwell_s=0.25,
    min_release_dwell_s=0.375,
)


def _step(runtime: _PatchRuntime, margin: float, dt: float = 0.125) -> PatchTransition:
    """Advance one sample with the same synthetic thresholds throughout."""
    return advance_patch_state(runtime, margin, dt_s=dt, thresholds=THRESHOLDS)


def test_slip_and_recovery_require_consecutive_time_at_the_boundary() -> None:
    """Time in the dead band breaks both entry and recovery streaks."""
    runtime = _PatchRuntime()
    held = PatchTransition(GripPatchState.HELD)
    slipping = PatchTransition(GripPatchState.SLIPPING)
    assert _step(runtime, 0.0) == held
    assert _step(runtime, 0.125) == held
    assert _step(runtime, 0.0, 0.1875) == held
    assert _step(runtime, 0.0, 0.0625) == PatchTransition(
        GripPatchState.SLIPPING, entered_slip=True
    )
    assert _step(runtime, 0.25) == slipping
    assert _step(runtime, 0.125) == slipping
    assert _step(runtime, 0.25) == slipping
    assert _step(runtime, 0.25) == held


def test_release_dwell_restarts_after_an_interruption_and_fires_once() -> None:
    """Partial release time cannot survive a recovery attempt or a neutral sample."""
    runtime = _PatchRuntime()
    assert _step(runtime, 0.0, 0.25) == PatchTransition(
        GripPatchState.SLIPPING, entered_slip=True
    )
    slipping = PatchTransition(GripPatchState.SLIPPING)
    assert _step(runtime, -0.5, 0.25) == slipping
    assert _step(runtime, 0.25) == slipping
    assert _step(runtime, -0.5, 0.25) == slipping
    # A release attempt must also reset the previous recovery streak.
    assert _step(runtime, 0.25) == slipping
    assert _step(runtime, -0.5, 0.25) == slipping
    assert _step(runtime, 0.125) == slipping
    assert _step(runtime, -0.5, 0.25) == slipping
    assert _step(runtime, -0.5) == PatchTransition(
        GripPatchState.RELEASED, entered_release=True
    )
    for margin in (1.0, -1.0):
        assert _step(runtime, margin, 1.0) == PatchTransition(GripPatchState.RELEASED)


@pytest.mark.parametrize(
    ("margin", "dt"), [(math.nan, 0.125), (0.0, 0.0), (0.0, -1.0), (0.0, math.nan)]
)
def test_invalid_step_leaves_partial_dwell_intact(margin: float, dt: float) -> None:
    """Rejected input neither advances nor clears the accumulated slip time."""
    runtime = _PatchRuntime()
    assert _step(runtime, 0.0).state == GripPatchState.HELD
    with pytest.raises(ValueError, match="dt_s|margin"):
        _step(runtime, margin, dt)
    assert _step(runtime, 0.0) == PatchTransition(
        GripPatchState.SLIPPING, entered_slip=True
    )
