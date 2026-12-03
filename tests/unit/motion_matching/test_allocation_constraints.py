"""AllocationConstraints: the frozen per-frame constraint bundle of allocate()."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.shared.python.motion_matching.contact_force_allocator import (
    AllocationConstraints,
    AllocationObjective,
    ContactForceAllocator,
    FrameInputs,
    allocate_contact_frame,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore::DeprecationWarning"),
]

_NV = 12
_ACT = np.arange(6, _NV)


def _scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    j_ground = rng.normal(size=(6, _NV))
    j_grip = np.zeros((6, _NV))
    j_grip[:, 6:12] = rng.normal(size=(6, 6))
    tau = np.zeros(_NV)
    tau[_ACT] = rng.normal(size=_ACT.size)
    return tau + j_ground.T @ np.tile([0.5, -0.3, 8.0], 2), j_ground, j_grip


def test_default_bundle_is_unconstrained() -> None:
    """An empty bundle sets no trail, bound, mask or normal override."""
    assert dataclasses.astuple(AllocationConstraints()) == (None,) * 5


def test_bundle_is_frozen() -> None:
    """Constraints are immutable once built."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        AllocationConstraints().contact_mask = [True]  # type: ignore[misc]


def test_frame_inputs_carry_every_constraint() -> None:
    """frame_inputs copies each bundled constraint onto the frame."""
    tau, jg, jgrip = _scene()
    bounds = (np.full(_ACT.size, -50.0), np.full(_ACT.size, 50.0))
    normal = np.array([0.0, 0.0, 1.0])
    constraints = AllocationConstraints(
        trail_arm_indices=[9],
        tau_bounds=bounds,
        contact_mask=[True, False],
        ground_normal=normal,
    )
    frame = constraints.frame_inputs(tau, jg, jgrip, AllocationObjective.MINIMUM_EFFORT)
    assert frame.trail_arm_indices == [9]
    assert frame.tau_bounds is bounds
    assert frame.grip_bounds is None
    assert frame.contact_mask == [True, False]
    assert frame.ground_normal is normal


def test_allocate_with_bundle_matches_the_frame_seam() -> None:
    """allocate(constraints=...) equals allocate_contact_frame on the same frame."""
    tau, jg, jgrip = _scene()
    allocator = ContactForceAllocator(_NV, _ACT, n_contact_spheres=2)
    bounds = (np.full(_ACT.size, -1e3), np.full(_ACT.size, 1e3))
    constraints = AllocationConstraints(trail_arm_indices=[9], tau_bounds=bounds)
    via_allocate = allocator.allocate(
        tau,
        jg,
        jgrip,
        AllocationObjective.MINIMUM_TRAIL_ARM,
        constraints=constraints,
    )
    via_seam = allocate_contact_frame(
        allocator,
        FrameInputs(
            tau_rnea=tau,
            j_ground=jg,
            j_grip=jgrip,
            objective=AllocationObjective.MINIMUM_TRAIL_ARM,
            trail_arm_indices=[9],
            tau_bounds=bounds,
        ),
    )
    np.testing.assert_allclose(via_allocate.tau_actuated, via_seam.tau_actuated)
    np.testing.assert_allclose(via_allocate.f_ground, via_seam.f_ground)
