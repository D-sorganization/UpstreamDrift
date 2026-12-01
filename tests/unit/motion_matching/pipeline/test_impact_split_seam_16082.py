"""#16082 Phase 3: the impact-split low-pass must not open a seam at impact.

The ball collision is a velocity step; position is continuous through it.
Filtering ``[0, k]`` and ``[k + 1, n)`` independently, each with odd edge
padding, pins each half's inner end near its own raw end sample, so the seam
step ``q[k + 1] - q[k]`` keeps the unfiltered capture noise between two raw
samples. On the driver capture this made torso, hip and neck coordinates
reverse velocity for one sample (a 53 krad/s^2 tracking-target spike). Both
halves share the impact sample ``k``: the seam follows the filtered slopes,
and a real velocity step at impact is kept.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.motion_matching.pipeline.constants import (
    RATE_HZ,
    REFERENCE_CUTOFF_HZ,
)
from src.shared.python.motion_matching.pipeline.reference import smooth_reference

pytestmark = pytest.mark.unit

K = 300
PRE_CUTOFF_HZ = 25.0


def _noisy_trunk(seed: int, n: int = 500) -> np.ndarray:
    """Smooth body rotations (no physical step at impact) plus capture noise."""
    t = np.arange(n) / RATE_HZ
    smooth = np.c_[np.sin(3.0 * t), 0.5 * np.cos(5.0 * t) + t, 2.0 * t**2]
    noise = np.random.default_rng(seed).normal(scale=0.01, size=smooth.shape)
    return smooth + noise


def _split(q: np.ndarray) -> np.ndarray:
    return smooth_reference(
        q,
        RATE_HZ,
        REFERENCE_CUTOFF_HZ,
        impact_index=K,
        pre_contact_cutoff_hz=PRE_CUTOFF_HZ,
    )


@pytest.mark.parametrize("seed", range(6))
def test_seam_velocity_lies_between_its_neighbours(seed: int) -> None:
    """No velocity reversal or dip across the seam for a step-free coordinate."""
    v = np.diff(_split(_noisy_trunk(seed)), axis=0) * RATE_HZ
    pre, seam, post = v[K - 1], v[K], v[K + 1]
    spread = np.abs(post - pre) + 0.05  # rad/s: filter ripple allowance
    assert np.all(seam >= np.minimum(pre, post) - spread)
    assert np.all(seam <= np.maximum(pre, post) + spread)


def test_collision_velocity_step_is_kept_at_impact() -> None:
    """A real 30 % clubhead velocity step still lands on the seam step."""
    dt = 1.0 / RATE_HZ
    t = np.arange(500) * dt
    vel = np.where(t <= t[K], 40.0 * (t / t[K]) ** 3, 28.0)
    q = (np.cumsum(vel) * dt)[:, None]
    v = np.diff(_split(q)[:, 0]) * RATE_HZ
    assert v[K - 1] == pytest.approx(40.0, rel=0.03)
    assert v[K + 1] == pytest.approx(28.0, rel=0.03)
