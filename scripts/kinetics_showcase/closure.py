"""Closure checks that gate every showcase video (#18177).

They show that the sums are right, not that the model is. A failure stops the video.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import cumulative_trapezoid

from scripts.kinetics_showcase.inputs import CASES, Arrays
from src.shared.python.contracts import require
from src.shared.python.core.physics_constants import GRAVITY_M_S2

Array = NDArray[np.float64]
GRAVITY: Array = np.array([0.0, 0.0, -float(GRAVITY_M_S2)])
#: Largest accepted error, percent of the peak reference value.
SPLIT_LIMIT_PERCENT = 0.001
BALANCE_LIMIT_PERCENT = 2.0


@dataclass(frozen=True)
class ClosureCheck:
    """Largest error of one check, as a percentage of the peak it is judged by."""

    name: str
    percent: float
    limit_percent: float

    @property
    def passes(self) -> bool:
        """Whether the error is within the limit."""
        return self.percent <= self.limit_percent

    def describe(self) -> str:
        """One line with the verdict, the error and the limit."""
        verdict = "PASS" if self.passes else "FAIL"
        limit = f"limit {self.limit_percent:g}%"
        return f"{verdict} {self.name}: {self.percent:.3g}% of peak ({limit})"


def _compare(name: str, error: Array, reference: Array, limit: float) -> ClosureCheck:
    """Compare the longest error vector with the longest reference vector."""
    largest, peak = (np.linalg.norm(v, axis=-1).max() for v in (error, reference))
    require(peak > 0.0, f"{name}: nothing to compare against")
    return ClosureCheck(name, float(100.0 * largest / peak), limit)


def running_integral(values: Array, t: Array) -> Array:
    """Trapezoid integral over time, zero at the first sample."""
    return np.asarray(cumulative_trapezoid(values, t, axis=0, initial=0))


def additivity(d: Arrays, key: str) -> ClosureCheck:
    """ZTCF + ZVCF = total for the vectors ``key``, at every sample."""
    total, ztcf, zvcf = (d[key + case] for case in CASES)
    name = f"{key}: ZTCF + ZVCF = total"
    return _compare(name, ztcf + zvcf - total, total, SPLIT_LIMIT_PERCENT)


def impulse_momentum(d: Arrays) -> ClosureCheck:
    """Impulse of the grip force plus weight = change in club momentum."""
    change = d["club_p"] - d["club_p"][0]
    impulse = running_integral(d["grip_F"] + d["club_mass"] * GRAVITY, d["t"])
    name = "club: impulse = change in momentum"
    return _compare(name, impulse - change, change, BALANCE_LIMIT_PERCENT)


def action_reaction(d: Arrays) -> ClosureCheck:
    """Newton's law for each body, with every joint force reversed on its parent.

    Preconditions: integer ``body_parent`` is -1 for a root, else an earlier body;
    integer ``external_body`` is a body index.
    """
    joint, parent, loaded = d["joint_F"], d["body_parent"], d["external_body"]
    require(parent.dtype.kind in "iu", "body_parent must hold integers")
    require(loaded.dtype.kind in "iu", "external_body must hold integers")
    in_range = (loaded >= 0) & (loaded < parent.size)
    require(bool(in_range.all()), "external_body must be from 0 to B - 1")
    earlier = (parent >= -1) & (parent < np.arange(parent.size))
    require(bool(earlier.all()), "parents must precede children")
    net = np.array(joint, dtype=np.float64)  # a copy, also of integer input
    for body in np.flatnonzero(parent >= 0):
        net[:, parent[body]] -= joint[:, body]
    for load, body in enumerate(loaded):
        net[:, body] += d["external_F"][:, load]
    error = net - d["body_mass"][:, None] * (d["body_acom"] - GRAVITY)
    name = "each body: joint forces and reactions = m (a - g)"
    return _compare(name, error, joint, BALANCE_LIMIT_PERCENT)
