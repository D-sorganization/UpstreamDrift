"""Instantaneous clubhead authority for supplied constrained response H B (#17548).

See docs/physics/directional_authority.md for units, equations and limitations.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import lsq_linear

Array = NDArray[np.float64]

# SciPy stops BVLS after one step per axis by default. Axes can enter and leave
# their limits more often than that, and the loop still ends on its own.
_BVLS_MAX_ITERATIONS = 1000


def _real(value: ArrayLike) -> Array:
    if not isinstance(value, np.ndarray) and any(
        isinstance(x, (bool, np.bool_)) for x in np.asarray(value, dtype=object).flat
    ):
        raise ValueError("boolean in numeric input")
    data = np.asarray(value)
    if data.dtype.kind not in "iuf" or not np.isfinite(data).all():
        raise ValueError("expected finite real inputs")
    result = data.astype(float)
    if not np.isfinite(result).all():
        raise ValueError("outside float64 range")
    return result


def _bounded(g: Array, target: Array, box: Array) -> Array:
    """Solve on movable axes only. Fixed axes have zero torque."""
    active = box[:, 0] < box[:, 1]
    torque = np.zeros(len(box))
    if active.any():
        result = lsq_linear(
            g[:, active],
            target,
            bounds=tuple(box[active].T),
            method="bvls",
            max_iter=_BVLS_MAX_ITERATIONS,
        )
        if not result.success or not np.isfinite(result.x).all():
            raise ArithmeticError("bounded least squares failed")
        torque[active] = result.x
    return torque


@dataclass(frozen=True)
class Selection:
    """Single-joint rankings, smallest feasible fit and regularized all-axis fit."""

    free: dict[str, float]
    bounded: dict[str, float]
    subset: tuple[str, ...] | None
    torque: Array | None
    effort_torque: Array
    rank: int
    condition: float


def _ranked(errors: dict[str, float]) -> dict[str, float]:
    return dict(sorted(errors.items(), key=lambda item: item[1]))


@dataclass(frozen=True)
class Authority:
    """Axis-wise indices and joint spectra at one state, in input axis order."""

    columns: Array
    leverage: Array
    alignment: Array
    authority: Array
    support: float
    ellipsoid_support: float
    singular_values: Array
    block_spectra: dict[str, Array]
    rank: int
    condition: float
    joints: tuple[str, ...]
    bounds: Array

    def select(
        self,
        residual: ArrayLike,
        *,
        tolerance: float,
        penalty: float,
        max_subsets: int = 10000,
    ) -> Selection:
        """Fit desired minus baseline acceleration in the same frame (m/s²)."""
        if type(max_subsets) is not int or max_subsets < 0:
            raise ValueError("invalid subset budget")
        r = _real(residual)
        if r.shape != (3,) or _real([tolerance, penalty]).shape != (2,):
            raise ValueError("expected a 3-vector and two scalar parameters")
        if tolerance < 0 or penalty <= 0:
            raise ValueError("need nonnegative tolerance and positive effort penalty")
        g, box = self.columns, self.bounds
        free, bounded = {}, {}
        for name in dict.fromkeys(self.joints):
            mask = np.equal(self.joints, name)
            block = g[:, mask]
            u = np.linalg.lstsq(block, r, rcond=None)[0]
            free[name] = float(np.linalg.norm(block @ u - r))
            fit = _bounded(block, r, box[mask])
            bounded[name] = float(np.linalg.norm(block @ fit - r))

        scale = np.max(np.abs(box), axis=1)
        scale[scale == 0] = 1  # locked axes are eliminated in _bounded
        augmented = np.vstack((g, np.diag(np.sqrt(penalty) / scale)))
        effort = _bounded(augmented, np.pad(r, (0, len(box))), box)
        subset, torque = self._smallest(r, tolerance, max_subsets)
        return Selection(
            _ranked(free),
            _ranked(bounded),
            subset,
            torque,
            effort,
            self.rank,
            self.condition,
        )

    def _smallest(
        self, r: Array, tolerance: float, budget: int
    ) -> tuple[tuple[str, ...] | None, Array | None]:
        g, box = self.columns, self.bounds
        if np.linalg.norm(r) <= tolerance:
            return (), np.zeros(len(box))
        full = _bounded(g, r, box)
        gap = r - g @ full
        error = np.linalg.norm(gap)
        # Prune only if even the box extreme along the gap falls short.
        if error > tolerance:
            extreme = np.where(gap @ g > 0, box[:, 1], box[:, 0])
            if gap @ (r - g @ extreme) > tolerance * error:
                return None, None
        names = tuple(dict.fromkeys(self.joints))
        for size in range(1, len(names)):
            for group in combinations(names, size):
                if not budget:
                    raise RuntimeError("joint subset search budget exhausted")
                budget -= 1
                mask = np.isin(self.joints, group)
                torque = np.zeros(len(box))
                torque[mask] = _bounded(g[:, mask], r, box[mask])
                if np.linalg.norm(g @ torque - r) <= tolerance:
                    return group, torque
        return (names, full) if error <= tolerance else (None, None)


def directional_authority(
    *,
    jacobian: ArrayLike,
    response: ArrayLike,
    direction: ArrayLike,
    bounds: ArrayLike,
    joints: tuple[str, ...],
    frame: str,
    direction_frame: str,
    units: tuple[str, str],
) -> Authority:
    """Project J_head (3 x nv) times H B (nv x axes) onto a unit direction."""
    if not isinstance(frame, str) or not frame.strip() or frame != direction_frame:
        raise ValueError("point Jacobian and direction must share a named frame")
    if units != ("m", "N m"):
        raise ValueError("expected metres and newton-metres")
    j, h, d, box = map(_real, (jacobian, response, direction, bounds))
    n = len(joints)
    if (
        not isinstance(joints, tuple)
        or not n
        or any(not isinstance(s, str) or not s.strip() for s in joints)
    ):
        raise ValueError("name each torque axis by joint")
    if j.ndim != 2 or j.shape[0] != 3 or not j.shape[1] or h.shape != (j.shape[1], n):
        raise ValueError("incompatible Jacobian and response dimensions")
    if d.shape != (3,) or abs(np.linalg.norm(d) - 1) > d.size * np.finfo(float).eps:
        raise ValueError("expected a unit three-vector")
    if box.shape != (n, 2) or (box[:, 0] > 0).any() or (box[:, 1] < 0).any():
        raise ValueError("each torque interval must contain zero")
    g = _real(j @ h)
    leverage = d @ g
    with np.errstate(over="ignore"):
        lengths = _real(np.linalg.norm(g, axis=0))
    alignment = np.divide(leverage, lengths, out=np.zeros(n), where=lengths > 0)
    authority = _real(np.max(box * leverage[:, None], axis=1))
    support, ellipsoid = _real([authority.sum(), np.linalg.norm(leverage)])
    spectrum = _real(np.linalg.svd(g, compute_uv=False))
    rank = int(np.linalg.matrix_rank(g))
    condition = float(spectrum[0] / spectrum[-1]) if rank == len(spectrum) else np.inf
    blocks = {
        name: _real(np.linalg.svd(g[:, np.equal(joints, name)], compute_uv=False))
        for name in dict.fromkeys(joints)
    }
    g.flags.writeable = box.flags.writeable = False
    return Authority(
        g,
        leverage,
        alignment,
        authority,
        float(support),
        float(ellipsoid),
        spectrum,
        blocks,
        rank,
        condition,
        tuple(joints),
        box,
    )
