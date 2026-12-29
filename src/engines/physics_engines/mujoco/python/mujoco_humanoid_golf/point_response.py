"""Fixed-state MuJoCo point dynamics. See docs/physics/mujoco_point_response.md."""

from typing import Literal

import mujoco as mj
import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.engine_core.mujoco_compat import require_strict_float64_vector

from .jacobian_utils import _world_point_kinematics

Array = NDArray[np.float64]
_STATE = mj.mjtState.mjSTATE_INTEGRATION


def _snapshot(data: mj.MjData) -> Array:
    model = data.model
    values = np.empty(mj.mj_stateSize(model, _STATE))
    mj.mj_getState(model, data, values, _STATE)
    return values


class PointResponse:
    """Share one factorization and world Jacobian for a body-fixed point.

    Keep the model immutable. Rebuild after changing the integration state.
    Loads are generalized forces in velocity-coordinate order, one per column.
    """

    def __init__(self, data: mj.MjData, body_name: str, local_point: ArrayLike) -> None:
        """Capture a finite state and a point in metres from the named body origin."""
        model = data.model
        body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body_name)
        if body <= 0 or not model.nv:
            raise ValueError(
                "need a non-world body and a model with degrees of freedom"
            )
        offset = require_strict_float64_vector(local_point, "local_point", length=3)
        self._body_name = body_name
        self._source = data
        self._initial = _snapshot(data)
        if not np.isfinite(self._initial).all():
            raise ValueError("integration state must be finite")

        work = mj.MjData(model)
        mj.mj_setState(model, work, self._initial, _STATE)
        mj.mj_fwdPosition(model, work)
        self._work = work
        if work.ncon or work.nefc:
            return

        mj.mj_fwdVelocity(model, work)
        self._point, self._jac, derivative = _world_point_kinematics(work, body, offset)
        autonomous = work.qfrc_passive - work.qfrc_bias
        self._drift = self.columns(autonomous[:, None])[:, 0] + derivative @ work.qvel
        if not np.isfinite(self._drift).all():
            raise ArithmeticError("non-finite point drift")

    @property
    def status(self) -> Literal["supported", "unsupported"]:
        """Refuse stale snapshots and flag active contact or constraint rows."""
        if not np.array_equal(self._initial, _snapshot(self._source)):
            raise RuntimeError("stale point response: integration state changed")
        if self._work.ncon or self._work.nefc:
            return "unsupported"
        return "supported"

    def _require_supported(self) -> None:
        if self.status != "supported":
            raise RuntimeError("unsupported contact or constraint")

    def require_source(self, model: mj.MjModel, data: mj.MjData) -> None:
        """Prevent reuse across analyzers attached to different live states."""
        if self._source is not data or data.model is not model:
            raise ValueError("foreign model or data for point response")
        self._require_supported()

    @property
    def body_name(self) -> str:
        """Name of the body carrying the point."""
        return self._body_name

    @property
    def position(self) -> Array:
        """World coordinates of the analyzed point in metres."""
        self._require_supported()
        return self._point.copy()

    @property
    def jacobian(self) -> Array:
        """Return an independent copy of the world translational Jacobian."""
        self._require_supported()
        return self._jac.copy()

    @property
    def drift(self) -> Array:
        """Return world acceleration in m/s² with no applied loads or actuation."""
        self._require_supported()
        return self._drift.copy()

    def solve(self, loads: Array) -> Array:
        """Solve M X = loads for finite real (nv, k) columns, k > 0."""
        self._require_supported()
        model = self._work.model
        if (
            not isinstance(loads, np.ndarray)
            or loads.ndim != 2
            or loads.shape[0] != model.nv
            or not loads.shape[1]
            or loads.dtype.kind not in "iuf"
        ):
            raise ValueError("expected a real (nv, k) array with k > 0")
        rhs = np.ascontiguousarray(loads.T, dtype=np.float64)
        if not np.isfinite(rhs).all():
            raise ValueError("loads must be finite")
        result = np.empty_like(rhs)
        mj.mj_solveM(model, self._work, result, rhs)
        if not np.isfinite(result).all():
            raise ArithmeticError("non-finite mass solve")
        return result.T

    def columns(self, loads: Array) -> Array:
        """Return world acceleration increments J M^-1 loads in m/s²."""
        response = self.solve(loads)
        return self._jac @ response

    def linearity_breakdowns(
        self, loads: Array, observed: Array, *, tolerance: float
    ) -> tuple[int, ...]:
        """Index samples exceeding the supplied absolute world acceleration error.

        Pair each generalized load column with a measured (3, k) acceleration
        column at the captured state. The tolerance is in m/s².
        """
        limit = np.asarray(tolerance)
        if (
            limit.ndim != 0
            or limit.dtype.kind not in "iuf"
            or not np.isfinite(limit)
            or limit < 0
        ):
            raise ValueError("expected a finite nonnegative scalar tolerance")
        predicted = self.drift[:, None] + self.columns(loads)
        if (
            not isinstance(observed, np.ndarray)
            or observed.shape != predicted.shape
            or observed.dtype.kind not in "iuf"
            or not np.isfinite(observed).all()
        ):
            raise ValueError("expected finite real (3, k) observed accelerations")
        errors = np.hypot.reduce(observed - predicted, axis=0)
        if not np.isfinite(errors).all():
            raise ArithmeticError("non-finite acceleration error")
        return tuple(int(i) for i in np.flatnonzero(errors > limit))
