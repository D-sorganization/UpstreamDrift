"""Adapter-boundary convention normalizers for cross-engine parity (#15794).

Every engine adapter maps its native layout onto one canonical convention
before any parity gate runs (right-handed Z-up SI, float64):

* quaternions: scalar-first ``wxyz`` on the hemisphere chosen by
  :func:`canonicalize_quaternion_wxyz` (Pinocchio/Eigen emit ``xyzw``);
* positions: ``z_up_rh`` (OpenSim emits ``y_up_rh``, mapped by the proper
  rotation ``(x, y, z) -> (x, -z, y)``);
* wrenches: force-first Plucker ``[f, tau]`` (MuJoCo ``cfrc_ext``, Drake
  ``SpatialForce`` and OpenSim ``SpatialVec`` are torque-first), optionally
  shifted from body to world coordinates with the SE(3) dual adjoint so the
  power ``v . w`` paired with the matching twist transform is invariant.

Inputs are validated before coercion: ``bool``/``np.bool_`` elements, bool or
non-float64 arrays, and non-finite values fail closed.
"""

from collections.abc import Sequence

import numpy as np

from src.shared.python.physics.cross_engine_parity_contract import (
    CrossEngineParityContractError,
    canonicalize_quaternion_wxyz,
)

__all__ = [
    "StateOrderingParityError",
    "WrenchConventionParityError",
    "canonicalize_plucker_wrench",
    "canonicalize_position",
    "canonicalize_quaternion",
]

Arr = np.ndarray

#: Native frame -> rotation into the canonical ``z_up_rh`` frame.
_FRAME_TO_Z_UP: dict[str, Arr] = {
    "z_up_rh": np.eye(3),
    "y_up_rh": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
}
_QUAT_ORDERS: dict[str, tuple[int, ...]] = {"wxyz": (0, 1, 2, 3), "xyzw": (3, 0, 1, 2)}
_WRENCH_ORDERS: dict[str, tuple[int, ...]] = {
    "force_first": (0, 1, 2, 3, 4, 5),
    "torque_first": (3, 4, 5, 0, 1, 2),
}
_ROTATION_TOL = 1.0e-12


class StateOrderingParityError(CrossEngineParityContractError):
    """A state vector does not map onto the canonical ordering/frame."""


class WrenchConventionParityError(CrossEngineParityContractError):
    """A wrench does not map onto the canonical force-first convention."""


def _finite_float64(name: str, value: object, shape: tuple[int, ...]) -> Arr:
    """Return a float64 copy of ``value``; reject bool/non-finite pre-coercion."""
    if isinstance(value, np.ndarray):
        ok = value.dtype == np.float64
        _check(ok, CrossEngineParityContractError, f"{name} dtype {value.dtype}")
    else:
        ok = isinstance(value, Sequence) and not isinstance(value, str)
        _check(ok, CrossEngineParityContractError, f"{name} not a sequence")
        flat = np.ravel(np.asarray(value, dtype=object))
        bad = any(isinstance(v, (bool, np.bool_)) for v in flat)
        _check(not bad, CrossEngineParityContractError, f"bool in {name}")
    out = np.array(value, dtype=np.float64)
    _check(out.shape == shape, CrossEngineParityContractError, f"shape {name}")
    finite = bool(np.all(np.isfinite(out)))
    _check(finite, CrossEngineParityContractError, f"nonfinite {name}")
    return out


def _check(ok: bool, error: type[CrossEngineParityContractError], msg: str) -> None:
    if not ok:
        raise error(msg)


def canonicalize_quaternion(q: Arr, *, order: str) -> Arr:
    """Return the canonical hemisphere ``wxyz`` unit quaternion for ``q``."""
    _check(order in _QUAT_ORDERS, StateOrderingParityError, f"order {order!r}")
    native = _finite_float64("q", q, (4,))
    return canonicalize_quaternion_wxyz(native[list(_QUAT_ORDERS[order])])


def canonicalize_position(p: Arr, *, frame_id: str) -> Arr:
    """Express a native-frame position/vector in the ``z_up_rh`` frame."""
    rot = _FRAME_TO_Z_UP.get(frame_id)
    _check(rot is not None, StateOrderingParityError, f"frame_id {frame_id!r}")
    return rot @ _finite_float64("p", p, (3,))  # type: ignore[operator]


def _require_rotation(rot: Arr) -> None:
    orthonormal = np.linalg.norm(rot.T @ rot - np.eye(3)) <= _ROTATION_TOL
    _check(bool(orthonormal), WrenchConventionParityError, "R_wb not orthonormal")
    proper = np.linalg.det(rot) > 0.0
    _check(bool(proper), WrenchConventionParityError, "R_wb improper")


def canonicalize_plucker_wrench(
    w: Arr,
    *,
    order: str,
    R_wb: Arr | None = None,  # noqa: N803 - rotation matrix name
    p_wb: Arr | None = None,
) -> Arr:
    """Return the force-first wrench ``[f, tau]``, optionally in world axes.

    With ``R_wb``/``p_wb`` (body orientation and origin in world), the
    wrench about the body origin is shifted to the world origin:
    ``f_w = R f``, ``tau_w = R tau + p x (R f)``. Power is preserved against
    the twist transform ``v_w = R v + p x (R omega)``, ``omega_w = R omega``.
    """
    _check(order in _WRENCH_ORDERS, WrenchConventionParityError, f"order {order!r}")
    out = _finite_float64("w", w, (6,))[list(_WRENCH_ORDERS[order])]
    if R_wb is None and p_wb is None:
        return out
    both = R_wb is not None and p_wb is not None
    _check(both, WrenchConventionParityError, "R_wb and p_wb must pair")
    rot = _finite_float64("R_wb", R_wb, (3, 3))
    pos = _finite_float64("p_wb", p_wb, (3,))
    _require_rotation(rot)
    force = rot @ out[:3]
    return np.concatenate([force, rot @ out[3:] + np.cross(pos, force)])
