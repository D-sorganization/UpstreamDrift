"""Differentiate shared ground forces in Pinocchio tangent coordinates (#10255)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from src.engines.common.directional_authority import (
    Authority,
    _real,
    directional_authority,
)
from src.shared.python.motion_matching.contact_derivatives import (
    ContactDerivatives,
    sphere_ground_contact_derivatives,
)
from src.shared.python.motion_matching.contact_law import ContactParameters, GroundPlane

Array = NDArray[np.float64]


class ContactEffortDerivatives(NamedTuple):
    """Generalized contact-force derivatives in Pinocchio tangent order."""

    dq: Array
    dv: Array
    differentiable: bool


class _FrameDerivatives(NamedTuple):
    frame_id: int
    jacobian: Array
    force: Array
    contact: ContactDerivatives


class PinocchioContactDifferentiator:
    """Own scratch kinematics so constrained-dynamics caches remain untouched."""

    def __init__(self, pin: Any, model: Any, frames: Mapping[int, float]) -> None:
        if any(index < 0 or index >= model.nframes for index in frames):
            raise ValueError("Contact frame indices must belong to the model")
        if any(not np.isfinite(radius) or radius <= 0 for radius in frames.values()):
            raise ValueError("Contact sphere radii must be finite and positive")
        self._pin = pin
        self._model = model
        self._frames = dict(frames)
        self._data = model.createData()

    def evaluate(
        self, q: Array, v: Array, ground: GroundPlane, parameters: ContactParameters
    ) -> ContactEffortDerivatives:
        """Return owned derivatives; report nonsmooth contact branches explicitly.

        Preconditions: finite model-sized configuration and tangent velocity.
        Postconditions: square finite matrices in model tangent order, read-only.
        """
        q = np.asarray(q, dtype=float)
        v = np.asarray(v, dtype=float)
        if q.shape != (self._model.nq,) or v.shape != (self._model.nv,):
            raise ValueError("Contact state dimensions must match the model")
        if not np.isfinite(q).all() or not np.isfinite(v).all():
            raise ValueError("Contact state must be finite")
        states = self._frame_derivatives(q, v, ground, parameters)
        dq = self._configuration_derivative(q, v, states)
        dv = np.zeros_like(dq)
        for state in states:
            contact = state.contact
            dv += state.jacobian.T @ contact.dforce_dvelocity @ state.jacobian
        for matrix in (dq, dv):
            if not np.isfinite(matrix).all():
                raise ValueError("Contact effort derivatives must be finite")
            matrix.setflags(write=False)
        return ContactEffortDerivatives(
            dq, dv, all(state.contact.differentiable for state in states)
        )

    def _frame_derivatives(
        self, q: Array, v: Array, ground: GroundPlane, parameters: ContactParameters
    ) -> list[_FrameDerivatives]:
        pin, model, data = self._pin, self._model, self._data
        pin.computeJointJacobians(model, data, q)
        pin.forwardKinematics(model, data, q, v)
        pin.updateFramePlacements(model, data)
        reference = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        states = []
        for frame_id, radius in self._frames.items():
            placement = data.oMf[frame_id]
            velocity = pin.getFrameVelocity(model, data, frame_id, reference)
            contact = sphere_ground_contact_derivatives(
                placement.translation, velocity.linear, radius, ground, parameters
            )
            jacobian = np.array(
                pin.getFrameJacobian(model, data, frame_id, reference)[:3], copy=True
            )
            sample = contact.sample
            force = sample.normal_force_n + sample.friction_force_n
            states.append(_FrameDerivatives(frame_id, jacobian, force, contact))
        return states

    def _configuration_derivative(
        self, q: Array, v: Array, states: list[_FrameDerivatives]
    ) -> Array:
        pin, model, data = self._pin, self._model, self._data
        result = np.zeros((model.nv, model.nv))
        active = [state for state in states if np.any(state.force)]
        if not active:
            return result
        reference = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        for column in range(model.nv):
            direction = np.zeros(model.nv)
            direction[column] = 1.0
            # Jdot(q,e_k) is the exact directional derivative of J along e_k.
            pin.computeJointJacobiansTimeVariation(model, data, q, direction)
            pin.updateFramePlacements(model, data)
            for state in active:
                jdot = np.asarray(
                    pin.getFrameJacobianTimeVariation(
                        model, data, state.frame_id, reference
                    )[:3]
                )
                contact = state.contact
                force_derivative = contact.dforce_dcenter @ state.jacobian[
                    :, column
                ] + contact.dforce_dvelocity @ (jdot @ v)
                result[:, column] += (
                    jdot.T @ state.force + state.jacobian.T @ force_derivative
                )
        return result


class ContactAuthority(NamedTuple):
    """Point indices, HB, reaction increments and retained constraint diagnostics."""

    authority: Authority
    response: Array
    reactions: Array
    rank: int
    condition: float
    residual: float


def _contact_thresholds(path: Path, digest: str) -> tuple[float, float, float]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("contact thresholds digest mismatch")
    try:
        fields = json.loads(raw)["pinocchio_contact"]
        keys = ("drop_relative", "retain_relative", "residual_relative")
        values = _real([fields[key] for key in keys])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("missing or invalid contact thresholds") from exc
    if values.shape != (3,) or not 0 < values[0] < values[1] < 1 or values[2] <= 0:
        raise ValueError("invalid contact thresholds")
    return float(values[0]), float(values[1]), float(values[2])


def _hard_response(
    mass: Array, c: Array, loads: Array, drop: float, retain: float, tolerance: float
) -> tuple[Array, Array, int, float, float]:
    """Project whitened loads onto the null space of the hard constraint."""
    lower = np.linalg.cholesky(mass)
    y = np.linalg.solve(lower, loads)
    whitened = np.linalg.solve(lower, c.T).T
    u, s, vt = np.linalg.svd(whitened, full_matrices=False)
    rank, condition = 0, 1.0
    if len(s):
        if not s[0] or np.any((s > drop * s[0]) & (s < retain * s[0])):
            raise ValueError("ambiguous contact rank")
        rank = int(np.count_nonzero(s >= retain * s[0]))
        condition = float(s[0] / s[rank - 1])
    projected = vt[:rank] @ y
    reactions = -u[:, :rank] @ (projected / s[:rank, None])
    response = np.linalg.solve(lower.T, y - vt[:rank].T @ projected)
    errors = np.vstack((c @ response, mass @ response - c.T @ reactions - loads))
    scales = np.maximum(1.0, np.max(np.abs(loads), axis=0))
    residual = float(np.max(np.abs(errors) / scales))
    if not np.isfinite(residual) or residual > tolerance:
        raise ValueError("constraint or dynamics residual exceeds threshold")
    return response, reactions, rank, condition, residual


def _check_cones(reactions: Array, box: Array, preload: Array, mu: Array) -> None:
    """Conservative component intervals certify the entire torque box."""
    products = reactions[:, :, None] * box
    low = preload + products.min(axis=2).sum(axis=1).reshape(-1, 3)
    high = preload + products.max(axis=2).sum(axis=1).reshape(-1, 3)
    if (low[:, 2] < 0).any():
        raise ValueError("unilateral contact cannot be guaranteed")
    tangent = np.maximum(abs(low[:, :2]), abs(high[:, :2]))
    if (np.hypot(*tangent.T) > mu * low[:, 2]).any():
        raise ValueError("friction cone cannot be guaranteed")


class ContactState(NamedTuple):
    mode: str
    jacobian: Array
    preload: Array
    friction: Array


class TorqueTask(NamedTuple):
    loads: Array
    joints: tuple[str, ...]
    bounds: Array
    direction: Array


def contact_authority(
    *,
    pin: Any,
    model: Any,
    q: Array,
    frame_id: int,
    constraints: ContactState,
    task: TorqueTask,
    thresholds: Path,
    sha256: str,
) -> ContactAuthority:
    """Compute world-frame authority at a fixed pose and fixed contact mode.

    Each tangent/tangent/normal triple needs a preload (N) and a friction
    coefficient. Free motion takes empty contact arrays.
    """
    limits = _contact_thresholds(thresholds, sha256)
    q, loads = _real(q), _real(task.loads)
    contact, preload, friction = map(
        _real, (constraints.jacobian, constraints.preload, constraints.friction)
    )
    count = friction.size
    if constraints.mode != ("hard" if count else "free"):
        raise ValueError("unsupported or inconsistent contact mode")
    if (
        q.shape != (model.nq,)
        or not pin.isNormalized(model, q)
        or not task.joints
        or loads.shape != (model.nv, len(task.joints))
        or contact.shape != (3 * count, model.nv)
        or preload.shape != (count, 3)
        or friction.shape != (count,)
        or (friction < 0).any()
        or type(frame_id) is not int
        or not 0 <= frame_id < model.nframes
    ):
        raise ValueError("invalid pose, frame, load or contact data")
    data = model.createData()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        upper = np.triu(pin.crba(model, data, q))
        mass = upper + np.triu(upper, 1).T
        response, reactions, rank, condition, residual = _hard_response(
            mass, contact, loads, *limits
        )
        jacobian = pin.computeFrameJacobian(
            model, data, q, frame_id, pin.LOCAL_WORLD_ALIGNED
        )
        indices = directional_authority(
            jacobian=jacobian.reshape(6, model.nv)[:3],
            response=response,
            direction=task.direction,
            bounds=task.bounds,
            joints=task.joints,
            frame="world",
            direction_frame="world",
            units=("m", "N m"),
        )
        _check_cones(reactions, indices.bounds, preload, friction)
    return ContactAuthority(indices, response, reactions, rank, condition, residual)
