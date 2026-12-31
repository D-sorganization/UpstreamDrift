"""Engine-agnostic Robertson–Winter interface power helpers (#15390)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.shared.python.core.contracts import PreconditionError

__all__ = [
    "InterfacePowerFrame",
    "InterfacePowerJointSample",
    "InterfacePowerSegment",
    "endpoint_interface_power_w",
    "segment_energy_balance_residual_w",
]


@dataclass(frozen=True)
class InterfacePowerJointSample:
    """Endpoint power at one parent/child interface."""

    joint: str
    joint_index: int
    child_body: str
    child_body_index: int
    parent_body: str
    parent_body_index: int
    power_on_child_w: float
    power_on_parent_w: float
    force_power_on_child_w: float
    moment_power_on_child_w: float
    joint_coordinate_power_w: float


@dataclass(frozen=True)
class InterfacePowerSegment:
    """Sum of RW interface powers on one body plus energy-balance residual."""

    body: str
    body_index: int
    mass_kg: float
    total_interface_power_w: float
    gravity_power_w: float
    external_power_w: float
    actuator_power_w: float
    mechanical_energy_rate_w: float
    balance_residual_w: float


@dataclass(frozen=True)
class InterfacePowerFrame:
    """Joint-level and per-body interface power at one simulation time."""

    schema_version: int
    time_s: float
    engine: str
    joints: tuple[InterfacePowerJointSample, ...]
    segments: tuple[InterfacePowerSegment, ...]

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported schema_version")
        if not self.engine.strip():
            raise ValueError("engine must be a non-empty string")


def _power_vector(value: np.ndarray, name: str) -> np.ndarray:
    vector = np.asarray(value)
    if (
        vector.shape != (3,)
        or vector.dtype.kind not in "iuf"
        or not np.isfinite(vector).all()
    ):
        raise PreconditionError(f"{name} must be a finite real 3-vector")
    return vector.astype(np.float64, copy=False)


def endpoint_interface_power_w(
    force_n: np.ndarray,
    moment_nm: np.ndarray,
    linear_velocity_m_s: np.ndarray,
    angular_velocity_rad_s: np.ndarray,
) -> float:
    """Robertson–Winter endpoint power ``F · v + M · ω`` [W]."""
    force = _power_vector(force_n, "force_n")
    moment = _power_vector(moment_nm, "moment_nm")
    velocity = _power_vector(linear_velocity_m_s, "linear_velocity_m_s")
    omega = _power_vector(angular_velocity_rad_s, "angular_velocity_rad_s")
    return float(force @ velocity + moment @ omega)


def segment_energy_balance_residual_w(
    *,
    mechanical_energy_rate_w: float,
    interface_power_w: float,
    external_power_w: float,
    actuator_power_w: float = 0.0,
) -> float:
    """``d(KE+PE)/dt − (interface + applied + actuator)`` [W].

    Gravity power (``m·g·v_com``) is reported separately and is not subtracted here.
    """
    terms = (
        mechanical_energy_rate_w,
        interface_power_w,
        external_power_w,
        actuator_power_w,
    )
    for term in terms:
        if np.asarray(term).dtype.kind not in "iuf" or not math.isfinite(term):
            raise PreconditionError("Energy balance terms must be finite real powers")
    rate, interface, external, actuator = map(float, terms)
    return math.fsum((rate, -interface, -external, -actuator))
