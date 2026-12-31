from __future__ import annotations

import math
import warnings

import numpy as np

from src.shared.python.physics._contact_types import (
    ContactPoint,
    PressureVisualizationData,
)


def compute_grip_pressure_centre(
    contacts: list[ContactPoint],
) -> np.ndarray | None:
    """Normal-force-weighted centroid of the grip contacts.

    This is a pressure centre on the *grip surface* (the contacts need not be
    coplanar and carry their own normals), not the wrench-derived ground centre
    of pressure of ``biomechanics.ground_reaction``, so it keeps its own
    geometry.  Returns ``None`` (never the origin) when no contact is loaded.
    """
    total_force = 0.0
    weighted_position = np.zeros(3)

    for c in contacts or []:
        if c.normal_force > 0:
            total_force += c.normal_force
            weighted_position += c.normal_force * c.position

    if total_force < 1e-10:
        return None

    return weighted_position / total_force


def compute_center_of_pressure(
    contacts: list[ContactPoint],
) -> np.ndarray | None:
    """Deprecated alias of :func:`compute_grip_pressure_centre`."""
    warnings.warn(
        "compute_center_of_pressure (grip) is deprecated; use "
        "compute_grip_pressure_centre",
        DeprecationWarning,
        stacklevel=2,
    )
    return compute_grip_pressure_centre(contacts)


def compute_grip_torque(
    contacts: list[ContactPoint],
    grip_center: np.ndarray,
) -> np.ndarray:
    """Return the total contact moment about the grip centre in N m."""
    if contacts is None:
        raise ValueError("contacts must be provided")
    total_torque = np.zeros(3)

    for c in contacts:
        # Subtract in floating point so unsigned sensor coordinates can
        # represent a negative lever arm relative to the grip centre.
        r = np.subtract(c.position, grip_center, dtype=float)
        f = np.multiply(c.normal_force, c.normal, dtype=float) + c.tangent_force
        total_torque += np.cross(r, f)

    return total_torque


def compute_pressure_visualization(
    contacts: list[ContactPoint],
    grip_center: np.ndarray,
    grip_axis: np.ndarray = np.array([0.0, 0.0, 1.0]),
    contact_area: float = 0.01,
) -> PressureVisualizationData:
    if contacts is None:
        raise ValueError("contacts must be provided")
    if not contacts:
        return PressureVisualizationData(
            positions=np.zeros((0, 3)),
            pressures=np.array([]),
            normalized_pressures=np.array([]),
            max_pressure=0.0,
            mean_pressure=0.0,
            grip_axis_positions=np.array([]),
            angular_positions=np.array([]),
        )

    n_contacts = len(contacts)
    area_per_contact = contact_area / n_contacts if n_contacts > 0 else 1.0

    positions = np.array([c.position for c in contacts], dtype=float)
    pressures = np.array(
        [
            c.normal_force / area_per_contact if area_per_contact > 0 else 0.0
            for c in contacts
        ]
    )

    max_pressure = float(np.max(pressures)) if len(pressures) > 0 else 0.0
    mean_pressure = float(np.mean(pressures)) if len(pressures) > 0 else 0.0

    if max_pressure > 0:
        normalized_pressures = pressures / max_pressure
    else:
        normalized_pressures = np.zeros(n_contacts)

    axis_norm = math.hypot(grip_axis[0], grip_axis[1], grip_axis[2])
    if axis_norm <= 1e-9:
        raise ValueError(
            f"grip_axis must be a non-zero 3D vector, got norm={axis_norm}"
        )
    grip_axis = grip_axis / axis_norm  # ⚡ Bolt: math.hypot avoids NumPy overhead
    relative_pos = positions - grip_center

    grip_axis_positions = np.dot(relative_pos, grip_axis)

    if abs(grip_axis[2]) < 0.9:
        perp1 = np.cross(grip_axis, np.array([0, 0, 1]))
    else:
        perp1 = np.cross(grip_axis, np.array([1, 0, 0]))
    perp1 = perp1 / math.hypot(
        perp1[0], perp1[1], perp1[2]
    )  # ⚡ Bolt: math.hypot avoids NumPy overhead
    perp2 = np.cross(grip_axis, perp1)

    x_proj = np.dot(relative_pos, perp1)
    y_proj = np.dot(relative_pos, perp2)
    angular_positions = np.arctan2(y_proj, x_proj)

    return PressureVisualizationData(
        positions=positions,
        pressures=pressures,
        normalized_pressures=normalized_pressures,
        max_pressure=max_pressure,
        mean_pressure=mean_pressure,
        grip_axis_positions=grip_axis_positions,
        angular_positions=angular_positions,
    )
