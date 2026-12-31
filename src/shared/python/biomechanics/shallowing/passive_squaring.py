"""Passive squaring torque and swing-plane classification (Phase 2, epic #5422).

The wrist lies on the hand-path plane. In a frame rotating about the
plane normal through the wrist, the outward centrifugal force at the
club centre of mass has a signed moment arm equal to the normal offset.
See docs/physics/passive_squaring.md for the derivation and limits.

Sign conventions
----------------
The hand-path plane normal is oriented upward (``normal[2] >= 0`` per
:mod:`hand_path_plane`).  A *positive* offset means the club CoM is on the
upper (steepening) side of the plane.  A *negative* offset means it is on
the lower (shallowing) side.  The moment is positive along the cross
product of the normal and the outward radial direction for positive offset.

Design by Contract
------------------
- :func:`compute_club_com_offset`: ``club_com_3d`` must be shape ``(3,)``;
  ``hand_path_plane.normal`` should be unit length (we tolerate non-unit
  input by normalising internally rather than raising).
- :func:`compute_passive_squaring_torque`: ``club_mass`` must be strictly
  positive and the in-plane rotation radius must be non-negative.
- :func:`classify_swing_plane`: threshold of 0.02 m on
  ``|steepness_index - shallowing_index|`` separates ``on_plane`` from the
  steep/shallow labels.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .hand_path_plane import Plane3D

_LOG = logging.getLogger(__name__)

# Threshold (metres) below which the swing is considered to be on-plane.
_ON_PLANE_THRESHOLD_M: float = 0.02


def compute_club_com_offset(club_com_3d: np.ndarray, hand_path_plane: Plane3D) -> float:
    """Signed perpendicular distance from the club CoM to the hand-path plane.

    Positive values indicate the CoM lies above the plane (steepening
    contribution); negative values indicate it lies below (shallowing
    contribution).  The sign convention follows the upward-hemisphere
    orientation enforced by :func:`compute_hand_path_plane`.

    Design by Contract:
        Preconditions:
            - ``club_com_3d`` must be a NumPy array of shape ``(3,)``.
            - ``hand_path_plane.normal`` should be unit length; non-unit
              vectors are normalised internally (with a warning).
        Postconditions:
            - Returns a finite ``float``.

    Args:
        club_com_3d: 3-D position of the club centre of mass (metres).
        hand_path_plane: Best-fit plane through the lead-hand trajectory.

    Returns:
        Signed perpendicular distance in metres.

    Raises:
        ValueError: If ``club_com_3d`` is not shape ``(3,)``.
        ValueError: If ``hand_path_plane.normal`` has zero length.
    """
    com = np.asarray(club_com_3d, dtype=float)
    if com.shape != (3,):
        raise ValueError(f"club_com_3d must have shape (3,), got shape {com.shape}")

    normal = np.asarray(hand_path_plane.normal, dtype=float)
    norm_len = float(np.linalg.norm(normal))
    if norm_len == 0.0:
        raise ValueError("hand_path_plane.normal must be non-zero")
    if not np.isclose(norm_len, 1.0):
        _LOG.debug(
            "hand_path_plane.normal not unit length (%.6f); normalising", norm_len
        )
        normal = normal / norm_len

    offset = float(np.dot(com - hand_path_plane.point_on_plane, normal))
    return offset


def compute_passive_squaring_torque(
    com_offset: float,
    angular_velocity: float,
    club_mass: float,
    *,
    in_plane_radius_m: float,
) -> float:
    """Return the signed centrifugal moment about the wrist in N·m.

    Args:
        com_offset: Signed normal distance from the wrist to the CoM (m).
        angular_velocity: Angular speed about the hand-plane normal (rad/s).
        club_mass: Positive club mass (kg).
        in_plane_radius_m: Length of the wrist-to-CoM vector projected
            onto the hand-path plane (m). This sets the radial acceleration.

    The outward force is mass times radius times squared angular speed.
    Its moment arm is the signed offset. The reported component is along
    the plane normal crossed with the outward radial unit vector.

    Raises:
        ValueError: For non-finite inputs or output, non-positive mass,
            or a negative radius.
    """
    if not all(
        math.isfinite(x)
        for x in (com_offset, angular_velocity, club_mass, in_plane_radius_m)
    ):
        raise ValueError("Wrist moment inputs must be finite")
    if club_mass <= 0.0:
        raise ValueError(f"club_mass must be strictly positive, got {club_mass!r}")
    if in_plane_radius_m < 0.0:
        raise ValueError("in_plane_radius_m must be non-negative")
    if not com_offset or not in_plane_radius_m or not angular_velocity:
        return 0.0
    force_n = club_mass * in_plane_radius_m * angular_velocity * angular_velocity
    moment = float(force_n * com_offset)
    if not math.isfinite(moment):
        raise ValueError("Wrist moment must be finite")
    return moment


@dataclass(frozen=True)
class ShallowingMetrics:
    """Summary metrics describing shallowing behaviour across a full swing.

    Attributes:
        com_offset: Instantaneous signed offset at a representative frame
            (e.g. mid-downswing), metres.
        passive_torque: Instantaneous passive squaring torque at the same
            frame, newton-metres.
        steepness_index: Maximum *positive* offset observed over the swing,
            metres.  Captures the strongest steepening excursion.
        shallowing_index: Maximum *magnitude* of the negative offset observed
            over the swing, metres.  Captures the strongest shallowing
            excursion (always non-negative).
    """

    com_offset: float
    passive_torque: float
    steepness_index: float
    shallowing_index: float
    valid: bool = True


def classify_swing_plane(
    metrics: ShallowingMetrics,
) -> Literal["steep", "on_plane", "shallow"]:
    """Classify a swing as steep, on-plane, or shallow.

    The two indices are compared:

    - If ``|steepness_index - shallowing_index| < 0.02 m`` the swing is
      ``on_plane``.
    - Otherwise the larger index wins: ``steep`` if
      ``steepness_index > shallowing_index``, else ``shallow``.

    Design by Contract:
        Preconditions:
            - ``metrics`` must be marked valid (``metrics.valid`` is True).
            - All numeric fields of ``metrics`` must be finite.
        Postconditions:
            - Returns one of the literal strings ``"steep"``, ``"on_plane"``,
              ``"shallow"``.

    Args:
        metrics: Aggregated shallowing metrics over the swing.

    Returns:
        Classification label as a string literal.

    Raises:
        ValueError: If ``metrics`` is None, marked invalid, or contains any
            non-finite (``NaN`` or ``inf``) metric value.
    """
    if metrics is None:
        raise ValueError("metrics must be provided")
    if not bool(getattr(metrics, "valid", True)):
        raise ValueError("Cannot classify swing plane from invalid metrics")
    for field_name in (
        "com_offset",
        "passive_torque",
        "steepness_index",
        "shallowing_index",
    ):
        value = float(getattr(metrics, field_name))
        if not math.isfinite(value):
            raise ValueError(f"metrics.{field_name} must be finite, got {value!r}")

    delta = abs(metrics.steepness_index - metrics.shallowing_index)
    if delta < _ON_PLANE_THRESHOLD_M:
        return "on_plane"
    if metrics.steepness_index > metrics.shallowing_index:
        return "steep"
    return "shallow"
