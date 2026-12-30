"""Wrist and forearm rates and the helical release rate (#17824).

Angles come from :mod:`anatomical_angles.wrist` (Wu et al. 2005, ISB part II)
and share its frames and side signs, so flexion, ulnar deviation and pronation
are positive for either hand. Rates come from the relative angular velocity of
the two segments, resolved on the joint's own axes; angles are never
differentiated.

The helical release rate is the speed of the hand relative to the forearm about
its instantaneous helical axis. It is unsigned: the axis gives the direction,
and "release" stays an event, not a wrist angle (see ``golf_aliases``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from src.shared.python.anatomical_angles.wrist import (
    SIDE_SIGN,
    check_side,
    forearm_pronation,
    wrist_angles,
)
from src.shared.python.biomechanics.golf_trajectory import Array, angular_velocity
from src.shared.python.biomechanics.joint_conventions import AnatomicalFrame

_STILL_RAD_S = 1e-9
_SINGULAR_COS = 1e-7


@dataclass(frozen=True)
class ComponentLabel:
    """The same signed angle in coaching and ISB words."""

    coaching: str
    isb: str


WRIST_LABELS: Mapping[str, ComponentLabel] = MappingProxyType(
    {
        "flexion": ComponentLabel("Bow (+) / Cup (-)", "Flexion (+) / Extension (-)"),
        "ulnar_deviation": ComponentLabel(
            "Uncock (+) / Cock (-)", "Ulnar (+) / Radial (-) Deviation"
        ),
        "pronation": ComponentLabel("Forearm Roll", "Pronation (+) / Supination (-)"),
    }
)


@dataclass(frozen=True)
class WristRelease:
    """Series for one arm in radians and rad/s; unavailable samples are NaN.

    ``pronation`` is the forearm relative to the humerus and is separate from
    the wrist. ``helical_axis_forearm`` is a unit vector in forearm coordinates,
    NaN while the wrist is still.
    """

    flexion_rad: Array
    ulnar_deviation_rad: Array
    pronation_rad: Array
    flexion_rate_rad_s: Array
    ulnar_deviation_rate_rad_s: Array
    pronation_rate_rad_s: Array
    helical_rate_rad_s: Array
    helical_axis_forearm: Array
    side: str


def _relative(proximal: Array, distal: Array) -> Array:
    return np.swapaxes(proximal, -1, -2) @ distal


def _frames(rotations: Array, name: str) -> AnatomicalFrame:
    return AnatomicalFrame(rotations, np.zeros((len(rotations), 3)), name)


def _cardan_rates(relative: Array, omega: Array, side: str) -> Array:
    """Resolve ``omega`` (proximal axes) on the intrinsic ZXY joint axes.

    With ``R = Rz(a) Rx(b) Ry(c)`` the axes are proximal Z, the floating axis,
    and distal Y. They lose independence as ``cos(b)`` vanishes.
    """
    distal_y = relative[:, :, 1]
    floating = np.cross(distal_y, np.array([0.0, 0.0, 1.0]))
    cosine = np.linalg.norm(floating, axis=1)
    rates = np.full((len(relative), 3), np.nan)
    usable = np.flatnonzero((cosine > _SINGULAR_COS) & np.isfinite(omega).all(axis=1))
    if usable.size:
        axes = np.stack(
            [
                np.tile([0.0, 0.0, 1.0], (usable.size, 1)),
                floating[usable] / cosine[usable, None],
                distal_y[usable],
            ],
            axis=2,
        )
        rates[usable] = np.linalg.solve(axes, omega[usable, :, None])[:, :, 0]
    return rates * SIDE_SIGN[side]


def wrist_release(
    times: Array,
    humerus: Array,
    forearm: Array,
    hand: Array,
    side: str,
    *,
    receipt_path: str,
) -> WristRelease:
    """Angles, rates and helical release rate of one arm.

    Args:
        times: (N,) strictly increasing seconds.
        humerus: (N, 3, 3) local-to-world ISB elbow frames.
        forearm: (N, 3, 3) forearm frames, X volar, Y proximal, Z = X x Y.
        hand: (N, 3, 3) hand frames on the same axes.
        side: ``"L"`` or ``"R"``.
        receipt_path: Where the rotations came from.

    A missing frame is an all-NaN matrix and stays NaN in the output.

    Raises:
        ValueError: For an unknown side, mismatched lengths or improper rotations.
    """
    check_side(side)
    clock = np.asarray(times, dtype=float)
    chain = [np.asarray(value, dtype=float) for value in (humerus, forearm, hand)]
    if any(value.shape != (len(clock), 3, 3) for value in chain):
        raise ValueError("times and rotations must have the same number of frames")
    seen = [np.isfinite(value).all(axis=(1, 2)) for value in chain]

    angles = np.full((len(clock), 3), np.nan)
    elbow = np.flatnonzero(seen[0] & seen[1])
    if elbow.size:
        angles[elbow, 2] = forearm_pronation(
            _frames(chain[0][elbow], "humerus"),
            _frames(chain[1][elbow], "forearm"),
            side,
            receipt_path=receipt_path,
        ).pronation_rad
    wrist = np.flatnonzero(seen[1] & seen[2])
    if wrist.size:
        found = wrist_angles(
            _frames(chain[1][wrist], "radius"),
            _frames(chain[2][wrist], "hand"),
            side,
            receipt_path=receipt_path,
        )
        angles[wrist, 0] = found.flexion_rad
        angles[wrist, 1] = found.ulnar_deviation_rad

    forearm_in_humerus = _relative(chain[0], chain[1])
    hand_in_forearm = _relative(chain[1], chain[2])
    wrist_omega = angular_velocity(clock, hand_in_forearm)
    wrist_rates = _cardan_rates(hand_in_forearm, wrist_omega, side)
    elbow_rates = _cardan_rates(
        forearm_in_humerus, angular_velocity(clock, forearm_in_humerus), side
    )
    speed = np.linalg.norm(wrist_omega, axis=1)
    axis = np.full((len(clock), 3), np.nan)
    np.divide(
        wrist_omega, speed[:, None], out=axis, where=speed[:, None] > _STILL_RAD_S
    )
    return WristRelease(
        flexion_rad=angles[:, 0],
        ulnar_deviation_rad=angles[:, 1],
        pronation_rad=angles[:, 2],
        flexion_rate_rad_s=wrist_rates[:, 0],
        ulnar_deviation_rate_rad_s=wrist_rates[:, 1],
        pronation_rate_rad_s=elbow_rates[:, 2],
        helical_rate_rad_s=speed,
        helical_axis_forearm=axis,
        side=side,
    )
