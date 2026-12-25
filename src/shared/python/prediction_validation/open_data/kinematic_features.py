"""Declared kinematic features for the ``kinematic_regression`` baseline.

All features use the joint positions of one swing, converted to metres with the
sequence's declared length unit, in its native frame (``z_up_rh``: z vertical).
The joint order of the source data is unverified, so the caller names the
joints that play each role; nothing is hard-coded.

Speed of the lead hand, m/s: ``v(t) = |dp/dt|`` with second-order differences
of the sampled positions (central inside, one-sided at the two ends). No
filtering is applied. Values between samples are linear interpolations.

``peak_lead_hand_speed`` (m/s)
    Largest ``v`` over ``[swing start, impact]``.
``lead_hand_speed_at_impact`` (m/s)
    ``v`` at the impact event time.
``peak_pelvis_thorax_separation`` (rad)
    Largest ``|psi_shoulder - psi_pelvis|`` over ``[swing start, impact]``,
    where ``psi = atan2(dy, dx)`` of the right-minus-left joint vector, the
    azimuth about z. The difference starts in ``[-pi, pi]`` at the first frame
    of the window and is unwrapped from there.
``downswing_duration`` (s)
    Impact time minus the time of the top of the backswing. The top is a
    mechanical definition, not a measured event: the sample of minimum ``v``
    between the first speed peak after swing start (prominence at least
    :data:`PEAK_PROMINENCE_FRACTION` of the window maximum) and impact. Its
    resolution is one sample period.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.signal import find_peaks

from src.shared.python.motion_datasets.multisense_contract import (
    LENGTH_UNIT_TO_METRES,
    PNS_JOINT_COUNT,
    PNS_JOINT_INDEX,
    MultiSenseSequenceV1,
)
from src.shared.python.prediction_validation.errors import ContractError

__all__ = [
    "FEATURE_NAMES",
    "FEATURE_UNITS",
    "JOINT_ROLE_NAMES",
    "PEAK_PROMINENCE_FRACTION",
    "extract_kinematic_features",
    "feature_matrix",
]

FEATURE_NAMES: Final = (
    "peak_lead_hand_speed",
    "lead_hand_speed_at_impact",
    "peak_pelvis_thorax_separation",
    "downswing_duration",
)
#: Unit in which :func:`extract_kinematic_features` returns each of them. The
#: pre-registration states the units that count; the rung refuses any difference.
FEATURE_UNITS: Final = dict(zip(FEATURE_NAMES, ("m/s", "m/s", "rad", "s"), strict=True))
JOINT_ROLE_NAMES: Final = (
    "lead_hand",
    "left_pelvis",
    "right_pelvis",
    "left_shoulder",
    "right_shoulder",
)
# A backswing peak smaller than this share of the fastest hand speed is treated
# as jitter rather than as the first speed peak.
PEAK_PROMINENCE_FRACTION: Final = 0.1
_MIN_WINDOW_SAMPLES: Final = 3
# Below this horizontal length the azimuth of a body line is noise.
_MIN_LINE_LENGTH_M: Final = 0.01


@dataclass(frozen=True)
class _Window:
    """Stream clock and the ``[swing start, impact]`` interval on it."""

    times: np.ndarray
    start: float
    impact: float

    @property
    def inside(self) -> np.ndarray:
        """Mask of the stream samples inside the window."""
        return (self.times >= self.start) & (self.times <= self.impact)

    def values(self, series: np.ndarray) -> np.ndarray:
        """Samples inside the window plus the interpolated two endpoints."""
        ends = np.interp([self.start, self.impact], self.times, series)
        return np.concatenate((ends[:1], series[self.inside], ends[1:]))


def _window(sequence: MultiSenseSequenceV1) -> _Window:
    times = sequence.timestamps_s
    start = sequence.events.swing_start_s
    impact = sequence.events.impact_s
    if start < times[0] or impact > times[-1]:
        raise ContractError(
            f"events [{start}, {impact}] s fall outside the stream "
            f"[{float(times[0])}, {float(times[-1])}] s"
        )
    window = _Window(times, start, impact)
    count = int(np.count_nonzero(window.inside))
    if count < _MIN_WINDOW_SAMPLES:
        raise ContractError(
            f"{count} frames between swing start and impact; "
            f"need at least {_MIN_WINDOW_SAMPLES}"
        )
    return window


def _joint_indices(joint_roles: Mapping[str, int | str]) -> dict[str, int]:
    """Resolve every required role to a joint index, refusing anything else."""
    missing = [role for role in JOINT_ROLE_NAMES if role not in joint_roles]
    unknown = sorted(set(joint_roles) - set(JOINT_ROLE_NAMES))
    if missing or unknown:
        raise ContractError(f"joint_roles: missing {missing}, unknown {unknown}")
    indices: dict[str, int] = {}
    for role in JOINT_ROLE_NAMES:
        joint = joint_roles[role]
        if isinstance(joint, str):
            if joint not in PNS_JOINT_INDEX:
                raise ContractError(f"joint_roles[{role!r}]: no joint named {joint!r}")
            indices[role] = PNS_JOINT_INDEX[joint]
        elif (
            isinstance(joint, (int, np.integer))
            and not isinstance(joint, bool)
            and 0 <= joint < PNS_JOINT_COUNT
        ):
            indices[role] = int(joint)
        else:
            raise ContractError(
                f"joint_roles[{role!r}] must be a joint name or an index below "
                f"{PNS_JOINT_COUNT}, got {joint!r}"
            )
    return indices


def _line_azimuth(positions: np.ndarray, left: int, right: int) -> np.ndarray:
    line = positions[:, right, :2] - positions[:, left, :2]
    if np.any(np.linalg.norm(line, axis=1) < _MIN_LINE_LENGTH_M):
        raise ContractError(
            f"joints {left} and {right} give a horizontal line shorter than "
            f"{_MIN_LINE_LENGTH_M} m, so its azimuth is undefined"
        )
    return np.arctan2(line[:, 1], line[:, 0])


def _peak_separation(
    positions: np.ndarray, joints: Mapping[str, int], window: _Window
) -> float:
    pelvis = _line_azimuth(positions, joints["left_pelvis"], joints["right_pelvis"])
    thorax = _line_azimuth(positions, joints["left_shoulder"], joints["right_shoulder"])
    difference = np.angle(np.exp(1j * (thorax - pelvis)))
    # Unwrap outwards from the first frame of the window, so that turns before
    # the swing starts cannot add a multiple of 2 pi.
    first = int(np.argmax(window.inside))
    difference[first:] = np.unwrap(difference[first:])
    difference[first::-1] = np.unwrap(difference[first::-1])
    return float(np.abs(window.values(difference)).max())


def _downswing_duration(speed: np.ndarray, window: _Window) -> float:
    times = window.times[window.inside]
    inside = speed[window.inside]
    prominence = PEAK_PROMINENCE_FRACTION * float(inside.max())
    peaks, _ = find_peaks(inside, prominence=prominence)
    if prominence <= 0.0 or peaks.size == 0:
        raise ContractError("no backswing speed peak between swing start and impact")
    first = int(peaks[0])
    top = first + int(np.argmin(inside[first:]))
    if top == inside.size - 1:
        raise ContractError(
            "lead-hand speed has no minimum between its first peak and impact, "
            "so the top of the backswing is undefined"
        )
    return window.impact - float(times[top])


def extract_kinematic_features(
    sequence: MultiSenseSequenceV1, *, joint_roles: Mapping[str, int | str]
) -> dict[str, float]:
    """Compute the four declared features of one swing (see the module docs).

    Args:
        sequence: Validated swing.
        joint_roles: Joint index or name for every entry of
            :data:`JOINT_ROLE_NAMES`. Names resolve through the contract's
            unverified joint order.

    Returns:
        Feature name to finite value, in :data:`FEATURE_NAMES` order.

    Raises:
        ContractError: If a role is missing or a feature is undefined for this
            swing; no NaN is ever returned.
    """
    joints = _joint_indices(joint_roles)
    window = _window(sequence)
    scale = LENGTH_UNIT_TO_METRES[sequence.native_length_unit]
    positions = sequence.joint_positions * scale
    velocity = np.gradient(
        positions[:, joints["lead_hand"]], window.times, axis=0, edge_order=2
    )
    speed = np.linalg.norm(velocity, axis=1)
    values = (
        float(window.values(speed).max()),
        float(np.interp(window.impact, window.times, speed)),
        _peak_separation(positions, joints, window),
        _downswing_duration(speed, window),
    )
    return dict(zip(FEATURE_NAMES, values, strict=True))


def feature_matrix(
    features_by_unit: Mapping[str, Mapping[str, float]], unit_ids: Sequence[str]
) -> np.ndarray:
    """Stack features as ``(len(unit_ids), len(FEATURE_NAMES))``.

    Raises:
        ContractError: On no units, a repeated or missing unit, a unit whose
            feature names differ from :data:`FEATURE_NAMES`, or a non-finite
            value.
    """
    if not unit_ids or len(set(unit_ids)) != len(unit_ids):
        raise ContractError("unit_ids must be non-empty and without repeats")
    missing = [unit for unit in unit_ids if unit not in features_by_unit]
    if missing:
        raise ContractError(f"no features for units {missing}")
    for unit in unit_ids:
        if set(features_by_unit[unit]) != set(FEATURE_NAMES):
            raise ContractError(
                f"unit {unit!r} must have exactly the features {list(FEATURE_NAMES)}"
            )
    matrix = np.array(
        [[features_by_unit[u][n] for n in FEATURE_NAMES] for u in unit_ids],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(matrix)):
        raise ContractError("feature values must be finite")
    return matrix
