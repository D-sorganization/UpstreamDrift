"""X-Factor and stretch in two conventions that are never mixed (#17824).

- ``horizontal_projection``: angle between the pelvis and thorax lateral axes
  after projection onto the horizontal plane.
- ``cardan_axial``: axial component of the thorax in the pelvis, ISB ``ZXY``.

They agree for an upright trunk and separate as the golfer leans or side-bends.
Both are absolute separations in degrees, positive in the backswing for either
handedness. Rotations map ISB segment axes (X anterior, Y up, Z right) into a
Z-up world.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import cast

import numpy as np

from src.shared.python.biomechanics.golf_trajectory import (
    Array,
    GolfTrajectory,
    SegmentTrajectory,
    compute_golf_metrics,
)
from src.shared.python.biomechanics.joint_conventions import (
    RotationConvention,
    convert_orientation_series,
)
from src.shared.python.biomechanics.metric_definitions.xfactor_kinematic_sequence import (
    compute_cheetham_xfactor_stretch,
)
from src.shared.python.core.handedness import lead_side

_LATERAL_AXIS = np.array([0.0, 0.0, 1.0])
_AXIAL = 2  # third angle of the ISB trunk sequence ZXY


class XFactorConvention(str, Enum):
    """How thorax and pelvis orientation become one separation angle."""

    HORIZONTAL_PROJECTION = "horizontal_projection"
    CARDAN_AXIAL = "cardan_axial"


@dataclass(frozen=True)
class XFactorStretch:
    """Peak in transition minus the value at Top, within one convention."""

    at_top_deg: float
    peak_deg: float
    stretch_deg: float
    peak_time_s: float


def _horizontal(times: Array, pelvis: Array, thorax: Array) -> Array:
    origin = np.zeros((len(times), 3))
    trajectory = GolfTrajectory(
        times=times,
        segments={
            "pelvis": SegmentTrajectory("pelvis", origin, pelvis),
            "thorax": SegmentTrajectory("thorax", origin, thorax),
        },
        source="x_factor_conventions",
        world_frame="Z-up",
        pelvis_lateral_local=_LATERAL_AXIS,
        thorax_lateral_local=_LATERAL_AXIS,
    )
    return compute_golf_metrics(trajectory).channels["x_factor_projected"].values


def _cardan(pelvis: Array, thorax: Array) -> Array:
    relative = np.swapaxes(pelvis, -1, -2) @ thorax
    found = convert_orientation_series(
        relative, "matrix", "euler", target_convention=RotationConvention("ZXY")
    )
    axial = found.values[:, _AXIAL].copy()
    axial[found.singular] = np.nan
    return axial


def x_factor_series(
    times: Array, pelvis: Array, thorax: Array, handedness: str
) -> Mapping[XFactorConvention, Array]:
    """Return both X-Factor series in degrees; missing frames stay NaN.

    Raises:
        ValueError: For improper rotations, mismatched lengths or handedness.
    """
    backswing = -1.0 if lead_side(handedness) == "L" else 1.0
    radians = {
        XFactorConvention.HORIZONTAL_PROJECTION: _horizontal(times, pelvis, thorax),
        XFactorConvention.CARDAN_AXIAL: _cardan(pelvis, thorax),
    }
    return MappingProxyType(
        {key: backswing * np.rad2deg(value) for key, value in radians.items()}
    )


def x_factor_stretch(
    times: Array, x_factor_deg: Array, *, top_s: float, transition_end_s: float
) -> XFactorStretch:
    """Measure stretch from Top to ``transition_end_s`` in one series.

    Taking a single series is what keeps the two conventions from being mixed.

    Raises:
        ValueError: If the transition leaves the capture or has missing frames.
    """
    clock = np.asarray(times, dtype=float)
    values = np.asarray(x_factor_deg, dtype=float)
    if not clock[0] <= top_s < transition_end_s <= clock[-1]:
        raise ValueError("the transition must be increasing and inside the capture")
    inside = (clock > top_s) & (clock <= transition_end_s)
    window = np.concatenate([[np.interp(top_s, clock, values)], values[inside]])
    if not np.isfinite(window).all() or len(window) < 2:
        raise ValueError("the transition has missing X-Factor frames")
    found = compute_cheetham_xfactor_stretch(
        window, np.concatenate([[top_s], clock[inside]]), top_idx=0
    )
    return XFactorStretch(
        at_top_deg=found.x_factor_at_top_deg,
        peak_deg=found.max_downswing_x_factor_deg,
        stretch_deg=found.stretch_deg,
        peak_time_s=cast(float, found.max_downswing_time_s),
    )
