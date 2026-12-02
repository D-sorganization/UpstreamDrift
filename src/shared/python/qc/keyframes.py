"""Five-keyframe DTO for the epic #16082 PR-C2 QC gate.

The render/physics lanes measure; this package audits those measurements.
Every value is SI (m, s, rad, px) and pre-computed against the closed-loop
model; ``None`` means the producer did not report that measurement.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Final


class KeyframeName(str, Enum):
    ADDRESS = "address"
    TOP = "top"
    MID_DOWNSWING_ISP = "mid_downswing_isp"
    IMPACT = "impact"
    FOLLOW_THROUGH = "follow_through"


KEYFRAME_ORDER: Final[tuple[KeyframeName, ...]] = tuple(KeyframeName)


@dataclass(frozen=True)
class KeyframeObservation:
    """Law-of-Demeter record of the measured QC inputs for one keyframe."""

    name: KeyframeName
    dt_s: float
    grip_gap_m: float | None = None
    weld_error_rad: float | None = None
    velocity_closure: float | None = None
    accel_closure: float | None = None
    overlay_present: bool | None = None
    overlay_rmse_m: float | None = None
    overlay_sync_s: float | None = None
    arrow_screen_px: Mapping[str, float] | None = None
    required_arrows: tuple[str, ...] = ("net_force", "torque")
    trace_timestamps_s: tuple[float, ...] | None = None
    ball_speed_mps: float | None = None
    ball_spin_rpm: float | None = None
    isp_valid: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, KeyframeName):
            raise TypeError("name must be a KeyframeName")
        if not math.isfinite(self.dt_s) or self.dt_s <= 0.0:
            raise ValueError("dt_s must be a positive finite number of seconds")
