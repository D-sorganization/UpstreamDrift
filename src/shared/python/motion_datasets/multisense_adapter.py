"""Pure-Python MultiSenseGolf adapter and C3D/force-plate sync bridge.

The adapter converts validated native PNS 21-joint kinematics into the shared
canonical ``z_up_rh`` SI trajectory. MultiSenseGolf carries no 3D club markers
and no force plates, so the output is tagged ``club_tracking_mode="absent"``
and ``has_calibrated_grf=False``; no GRF is fabricated from the uncalibrated
12-bit ADC insoles.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from src.shared.python.contracts import require
from src.shared.python.motion_datasets.canonical import (
    CanonicalSwingTrajectory,
    KeypointStreamV1,
    LengthUnit,
    NativeFrameId,
    SourceProvenanceV1,
    SwingEventsV1,
)

from .multisense_contract import (
    LENGTH_UNIT_TO_METRES,
    PNS_JOINT_INDEX,
    PNS_JOINT_NAMES,
    ClockSyncDriftError,
    CoordinateFrameOrientationError,
    ForcePlateSyncBridgeSpecV1,
    MultiSenseSchemaError,
    MultiSenseSequenceV1,
    UnitScalePlausibilityError,
)

IMPACT_SKEW_TOLERANCE_S: Final = 0.015
FP_PEAK_RESOLUTION_N: Final = 1.0
MIN_SWING_DURATION_S: Final = 0.50
MAX_SWING_DURATION_S: Final = 6.00
_ORIENTATION_FLOOR_M: Final = -0.02
_MIN_DISTAL_REACH_M: Final = 0.20
_MAX_DISTAL_REACH_M: Final = 2.50


def _check_upright(positions: np.ndarray) -> None:
    """Require upright z-up stance polarity at the first frame."""
    z_head = float(positions[0, PNS_JOINT_INDEX["Head"], 2])
    z_pelvis = float(positions[0, PNS_JOINT_INDEX["Hips"], 2])
    z_ankles = min(
        float(positions[0, PNS_JOINT_INDEX["LeftAnkle"], 2]),
        float(positions[0, PNS_JOINT_INDEX["RightAnkle"], 2]),
    )
    if not (z_head > z_pelvis > z_ankles >= _ORIENTATION_FLOOR_M):
        raise CoordinateFrameOrientationError(
            "expected upright z_up_rh stance "
            f"(head {z_head:.3f} > pelvis {z_pelvis:.3f} > ankles "
            f"{z_ankles:.3f} >= {_ORIENTATION_FLOOR_M} m)"
        )


def _check_distal_reach(positions: np.ndarray) -> None:
    """Require a plausible metre-scale distal reach from the hips."""
    hips = positions[:, PNS_JOINT_INDEX["Hips"], :]
    max_reach = float(np.linalg.norm(positions - hips[:, None, :], axis=2).max())
    if not (_MIN_DISTAL_REACH_M < max_reach <= _MAX_DISTAL_REACH_M):
        raise UnitScalePlausibilityError(
            f"max distal joint reach {max_reach:.4f} m outside "
            f"({_MIN_DISTAL_REACH_M}, {_MAX_DISTAL_REACH_M}] m; "
            "check native_length_unit (cm/mm mislabeled as m)"
        )


def adapt_multisense_to_canonical(
    seq: MultiSenseSequenceV1,
) -> CanonicalSwingTrajectory:
    """Convert a validated native PNS sequence to the canonical SI trajectory."""
    require(
        isinstance(seq, MultiSenseSequenceV1),
        "seq must be a MultiSenseSequenceV1",
        type(seq).__name__,
    )
    scale = LENGTH_UNIT_TO_METRES[seq.native_length_unit]
    positions = np.array(seq.joint_positions, dtype=np.float64, copy=True) * scale
    _check_upright(positions)
    _check_distal_reach(positions)
    positions.setflags(write=False)
    start = float(seq.events.swing_start_s)
    impact = float(seq.events.impact_s)
    return CanonicalSwingTrajectory(
        events=SwingEventsV1(
            address_s=start,
            top_s=start + 0.5 * (impact - start),
            impact_s=impact,
            finish_s=float(seq.events.swing_end_s),
        ),
        keypoints=KeypointStreamV1(
            names=PNS_JOINT_NAMES, time_s=seq.timestamps_s, positions_m=positions
        ),
        provenance=SourceProvenanceV1(
            dataset_id=f"multisense_golf:{seq.participant_id}/{seq.swing_id}",
            native_frame=NativeFrameId(seq.native_frame),
            native_length_unit=LengthUnit(seq.native_length_unit),
            notes=(
                "club_tracking=absent; grf=uncalibrated_adc_ratio; "
                "top_s=address-impact midpoint (MultiSenseGolf publishes no top)"
            ),
        ),
        club_tracking_mode="absent",
        has_calibrated_grf=False,
    )


def _fp_impact_skew(
    bridge: ForcePlateSyncBridgeSpecV1, impact_s: float
) -> float | None:
    """Skew of the force-plate peak-load event, or None for a flat trace."""
    fz = bridge.fp_vertical_force_n
    if float(fz.max() - fz.min()) < FP_PEAK_RESOLUTION_N:
        return None
    return float(bridge.fp_timestamps_s[int(np.argmax(fz))]) - impact_s


def verify_c3d_force_plate_sync(
    seq: MultiSenseSequenceV1,
    bridge: ForcePlateSyncBridgeSpecV1,
    *,
    require_swing_duration: bool = False,
) -> dict[str, Any]:
    """Verify clock alignment of a C3D/force-plate capture against the swing window.

    ``require_swing_duration`` enforces the full-capture window [0.50, 6.00] s;
    it is off by default because synthetic excerpts and partial windows are
    shorter than a real golf swing.
    """
    require(
        isinstance(seq, MultiSenseSequenceV1),
        "seq must be a MultiSenseSequenceV1",
        type(seq).__name__,
    )
    require(
        isinstance(bridge, ForcePlateSyncBridgeSpecV1),
        "bridge must be a ForcePlateSyncBridgeSpecV1",
        type(bridge).__name__,
    )
    start = float(seq.events.swing_start_s)
    impact = float(seq.events.impact_s)
    end = float(seq.events.swing_end_s)
    if not 0.0 <= start < impact < end:
        raise MultiSenseSchemaError(
            f"swing window must satisfy 0 <= start < impact < end, "
            f"got {start}, {impact}, {end}"
        )
    duration = end - start
    if require_swing_duration and not (
        MIN_SWING_DURATION_S <= duration <= MAX_SWING_DURATION_S
    ):
        raise MultiSenseSchemaError(
            f"swing duration {duration:.3f} s outside "
            f"[{MIN_SWING_DURATION_S}, {MAX_SWING_DURATION_S}] s"
        )
    streams: list[tuple[str, np.ndarray]] = [("pns", seq.timestamps_s)]
    if seq.insole is not None:
        streams.append(("insole", seq.insole.timestamps_s))
    if seq.head_imu is not None:
        streams.append(("head_imu", seq.head_imu.timestamps_s))
    streams.append(("force_plate", bridge.fp_timestamps_s))
    for name, t in streams:
        if not (t[0] <= impact <= t[-1]):
            raise ClockSyncDriftError(
                f"impact {impact:.6f} s outside {name} stream "
                f"[{float(t[0]):.6f}, {float(t[-1]):.6f}] s"
            )
    skew = float(bridge.c3d_impact_time_s) - impact
    if abs(skew) > IMPACT_SKEW_TOLERANCE_S:
        raise ClockSyncDriftError(
            f"C3D impact differs from PNS impact by {skew:+.6f} s "
            f"(> {IMPACT_SKEW_TOLERANCE_S} s)"
        )
    fp_skew = _fp_impact_skew(bridge, impact)
    if fp_skew is not None and abs(fp_skew) > IMPACT_SKEW_TOLERANCE_S:
        raise ClockSyncDriftError(
            f"force-plate peak differs from PNS impact by {fp_skew:+.6f} s "
            f"(> {IMPACT_SKEW_TOLERANCE_S} s)"
        )
    return {
        "sync_status": "VERIFIED",
        "impact_skew_s": skew,
        "fp_impact_skew_s": fp_skew,
        "swing_duration_s": duration,
        "sampling_ratio": int(
            round(bridge.force_plate_sample_hz / bridge.c3d_sample_hz)
        ),
        "contains_raw_frames": False,
    }
