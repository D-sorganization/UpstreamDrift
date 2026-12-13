"""Convert a ``golfpose_v1`` sequence into the canonical SI Z-up trajectory.

Part of the Motion Datasets series (#16431, parent #16430). Native length
units and the native camera frame are converted explicitly at this boundary
-- never inferred -- and the canonical schema validates the result.
"""

from __future__ import annotations

from src.shared.python.motion_datasets.canonical import (
    CanonicalSwingTrajectory,
    KeypointStreamV1,
    SourceProvenanceV1,
    frame_to_z_up_rh,
    length_to_metres,
)
from src.shared.python.motion_datasets.golfpose_contract import (
    GOLFPOSE_KEYPOINTS,
    GolfPoseSequenceV1,
)


def adapt_golfpose(sequence: GolfPoseSequenceV1) -> CanonicalSwingTrajectory:
    """Convert a validated GolfPose sequence into a canonical swing trajectory.

    Preconditions: ``sequence`` is a validated :class:`GolfPoseSequenceV1`.
    Postconditions: the result is SI, Z-up, right-handed and preserves the
    sequence's events, timestamps, confidence and provenance.
    """
    positions_m = length_to_metres(sequence.positions, sequence.native_length_unit)
    positions_z_up = frame_to_z_up_rh(positions_m, sequence.native_frame)
    keypoints = KeypointStreamV1(
        names=GOLFPOSE_KEYPOINTS,
        time_s=sequence.time_s,
        positions_m=positions_z_up,
        confidence=sequence.confidence,
    )
    timebase_note = f"timebase={sequence.timebase.mode.value}"
    if sequence.timebase.rate_hz is not None:
        timebase_note += f" rate_hz={sequence.timebase.rate_hz:g}"
    notes = f"{sequence.notes}; {timebase_note}" if sequence.notes else timebase_note
    provenance = SourceProvenanceV1(
        dataset_id=f"nycu_golfpose:{sequence.subject_id}/{sequence.swing_id}",
        native_frame=sequence.native_frame,
        native_length_unit=sequence.native_length_unit,
        notes=notes,
    )
    return CanonicalSwingTrajectory(
        events=sequence.events,
        keypoints=keypoints,
        provenance=provenance,
    )
