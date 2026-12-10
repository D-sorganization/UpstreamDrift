"""Deterministic builders for motion_datasets contract tests."""

from __future__ import annotations

import numpy as np

from src.shared.python.motion_datasets.canonical import (
    AngleUnit,
    CanonicalSwingTrajectory,
    ForcePlateStreamV1,
    ForceUnit,
    KeypointStreamV1,
    LengthUnit,
    NativeFrameId,
    SourceProvenanceV1,
    SwingEventsV1,
)

KEYPOINT_RATE_HZ = 96.0
KEYPOINT_FRAMES = 5
KEYPOINT_NAMES = ("pelvis", "left_hand", "right_hand", "clubhead")
FORCE_PLATE_NAMES = ("left_plate", "right_plate")


def keypoint_stream() -> KeypointStreamV1:
    """Return a deterministic valid 96 Hz keypoint stream."""
    time_s = 1.0 + np.arange(KEYPOINT_FRAMES) / KEYPOINT_RATE_HZ
    base = np.array(
        [
            [0.00, 0.00, 0.95],
            [0.25, 0.05, 1.10],
            [-0.25, 0.05, 1.10],
            [0.30, -0.15, 1.00],
        ]
    )
    drift = np.arange(KEYPOINT_FRAMES)[:, None, None] * np.array([0.001, 0.002, 0.003])
    positions = base[None, :, :] + drift
    confidence = 0.90 + 0.05 * np.cos(np.arange(KEYPOINT_FRAMES))[:, None] * np.ones(
        (KEYPOINT_FRAMES, len(KEYPOINT_NAMES))
    )
    return KeypointStreamV1(
        names=KEYPOINT_NAMES,
        time_s=time_s,
        positions_m=positions,
        confidence=confidence,
    )


def force_plate_stream() -> ForcePlateStreamV1:
    """Return a deterministic valid 480 Hz dual force-plate stream."""
    time_s = 1.0 + np.arange(3) / 480.0
    force_n = np.array(
        [
            [[10.0, 2.0, 340.0], [-10.0, -2.0, 335.0]],
            [[11.0, 2.5, 342.0], [-9.0, -1.5, 337.0]],
            [[12.0, 3.0, 344.0], [-8.0, -1.0, 339.0]],
        ]
    )
    cop_m = np.array(
        [
            [[0.10, 0.05, 0.0], [-0.10, 0.05, 0.0]],
            [[0.11, 0.05, 0.0], [-0.09, 0.05, 0.0]],
            [[0.12, 0.05, 0.0], [-0.08, 0.05, 0.0]],
        ]
    )
    return ForcePlateStreamV1(
        names=FORCE_PLATE_NAMES, time_s=time_s, force_n=force_n, cop_m=cop_m
    )


def provenance() -> SourceProvenanceV1:
    """Return a valid synthetic provenance record."""
    return SourceProvenanceV1(
        dataset_id="synthetic_swing_v1",
        native_frame=NativeFrameId.Z_UP_RH,
        native_length_unit=LengthUnit.METRE,
        native_angle_unit=AngleUnit.RADIAN,
        native_force_unit=ForceUnit.NEWTON,
        notes="unit-test fixture",
    )


def events() -> SwingEventsV1:
    """Return landmarks inside the keypoint time span."""
    return SwingEventsV1(address_s=1.0, top_s=1.02, impact_s=1.03, finish_s=1.04)


def sample_trajectory() -> CanonicalSwingTrajectory:
    """A fully populated, valid SI Z-up canonical swing trajectory."""
    return CanonicalSwingTrajectory(
        events=events(),
        keypoints=keypoint_stream(),
        force_plates=force_plate_stream(),
        provenance=provenance(),
    )
