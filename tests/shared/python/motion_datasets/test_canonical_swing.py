"""CanonicalSwingTrajectory SI Z-up schema contract tests (UD-16462)."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from src.shared.python.motion_datasets.canonical import (
    CANONICAL_FRAME_ID,
    SCHEMA_VERSION,
    STANDARD_GRAVITY_M_S2,
    AngleUnit,
    CanonicalSwingTrajectory,
    EventContractError,
    ForcePlateStreamV1,
    ForceUnit,
    FrameContractError,
    GravityContractError,
    KeypointStreamV1,
    LengthUnit,
    NativeFrameId,
    NonFiniteSampleError,
    NonMonotonicTimeError,
    NonSiUnitError,
    SwingEventsV1,
    TrajectorySchemaError,
    UnitDeclarationV1,
    angle_to_radians,
    force_to_newtons,
    frame_to_z_up_rh,
    length_to_metres,
)
from tests.shared.python.motion_datasets.builders import (
    KEYPOINT_FRAMES,
    KEYPOINT_NAMES,
    events,
    keypoint_stream,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


class TestSchemaDefaults:
    """The schema only ever declares SI units and the Z-up frame."""

    def test_defaults_declare_si_and_z_up(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        assert sample_trajectory.frame_id == CANONICAL_FRAME_ID == "z_up_rh"
        assert sample_trajectory.schema_version == SCHEMA_VERSION
        assert sample_trajectory.units.as_mapping() == {
            "length": "m",
            "time": "s",
            "angle": "rad",
            "force": "N",
            "mass": "kg",
            "linear_velocity": "m/s",
            "angular_velocity": "rad/s",
        }

    def test_gravity_is_standard_and_points_down_z(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        assert sample_trajectory.gravity_m_s2 == (0.0, 0.0, -STANDARD_GRAVITY_M_S2)

    def test_non_si_unit_declaration_is_rejected(self) -> None:
        with pytest.raises(NonSiUnitError, match="cm"):
            UnitDeclarationV1.from_mapping({"length": "cm"})

    @pytest.mark.parametrize("token", ["mm", "in", "deg", "lbf", "mph"])
    def test_every_non_si_token_is_rejected(self, token: str) -> None:
        with pytest.raises(NonSiUnitError, match=token):
            UnitDeclarationV1.from_mapping({"length": token})

    def test_unknown_unit_channel_is_rejected(self) -> None:
        with pytest.raises(TrajectorySchemaError, match="tempo"):
            UnitDeclarationV1.from_mapping({"tempo": "s"})

    def test_mapping_round_trip(self) -> None:
        units = UnitDeclarationV1.from_mapping({"length": "m", "force": "N"})
        assert units.as_mapping()["length"] == "m"
        assert units.as_mapping()["force"] == "N"


class TestStreamContracts:
    """Each stream validates shape, finiteness and monotonic time."""

    def test_shape_mismatch_is_rejected(self) -> None:
        stream = keypoint_stream()
        with pytest.raises(TrajectorySchemaError, match="positions_m"):
            KeypointStreamV1(
                names=KEYPOINT_NAMES,
                time_s=stream.time_s,
                positions_m=np.zeros((KEYPOINT_FRAMES - 1, 4, 3)),
            )

    def test_non_finite_position_is_rejected(self) -> None:
        stream = keypoint_stream()
        bad = stream.positions_m.copy()
        bad[1, 2, 0] = math.nan
        with pytest.raises(NonFiniteSampleError, match="positions_m"):
            KeypointStreamV1(
                names=KEYPOINT_NAMES, time_s=stream.time_s, positions_m=bad
            )

    def test_non_monotonic_time_is_rejected(self) -> None:
        stream = keypoint_stream()
        with pytest.raises(NonMonotonicTimeError):
            KeypointStreamV1(
                names=KEYPOINT_NAMES,
                time_s=stream.time_s[::-1].copy(),
                positions_m=stream.positions_m,
            )

    def test_duplicate_names_are_rejected(self) -> None:
        stream = keypoint_stream()
        with pytest.raises(TrajectorySchemaError, match="unique"):
            KeypointStreamV1(
                names=("pelvis", "pelvis"),
                time_s=stream.time_s,
                positions_m=stream.positions_m[:, :2, :],
            )

    def test_empty_names_are_rejected(self) -> None:
        stream = keypoint_stream()
        with pytest.raises(TrajectorySchemaError, match="names"):
            KeypointStreamV1(
                names=(), time_s=stream.time_s, positions_m=stream.positions_m
            )

    def test_confidence_out_of_range_is_rejected(self) -> None:
        stream = keypoint_stream()
        bad = stream.confidence.copy()  # type: ignore[union-attr]
        bad[0, 0] = 1.5
        with pytest.raises(TrajectorySchemaError, match="confidence"):
            KeypointStreamV1(
                names=KEYPOINT_NAMES,
                time_s=stream.time_s,
                positions_m=stream.positions_m,
                confidence=bad,
            )

    def test_force_plate_shape_mismatch_is_rejected(self) -> None:
        time_s = np.arange(3) / 480.0
        with pytest.raises(TrajectorySchemaError, match="force_n"):
            ForcePlateStreamV1(
                names=("left", "right"),
                time_s=time_s,
                force_n=np.zeros((3, 1, 3)),
                cop_m=np.zeros((3, 2, 3)),
            )

    def test_force_plate_non_finite_is_rejected(self) -> None:
        time_s = np.arange(3) / 480.0
        force = np.zeros((3, 1, 3))
        force[2, 0, 2] = math.inf
        with pytest.raises(NonFiniteSampleError, match="force_n"):
            ForcePlateStreamV1(
                names=("left",),
                time_s=time_s,
                force_n=force,
                cop_m=np.zeros((3, 1, 3)),
            )


class TestTrajectoryContracts:
    """Trajectory-level cross-stream invariants fail closed."""

    def test_non_z_up_frame_is_rejected(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        with pytest.raises(FrameContractError, match="z_up_rh"):
            dataclasses.replace(sample_trajectory, frame_id="y_up_rh")

    def test_unknown_schema_version_is_rejected(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        with pytest.raises(TrajectorySchemaError, match="schema_version"):
            dataclasses.replace(sample_trajectory, schema_version="canonical_swing_v0")

    def test_gravity_off_the_z_axis_is_rejected(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        with pytest.raises(GravityContractError, match="Z-up"):
            dataclasses.replace(sample_trajectory, gravity_m_s2=(0.0, -9.80665, 0.0))

    def test_gravity_magnitude_is_checked(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        with pytest.raises(GravityContractError, match="magnitude"):
            dataclasses.replace(sample_trajectory, gravity_m_s2=(0.0, 0.0, -5.0))

    def test_event_order_is_enforced(self) -> None:
        with pytest.raises(EventContractError, match="order"):
            SwingEventsV1(address_s=1.0, top_s=1.04, impact_s=1.03, finish_s=1.05)

    def test_events_outside_the_keypoint_span_are_rejected(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        late = SwingEventsV1(address_s=3.0, top_s=3.01, impact_s=3.02, finish_s=3.03)
        with pytest.raises(EventContractError, match="span"):
            dataclasses.replace(sample_trajectory, events=late)

    def test_trajectory_is_frozen(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            sample_trajectory.frame_id = "y_up_rh"  # type: ignore[misc]


class TestCanonicalFingerprint:
    """The SHA-256 fingerprint is deterministic and change-sensitive."""

    def test_same_data_same_sha(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        twin = CanonicalSwingTrajectory(
            events=events(),
            keypoints=keypoint_stream(),
            provenance=sample_trajectory.provenance,
            force_plates=sample_trajectory.force_plates,
        )
        assert twin.canonical_sha256() == sample_trajectory.canonical_sha256()

    def test_tiny_position_change_changes_sha(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        positions = sample_trajectory.keypoints.positions_m.copy()
        positions[0, 0, 0] += 1e-9
        changed = dataclasses.replace(
            sample_trajectory,
            keypoints=dataclasses.replace(
                sample_trajectory.keypoints, positions_m=positions
            ),
        )
        assert changed.canonical_sha256() != sample_trajectory.canonical_sha256()

    def test_negative_zero_is_normalized(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        positions = sample_trajectory.keypoints.positions_m.copy()
        positions[0, 0, 0] = -0.0
        negative = dataclasses.replace(
            sample_trajectory,
            keypoints=dataclasses.replace(
                sample_trajectory.keypoints, positions_m=positions
            ),
        )
        positions[0, 0, 0] = 0.0
        positive = dataclasses.replace(
            sample_trajectory,
            keypoints=dataclasses.replace(
                sample_trajectory.keypoints, positions_m=positions
            ),
        )
        assert negative.canonical_sha256() == positive.canonical_sha256()

    def test_canonical_json_is_sorted_and_compact(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        text = sample_trajectory.canonical_json()
        assert text.startswith('{"events":')
        assert '": ' not in text
        assert '", "' not in text
        assert "\n" not in text
        assert json.loads(text)["frame_id"] == "z_up_rh"

    def test_sha_matches_recomputed_json(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        import hashlib

        expected = hashlib.sha256(
            sample_trajectory.canonical_json().encode("utf-8")
        ).hexdigest()
        assert sample_trajectory.canonical_sha256() == expected


class TestSerialization:
    """to_dict/from_dict round-trip without losing the fingerprint."""

    def test_round_trip_preserves_sha(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        payload = json.loads(json.dumps(sample_trajectory.to_dict()))
        restored = CanonicalSwingTrajectory.from_dict(payload)
        assert restored.canonical_sha256() == sample_trajectory.canonical_sha256()
        np.testing.assert_array_equal(
            restored.keypoints.positions_m, sample_trajectory.keypoints.positions_m
        )
        assert restored.force_plates is not None
        np.testing.assert_array_equal(
            restored.force_plates.force_n,
            sample_trajectory.force_plates.force_n,  # type: ignore[union-attr]
        )

    def test_round_trip_without_force_plates(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        bare = dataclasses.replace(sample_trajectory, force_plates=None)
        restored = CanonicalSwingTrajectory.from_dict(bare.to_dict())
        assert restored.force_plates is None
        assert restored.canonical_sha256() == bare.canonical_sha256()

    def test_unknown_key_is_rejected(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        payload = sample_trajectory.to_dict()
        payload["sneaky"] = 1
        with pytest.raises(TrajectorySchemaError, match="sneaky"):
            CanonicalSwingTrajectory.from_dict(payload)

    def test_missing_key_is_rejected(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        payload = sample_trajectory.to_dict()
        del payload["events"]
        with pytest.raises(TrajectorySchemaError, match="events"):
            CanonicalSwingTrajectory.from_dict(payload)

    def test_non_si_units_in_payload_are_rejected(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        payload = sample_trajectory.to_dict()
        payload["units"]["length"] = "cm"
        with pytest.raises(NonSiUnitError, match="cm"):
            CanonicalSwingTrajectory.from_dict(payload)


class TestSiConversion:
    """Native frames and units convert into SI Z-up exactly."""

    @pytest.mark.parametrize(
        "frame", list(NativeFrameId), ids=[frame.value for frame in NativeFrameId]
    )
    def test_frame_mapping_is_a_proper_rotation(self, frame: NativeFrameId) -> None:
        basis = np.eye(3)
        converted = frame_to_z_up_rh(basis, frame)
        np.testing.assert_allclose(converted @ converted.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(converted) == pytest.approx(1.0)

    def test_y_up_maps_up_to_positive_z(self) -> None:
        converted = frame_to_z_up_rh(np.array([[0.0, 1.0, 0.0]]), NativeFrameId.Y_UP_RH)
        np.testing.assert_allclose(converted, [[0.0, 0.0, 1.0]])

    def test_camera_optical_maps_down_to_positive_z(self) -> None:
        converted = frame_to_z_up_rh(
            np.array([[0.0, -1.0, 0.0]]), NativeFrameId.CAM_OPTICAL_RH
        )
        np.testing.assert_allclose(converted, [[0.0, 0.0, 1.0]])

    def test_pns_local_frame_is_identity(self) -> None:
        points = np.array([[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(
            frame_to_z_up_rh(points, NativeFrameId.PNS_LOCAL_RH), points
        )

    def test_unknown_frame_is_rejected(self) -> None:
        with pytest.raises(FrameContractError, match="bogus"):
            frame_to_z_up_rh(np.zeros((1, 3)), "bogus")  # type: ignore[arg-type]

    def test_bad_point_shape_is_rejected(self) -> None:
        with pytest.raises(TrajectorySchemaError, match="points"):
            frame_to_z_up_rh(np.zeros((1, 2)), NativeFrameId.Z_UP_RH)

    def test_length_units_convert_to_metres(self) -> None:
        values = np.array([100.0, 1.0, 1.0])
        units = [LengthUnit.CENTIMETRE, LengthUnit.MILLIMETRE, LengthUnit.INCH]
        converted = np.array(
            [
                length_to_metres([value], unit)[0]
                for value, unit in zip(values, units, strict=True)
            ]
        )
        np.testing.assert_allclose(converted, [1.0, 0.001, 0.0254])

    def test_force_units_convert_to_newtons(self) -> None:
        assert force_to_newtons([1.0], ForceUnit.POUND_FORCE)[0] == pytest.approx(
            4.4482216152605
        )
        assert force_to_newtons([2.0], ForceUnit.NEWTON)[0] == 2.0

    def test_angle_units_convert_to_radians(self) -> None:
        assert angle_to_radians([180.0], AngleUnit.DEGREE)[0] == pytest.approx(math.pi)
        assert angle_to_radians([1.0], AngleUnit.RADIAN)[0] == 1.0
