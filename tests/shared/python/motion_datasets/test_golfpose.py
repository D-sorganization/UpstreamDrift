"""``golfpose_v1`` contract and adapter tests (UD-16431)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.motion_datasets.canonical import (
    EventContractError,
    NativeFrameId,
    SwingEventsV1,
)
from src.shared.python.motion_datasets.golfpose_adapter import adapt_golfpose
from src.shared.python.motion_datasets.golfpose_contract import (
    BODY_KEYPOINTS_17,
    CLUB_KEYPOINTS_5,
    GOLFPOSE_KEYPOINTS,
    GOLFPOSE_SCHEMA_VERSION,
    N_KEYPOINTS,
    GolfPoseContractError,
    GolfPoseFrameError,
    GolfPoseFrameV1,
    GolfPoseKeypointError,
    GolfPoseSequenceV1,
    GolfPoseTimebaseError,
    GolfPoseTimebaseV1,
    TimebaseMode,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

RATE_HZ = 60.0
FRAME_COUNT = 4


def _positions() -> np.ndarray:
    base = np.linspace(-500.0, 500.0, N_KEYPOINTS * 3).reshape(N_KEYPOINTS, 3)
    return base[None, :, :] + np.arange(FRAME_COUNT)[:, None, None] * 10.0


def _frames(confidence: bool = True) -> tuple[GolfPoseFrameV1, ...]:
    positions = _positions()
    return tuple(
        GolfPoseFrameV1(
            frame_index=index,
            time_s=1.0 + index / RATE_HZ,
            positions=positions[index],
            confidence=(np.full(N_KEYPOINTS, 0.9) if confidence else None),
        )
        for index in range(FRAME_COUNT)
    )


def _events() -> SwingEventsV1:
    return SwingEventsV1(address_s=1.0, top_s=1.01, impact_s=1.02, finish_s=1.03)


def _sequence(**overrides: object) -> GolfPoseSequenceV1:
    fields: dict[str, object] = {
        "subject_id": "P01",
        "swing_id": "S001",
        "frames": _frames(),
        "events": _events(),
    }
    fields.update(overrides)
    return GolfPoseSequenceV1(**fields)  # type: ignore[arg-type]


class TestKeypointContract:
    """The v1 channel set is exactly 17 body keypoints plus 5 golf keypoints."""

    def test_keypoint_constant_is_17_plus_5(self) -> None:
        assert GOLFPOSE_KEYPOINTS == BODY_KEYPOINTS_17 + CLUB_KEYPOINTS_5
        assert len(BODY_KEYPOINTS_17) == 17
        assert len(CLUB_KEYPOINTS_5) == 5
        assert len(set(GOLFPOSE_KEYPOINTS)) == N_KEYPOINTS == 22

    def test_reordered_keypoints_are_rejected(self) -> None:
        with pytest.raises(GolfPoseKeypointError, match="17 body keypoints"):
            _sequence(keypoint_names=tuple(reversed(GOLFPOSE_KEYPOINTS)))

    def test_schema_version_is_golfpose_v1(self) -> None:
        assert _sequence().schema_version == GOLFPOSE_SCHEMA_VERSION == "golfpose_v1"


class TestFrameContract:
    """Frames are finite, complete and strictly increasing in time."""

    def test_wrong_keypoint_count_is_rejected(self) -> None:
        with pytest.raises(GolfPoseFrameError, match="shape"):
            GolfPoseFrameV1(0, 0.0, np.zeros((N_KEYPOINTS - 1, 3)))

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_non_finite_positions_are_rejected(self, bad: float) -> None:
        positions = np.zeros((N_KEYPOINTS, 3))
        positions[3, 1] = bad
        with pytest.raises(GolfPoseFrameError, match="non-finite"):
            GolfPoseFrameV1(0, 0.0, positions)

    def test_confidence_outside_unit_interval_is_rejected(self) -> None:
        with pytest.raises(GolfPoseFrameError, match=r"\[0, 1\]"):
            GolfPoseFrameV1(
                0, 0.0, np.zeros((N_KEYPOINTS, 3)), np.full(N_KEYPOINTS, 1.5)
            )

    def test_non_contiguous_frame_indices_are_rejected(self) -> None:
        frames = list(_frames())
        frames[1] = GolfPoseFrameV1(3, frames[1].time_s, frames[1].positions)
        with pytest.raises(GolfPoseFrameError, match="contiguous"):
            _sequence(frames=tuple(frames))

    def test_non_monotonic_time_is_rejected(self) -> None:
        frames = list(_frames())
        frames[2] = GolfPoseFrameV1(2, frames[1].time_s, frames[2].positions)
        with pytest.raises(GolfPoseFrameError, match="strictly increasing"):
            _sequence(frames=tuple(frames))

    def test_events_outside_the_span_are_rejected(self) -> None:
        with pytest.raises(EventContractError, match="outside"):
            _sequence(
                events=SwingEventsV1(
                    address_s=1.0, top_s=1.01, impact_s=1.02, finish_s=99.0
                )
            )


class TestDocumentContract:
    """The JSON document round-trips and rejects unknown keys."""

    def test_to_dict_round_trips(self) -> None:
        sequence = _sequence()
        payload = sequence.to_dict()
        restored = GolfPoseSequenceV1.from_dict(payload)
        assert restored.to_dict() == payload
        assert restored.native_frame is NativeFrameId.CAM_OPTICAL_RH
        assert restored.native_length_unit.value == "mm"

    def test_unknown_key_is_rejected(self) -> None:
        payload = _sequence().to_dict()
        payload["eula_accepted"] = True
        with pytest.raises(GolfPoseContractError, match="unknown key"):
            GolfPoseSequenceV1.from_dict(payload)

    def test_wrong_schema_version_is_rejected(self) -> None:
        with pytest.raises(GolfPoseContractError, match="schema_version"):
            _sequence(schema_version="golfpose_v2")

    def test_blank_subject_id_is_rejected(self) -> None:
        with pytest.raises(GolfPoseContractError, match="subject_id"):
            _sequence(subject_id="  ")

    @pytest.mark.parametrize("field", ["subject_id", "swing_id", "schema_version"])
    @pytest.mark.parametrize("bad", [None, 123])
    def test_non_string_document_fields_are_rejected(
        self, field: str, bad: object
    ) -> None:
        payload = _sequence().to_dict()
        payload[field] = bad
        with pytest.raises(GolfPoseContractError, match=field):
            GolfPoseSequenceV1.from_dict(payload)


class TestAdapter:
    """Native units and frames are converted explicitly into the canonical form."""

    def test_millimetres_become_metres(self) -> None:
        sequence = _sequence()
        trajectory = adapt_golfpose(sequence)
        np.testing.assert_allclose(
            trajectory.keypoints.positions_m,
            sequence.positions
            / 1000.0
            @ np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]).T,
        )

    def test_camera_optical_frame_maps_y_down_to_z_up(self) -> None:
        positions = np.zeros((N_KEYPOINTS, 3))
        positions[0] = [1000.0, 2000.0, 3000.0]
        frame = GolfPoseFrameV1(0, 1.0, positions)
        second = GolfPoseFrameV1(1, 1.01, positions)
        sequence = _sequence(
            frames=(frame, second),
            events=SwingEventsV1(
                address_s=1.0, top_s=1.002, impact_s=1.005, finish_s=1.009
            ),
        )
        trajectory = adapt_golfpose(sequence)
        np.testing.assert_allclose(
            trajectory.keypoints.positions_m[0, 0], [1.0, 3.0, -2.0]
        )

    def test_z_up_input_is_not_rotated(self) -> None:
        sequence = _sequence(native_frame="z_up_rh", native_length_unit="m")
        trajectory = adapt_golfpose(sequence)
        np.testing.assert_allclose(trajectory.keypoints.positions_m, sequence.positions)

    def test_provenance_and_confidence_are_preserved(self) -> None:
        sequence = _sequence()
        trajectory = adapt_golfpose(sequence)
        assert trajectory.provenance.dataset_id == "nycu_golfpose:P01/S001"
        assert trajectory.provenance.native_length_unit.value == "mm"
        assert trajectory.keypoints.confidence is not None
        assert sequence.confidence is not None
        np.testing.assert_allclose(trajectory.keypoints.confidence, sequence.confidence)
        assert trajectory.keypoints.names == GOLFPOSE_KEYPOINTS
        assert trajectory.events == sequence.events

    def test_canonical_document_round_trips(self) -> None:
        trajectory = adapt_golfpose(_sequence())
        restored = type(trajectory).from_dict(trajectory.to_dict())
        assert restored.canonical_sha256() == trajectory.canonical_sha256()


class TestBoolCoercionRejected:
    """Booleans and strings are never silently coerced into floats."""

    @pytest.mark.parametrize("bad_time", [True, False])
    def test_bool_time_s_is_rejected(self, bad_time: bool) -> None:
        with pytest.raises(GolfPoseFrameError, match="time_s"):
            GolfPoseFrameV1(0, bad_time, np.zeros((N_KEYPOINTS, 3)))

    @pytest.mark.parametrize("bad_time", ["1.0", "soon", None, [1.0]])
    def test_non_numeric_time_s_is_rejected_as_frame_error(
        self, bad_time: object
    ) -> None:
        with pytest.raises(GolfPoseFrameError, match="time_s"):
            GolfPoseFrameV1(0, bad_time, np.zeros((N_KEYPOINTS, 3)))  # type: ignore[arg-type]

    def test_bool_positions_are_rejected(self) -> None:
        with pytest.raises(GolfPoseFrameError, match="positions"):
            GolfPoseFrameV1(0, 0.0, np.ones((N_KEYPOINTS, 3), dtype=bool))

    def test_bool_confidence_is_rejected(self) -> None:
        with pytest.raises(GolfPoseFrameError, match="confidence"):
            GolfPoseFrameV1(
                0,
                0.0,
                np.zeros((N_KEYPOINTS, 3)),
                np.ones(N_KEYPOINTS, dtype=bool),
            )

    def test_bool_event_landmark_is_rejected(self) -> None:
        payload = _sequence().to_dict()
        payload["events"]["address_s"] = True
        with pytest.raises(GolfPoseContractError, match="address_s"):
            GolfPoseSequenceV1.from_dict(payload)


class TestKeypointNamesGuard:
    """A bare string or non-iterable is never treated as keypoint names."""

    def test_string_keypoint_names_are_rejected(self) -> None:
        with pytest.raises(GolfPoseKeypointError, match="keypoint_names"):
            _sequence(keypoint_names=",".join(GOLFPOSE_KEYPOINTS))

    @pytest.mark.parametrize("bad", [123, None, "nose,left_eye"])
    def test_bad_document_keypoint_names_are_rejected(self, bad: object) -> None:
        payload = _sequence().to_dict()
        payload["keypoint_names"] = bad
        with pytest.raises(GolfPoseKeypointError, match="keypoint_names"):
            GolfPoseSequenceV1.from_dict(payload)


class TestConfidenceHomogeneity:
    """Confidence is present on every frame or on none."""

    def test_mixed_confidence_frames_are_rejected(self) -> None:
        frames = list(_frames(confidence=True))
        frames[1] = GolfPoseFrameV1(1, frames[1].time_s, frames[1].positions, None)
        with pytest.raises(GolfPoseContractError, match="confidence"):
            _sequence(frames=tuple(frames))

    def test_mixed_confidence_document_is_rejected(self) -> None:
        payload = _sequence().to_dict()
        payload["frames"][0]["confidence"] = None
        with pytest.raises(GolfPoseContractError, match="confidence"):
            GolfPoseSequenceV1.from_dict(payload)


class TestTimebaseHonesty:
    """An absent or nominal clock is never promoted to an exact timebase."""

    def test_absent_timebase_defaults_to_unverified(self) -> None:
        sequence = _sequence()
        assert sequence.timebase.mode is TimebaseMode.UNVERIFIED
        assert sequence.is_timing_exact is False

    def test_timebase_round_trips_through_the_document(self) -> None:
        timebase = GolfPoseTimebaseV1(mode="verified_pts", evidence="container PTS")
        payload = _sequence(timebase=timebase).to_dict()
        restored = GolfPoseSequenceV1.from_dict(payload)
        assert restored.timebase == timebase
        assert restored.is_timing_exact is True

    def test_verified_timebase_requires_evidence(self) -> None:
        with pytest.raises(GolfPoseTimebaseError, match="evidence"):
            GolfPoseTimebaseV1(mode="verified_pts")

    def test_nominal_fps_requires_a_rate(self) -> None:
        with pytest.raises(GolfPoseTimebaseError, match="rate_hz"):
            GolfPoseTimebaseV1(mode="nominal_fps")

    def test_unverified_timebase_rejects_a_rate_claim(self) -> None:
        with pytest.raises(GolfPoseTimebaseError, match="rate_hz"):
            GolfPoseTimebaseV1(mode="unverified", rate_hz=60.0)

    def test_unknown_timebase_key_is_rejected(self) -> None:
        payload = _sequence().to_dict()
        payload["timebase"]["clock"] = "gps"
        with pytest.raises(GolfPoseContractError, match="unknown key"):
            GolfPoseSequenceV1.from_dict(payload)

    def test_adapter_records_the_timebase_in_provenance(self) -> None:
        trajectory = adapt_golfpose(_sequence())
        assert "timebase=unverified" in trajectory.provenance.notes

    def test_timebase_serializes_without_reaching_through_mode(self) -> None:
        timebase = GolfPoseTimebaseV1(mode="verified_pts", evidence="container PTS")
        assert timebase.mode_value == "verified_pts"
        assert timebase.to_dict() == {
            "mode": "verified_pts",
            "rate_hz": None,
            "evidence": "container PTS",
        }
