"""Motion Capture tool API routes.

Provides REST endpoints for the Motion Capture tool page:
- Capture source enumeration (C3D, OpenPose, MediaPipe)
- Skeleton data retrieval
- Recording/playback control
- Frame-by-frame joint data
- WP-2 keypoint-to-IK coaching seed and club-shaft tempo (#16390)

See issue #1206
"""

from __future__ import annotations

import importlib.util
import logging
import math
import tempfile
from pathlib import Path
from typing import Annotated, Any, overload

import numpy as np
import numpy.typing as npt
from fastapi import APIRouter, File, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from src.api.middleware.upload_limits import write_upload_file_to_path
from src.api.services.grip_relative import GripRelativeRequest, compare_recording
from src.motion_capture.markerless_output_contract import (
    WP2_COACHING,
    ModelScenarioClaim,
)
from src.motion_capture.reconstruct.acquisition_receipt import restricted_token_hits
from src.motion_capture.reconstruct.club_tempo import estimate_swing_tempo
from src.motion_capture.reconstruct.club_track import (
    DEFAULT_MIN_CONFIDENCE,
    track_club_shaft,
)
from src.motion_capture.reconstruct.wp2_ik_bone_solver import (
    DEFAULT_MIN_CONF,
    REQUIRED_JOINTS,
    BoneSegmentConstraint,
    KeypointIkSolution,
    KeypointIkSolverContractError,
    KeypointIkSolverInput,
    RestrictedProvenanceError,
    TopologyShapeContractError,
    solve_keypoint_ik,
)
from src.shared.python.core.contracts import ContractViolationError, precondition
from src.shared.python.motion_pipeline.api import PipelineResponse
from src.shared.python.motion_pipeline.contracts import MarkerTrajectory
from src.shared.python.pose_estimation.registry import (
    capture_source_estimators,
    estimator_availability,
    get_estimator_info,
)

logger = logging.getLogger(__name__)
FloatArray = npt.NDArray[np.float64]

router = APIRouter(prefix="/tools/motion-capture", tags=["motion-capture"])


# ── Request / Response Models ──


class CaptureSource(BaseModel):
    """Available motion capture source."""

    id: str
    name: str
    type: str = Field(description="c3d, openpose, or mediapipe")
    available: bool
    reason: str | None = Field(
        None, description="Why the source is unavailable (None when available)"
    )
    description: str


class JointData(BaseModel):
    """Single joint position and metadata."""

    name: str
    position: list[float] = Field(description="[x, y, z] position")
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    parent: str | None = None


class SkeletonFrame(BaseModel):
    """One frame of skeleton data."""

    frame_index: int
    timestamp: float
    joints: list[JointData]


class RecordingInfo(BaseModel):
    """Metadata about a motion capture recording."""

    name: str
    source_type: str
    total_frames: int
    duration_seconds: float
    frame_rate: float
    joint_names: list[str]


class CaptureSessionRequest(BaseModel):
    """Request to start a capture session."""

    source_type: str = Field(
        "mediapipe", description="Capture source: c3d, openpose, mediapipe"
    )
    frame_rate: float = Field(30.0, description="Target frame rate", gt=0)


class CaptureSessionResponse(BaseModel):
    """Response after starting/stopping a capture session."""

    session_id: str
    status: str
    source_type: str
    message: str


class PlaybackRequest(BaseModel):
    """Request for recording playback control."""

    recording_name: str
    action: str = Field(description="play, pause, stop, seek")
    seek_frame: int | None = Field(None, description="Frame to seek to")


class PlaybackResponse(BaseModel):
    """Response with current playback state."""

    recording_name: str
    status: str
    current_frame: int
    total_frames: int


class C3DUploadResponse(BaseModel):
    """Metadata extracted from an uploaded C3D file.

    Marker positions are converted to meters server-side by the motion
    pipeline's ``C3DAdapter`` so the web visualizer never has to guess
    mm-vs-m scaling.
    """

    recording_name: str
    marker_names: list[str]
    frame_rate: float
    total_frames: int
    duration_seconds: float
    native_units: str = Field(
        description="POINT units declared in the file ('' when absent)"
    )
    converted_units: str = Field(
        "m", description="Units of the stored marker positions"
    )
    pipeline: PipelineResponse | None = Field(
        None,
        description=(
            "Tracked-motion result when ``run_pipeline=true`` was requested; "
            "None when the upload was playback-only"
        ),
    )


# Strict: a JSON bool or numeric string is refused, never coerced to a number.
_Real = Annotated[float, Field(strict=True)]

# The solve is synchronous and costs up to ~0.7 s/frame for 2-D input, so one
# request is bounded to a trimmed 2 s swing window at 60 fps.
MAX_KEYPOINT_IK_FRAMES = 120


class KeypointIkBone(BaseModel):
    """One rigid parent-to-child segment of the golfer or club."""

    model_config = ConfigDict(extra="forbid")

    parent_joint: str
    child_joint: str
    length_m: _Real


class KeypointIkRequest(BaseModel):
    """Permissive body-plus-club keypoints for the WP-2 IK seed (#16390).

    Carries detector keypoints only; raw video is never accepted here.
    """

    model_config = ConfigDict(extra="forbid")

    keypoints: list[list[list[_Real | None]]] = Field(
        min_length=1,
        max_length=MAX_KEYPOINT_IK_FRAMES,
        description=(
            "(frames, joints, 3) z-up metres or (frames, joints, 2) pixels; "
            "null marks an unobserved coordinate"
        ),
    )
    confidence: list[list[_Real]] = Field(
        min_length=1,
        max_length=MAX_KEYPOINT_IK_FRAMES,
        description="(frames, joints) in [0, 1]",
    )
    joint_names: list[str]
    bones: list[KeypointIkBone]
    source_model_id: str = Field(description="Detector identity, provenance-screened")
    camera_intrinsics_px: list[list[_Real]] | None = Field(
        None, description="(3, 3); required for 2-D input"
    )
    camera_extrinsics: list[list[_Real]] | None = Field(
        None, description="(3, 4) world-to-camera [R|t]; required for 2-D input"
    )
    min_confidence: _Real = DEFAULT_MIN_CONF


class KeypointIkResponse(BaseModel):
    """A WP-2 IK seed pose: ``model_scenario``, never a measurement (ADR 0041)."""

    pipeline: str
    scope: str
    provenance_tag: str
    authoritative: bool
    joint_names: list[str] = Field(description="Joint order of the response arrays")
    qpos: list[list[float]]
    fk_positions_m: list[list[list[float]]]
    active_mask: list[list[bool]]
    max_bone_drift_m: float
    weighted_rms_residual: float
    residual_units: str = Field(description="m for 3-D input, px for 2-D input")
    receipt_sha256: str


# Covers a trimmed 2 s swing window at up to 1200 fps.
MAX_CLUB_TEMPO_FRAMES = 2400

_UnitInterval = Annotated[float, Field(strict=True, ge=0.0, le=1.0)]
_ClubPoints = Annotated[
    list[list[_Real | None]],
    Field(
        min_length=3,
        max_length=MAX_CLUB_TEMPO_FRAMES,
        description="(frames, 2) image pixels; null marks an unobserved coordinate",
    ),
]


class ClubTempoRequest(BaseModel):
    """Per-frame grip and club-head pixels for the WP-2 swing tempo (#16390).

    Carries detector keypoints only; raw video is never accepted here.
    """

    model_config = ConfigDict(extra="forbid")

    grip_px: _ClubPoints
    head_px: _ClubPoints
    confidence: list[_UnitInterval] = Field(
        min_length=3,
        max_length=MAX_CLUB_TEMPO_FRAMES,
        description="(frames,) club detector confidence in [0, 1]",
    )
    fps: float = Field(strict=True, ge=1.0, le=10_000.0)
    source_model_id: str = Field(description="Detector identity, provenance-screened")
    min_confidence: _UnitInterval = DEFAULT_MIN_CONFIDENCE


class ClubTempoResponse(BaseModel):
    """Image-plane swing tempo: ``model_scenario``, never a measurement (ADR 0041)."""

    pipeline: str
    scope: str
    provenance_tag: str
    authoritative: bool
    frames: int
    frames_observed: int = Field(description="Frames the shaft tracker accepted")
    start_frame: int = Field(
        description=(
            "First backswing frame above 20 % of peak shaft speed; "
            "later than the true takeaway"
        )
    )
    transition_frame: int
    impact_frame: int = Field(description="Frame of peak image-plane head speed")
    backswing_s: float
    downswing_s: float
    tempo_ratio: float = Field(description="backswing_s / downswing_s")


# ── Skeleton definitions ──
# Estimator skeletons are registry-driven (epic #8390, C2/#8402): a newly
# registered estimator surfaces in /sources, /skeleton, and recordings
# without edits here. The module-level aliases remain for internal helpers.


def _estimator_skeleton(source_type: str) -> list[dict[str, Any]] | None:
    """Resolve registered skeletons, leaving unsupported sources empty."""
    try:
        return list(get_estimator_info(source_type).skeleton)
    except ValueError:
        return None


_MEDIAPIPE_SKELETON: list[dict[str, Any]] = _estimator_skeleton("mediapipe") or []
_OPENPOSE_SKELETON: list[dict[str, Any]] = _estimator_skeleton("openpose") or []

# ── In-memory session state (mutable holder avoids 'global') ──

_sessions: dict[str, dict[str, Any]] = {}
_recordings: dict[str, dict[str, Any]] = {}
_session_state: dict[str, int] = {"counter": 0}
_MAX_CACHE_SIZE = 50


# ── Endpoints ──


@router.get("/sources", response_model=list[CaptureSource])
async def list_capture_sources() -> list[CaptureSource]:
    """List available motion capture sources with honest availability.

    Availability is probed server-side (importability of the backing
    package); unavailable sources carry a human-readable ``reason``.

    See issues #1206, #7454
    """
    sources = []
    listing = [
        (info.name, info.display_name, info.description)
        for info in capture_source_estimators()
    ]
    listing.append(
        ("c3d", "C3D File Import", "Import motion capture data from C3D files")
    )
    for source_id, name, description in listing:
        available, reason = _source_availability(source_id)
        sources.append(
            CaptureSource(
                id=source_id,
                name=name,
                type=source_id,
                available=available,
                reason=reason,
                description=description,
            )
        )
    return sources


@router.get("/skeleton/{source_type}", response_model=list[JointData])
@precondition(
    lambda source_type: source_type is not None and len(source_type.strip()) > 0,
    "Source type must be a non-empty string",
)
async def get_skeleton_template(source_type: str) -> list[JointData]:
    """Get the skeleton joint template for a given source type.

    See issue #1206
    """
    registry_skeleton = _estimator_skeleton(source_type)
    if registry_skeleton is not None:
        skeleton = registry_skeleton
    elif source_type == "c3d":
        # C3D has no fixed skeleton: marker sets are defined per-file and
        # become available after upload (issue #7454). An empty template is
        # honest — clients must not assume a MediaPipe-shaped joint set.
        skeleton = []
    else:
        valid = ", ".join(
            sorted([info.name for info in capture_source_estimators()] + ["c3d"])
        )
        raise HTTPException(
            status_code=400,
            detail=f"Unknown source type: {source_type}. Use one of: {valid}",
        )

    return [
        JointData(
            name=joint["name"],
            position=[0.0, 0.0, 0.0],
            confidence=1.0,
            parent=joint.get("parent"),
        )
        for joint in skeleton
    ]


@router.post("/session/start", response_model=CaptureSessionResponse)
async def start_capture_session(
    request: CaptureSessionRequest,
) -> CaptureSessionResponse:
    """Start a new motion capture session.

    See issue #1206
    """
    valid_sources = {"mediapipe", "openpose", "c3d"}
    if request.source_type not in valid_sources:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid source type. Must be one of: {sorted(valid_sources)}",
        )

    available, reason = _source_availability(request.source_type)
    if not available:
        # No silent fallback to another estimator (issue #7454).
        raise HTTPException(
            status_code=409,
            detail=f"Capture source '{request.source_type}' is unavailable: {reason}",
        )

    _session_state["counter"] += 1
    session_id = f"session_{_session_state['counter']}"

    _sessions[session_id] = {
        "source_type": request.source_type,
        "frame_rate": request.frame_rate,
        "status": "recording",
        "frames": [],
    }
    if len(_sessions) > _MAX_CACHE_SIZE:
        _sessions.pop(next(iter(_sessions)))

    return CaptureSessionResponse(
        session_id=session_id,
        status="recording",
        source_type=request.source_type,
        message=f"Capture session started with {request.source_type} at {request.frame_rate} fps",
    )


@router.post("/session/{session_id}/stop", response_model=CaptureSessionResponse)
@precondition(
    lambda session_id: session_id is not None and len(session_id.strip()) > 0,
    "Session ID must be a non-empty string",
)
async def stop_capture_session(session_id: str) -> CaptureSessionResponse:
    """Stop an active capture session and save the recording.

    See issue #1206
    """
    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    session = _sessions[session_id]
    session["status"] = "stopped"

    # Save as a recording
    recording_name = f"recording_{session_id}"
    _recordings[recording_name] = {
        "source_type": session["source_type"],
        "frame_rate": session["frame_rate"],
        "frames": session["frames"],
    }
    if len(_recordings) > _MAX_CACHE_SIZE:
        _recordings.pop(next(iter(_recordings)))

    return CaptureSessionResponse(
        session_id=session_id,
        status="stopped",
        source_type=session["source_type"],
        message=f"Session stopped. Recording saved as '{recording_name}'",
    )


@router.get("/recordings", response_model=list[RecordingInfo])
async def list_recordings() -> list[RecordingInfo]:
    """List available recordings.

    See issue #1206
    """
    result = []
    for name, rec in _recordings.items():
        frames = rec.get("frames", [])
        frame_rate = rec.get("frame_rate", 30.0)
        total_frames = len(frames)
        duration = total_frames / frame_rate if frame_rate > 0 else 0.0

        joint_names = _recording_joint_names(rec)

        result.append(
            RecordingInfo(
                name=name,
                source_type=rec["source_type"],
                total_frames=total_frames,
                duration_seconds=duration,
                frame_rate=frame_rate,
                joint_names=joint_names,
            )
        )

    return result


@router.post("/playback", response_model=PlaybackResponse)
async def control_playback(request: PlaybackRequest) -> PlaybackResponse:
    """Control recording playback (play, pause, stop, seek).

    See issue #1206
    """
    if request.recording_name not in _recordings:
        raise HTTPException(
            status_code=404,
            detail=f"Recording '{request.recording_name}' not found",
        )

    recording = _recordings[request.recording_name]
    total_frames = len(recording.get("frames", []))

    valid_actions = {"play", "pause", "stop", "seek"}
    if request.action not in valid_actions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid action. Must be one of: {sorted(valid_actions)}",
        )

    current_frame = 0
    if request.action == "seek" and request.seek_frame is not None:
        current_frame = max(0, min(request.seek_frame, total_frames - 1))

    status_map = {
        "play": "playing",
        "pause": "paused",
        "stop": "stopped",
        "seek": "playing",
    }

    return PlaybackResponse(
        recording_name=request.recording_name,
        status=status_map[request.action],
        current_frame=current_frame,
        total_frames=total_frames,
    )


@router.get("/frames/{recording_name}", response_model=list[SkeletonFrame])
def recording_window(
    recording_name: str,
    start: Annotated[int, Query(ge=0)] = 0,
    count: Annotated[int, Query(ge=1, le=120)] = 60,
) -> list[SkeletonFrame]:
    """Read a bounded window of actual frames, stopping at the recording end.

    The start index is inclusive. Preserve original indices, timestamps and
    confidence. Unlike the single-frame endpoint, never pad with rest poses.
    """
    recording = _recordings.get(recording_name)
    if recording is None:
        raise HTTPException(status_code=404, detail="Recording not found")
    frames = recording.get("frames", [])
    return [SkeletonFrame(**frame) for frame in frames[start : start + count]]


@router.get("/frame/{recording_name}/{frame_index}", response_model=SkeletonFrame)
@precondition(
    lambda recording_name, frame_index: (
        recording_name is not None
        and len(recording_name.strip()) > 0
        and frame_index >= 0
    ),
    "Recording name must be non-empty and frame index must be non-negative",
)
async def get_frame(recording_name: str, frame_index: int) -> SkeletonFrame:
    """Get skeleton data for a specific frame.

    See issue #1206
    """
    if recording_name not in _recordings:
        raise HTTPException(
            status_code=404,
            detail=f"Recording '{recording_name}' not found",
        )

    recording = _recordings[recording_name]
    frames = recording.get("frames", [])

    if frame_index < 0 or frame_index >= len(frames):
        # Return a default rest-pose frame using the recording's joint set
        joints = [
            JointData(
                name=name,
                position=[0.0, 0.0, 0.0],
                confidence=0.0,
                parent=_skeleton_parent_for(recording["source_type"], name),
            )
            for name in _recording_joint_names(recording)
        ]

        return SkeletonFrame(
            frame_index=frame_index,
            timestamp=frame_index / recording.get("frame_rate", 30.0),
            joints=joints,
        )

    return SkeletonFrame(**frames[frame_index])


async def _load_c3d_trajectory(file: UploadFile, filename: str) -> MarkerTrajectory:
    """Write an uploaded C3D file to disk temporarily and parse with C3DAdapter."""
    from src.shared.python.motion_pipeline.sources.base import AdapterContractError
    from src.shared.python.motion_pipeline.sources.c3d_adapter import C3DAdapter

    with tempfile.TemporaryDirectory(prefix="mocap_c3d_") as tmp_dir:
        tmp_path = Path(tmp_dir) / "upload.c3d"
        await write_upload_file_to_path(file, tmp_path)
        try:
            return C3DAdapter().load(tmp_path)
        except (
            AdapterContractError,
            ValueError,
            KeyError,
            OSError,
            RuntimeError,
            IndexError,
        ) as exc:
            logger.exception("Failed to parse uploaded C3D file %s", filename)
            raise HTTPException(
                status_code=422,
                detail=f"Could not parse C3D file '{filename}': {exc}",
            ) from exc


def _register_c3d_recording(
    filename: str,
    frame_rate: float,
    frames: list[dict[str, Any]],
    marker_names: list[str],
    *,
    declared_units: bool = False,
) -> str:
    """Register parsed C3D frames into the in-memory recordings cache."""
    _session_state["counter"] += 1
    recording_name = f"c3d_{Path(filename).stem}_{_session_state['counter']}"
    _recordings[recording_name] = {
        "source_type": "c3d",
        "frame_rate": frame_rate,
        "frames": frames,
        "joint_names": marker_names,
        "declared_units": declared_units,
    }
    if len(_recordings) > _MAX_CACHE_SIZE:
        _recordings.pop(next(iter(_recordings)))
    return recording_name


@router.post("/upload-c3d", response_model=C3DUploadResponse)
async def upload_c3d(
    file: UploadFile = File(...),
    run_pipeline: bool = Query(
        False,
        description=(
            "Also hand the parsed trajectory to the motion pipeline "
            "(adapter → preprocessing → scaling → IK → matching) and return "
            "the tracked-motion result in ``pipeline``"
        ),
    ),
    ik_backend: str = Query("geometric", description="IK backend for run_pipeline"),
    matching_backend: str = Query(
        "mujoco", description="Motion matching backend for run_pipeline"
    ),
    matching_model_urdf: str | None = Query(
        None, description="Production URDF path for matching backends that need one"
    ),
) -> C3DUploadResponse:
    """Upload a C3D file and register it as a playback-ready recording.

    The file is parsed once by the motion pipeline's ``C3DAdapter`` — the
    same reader ``POST /api/v1/motion-pipeline/run`` uses — so marker
    positions arrive in meters and format quirks are handled in one place
    (#8865). Returns marker metadata and the recording id usable with the
    playback/frame endpoints.

    With ``run_pipeline=true`` the parsed ``MarkerTrajectory`` is handed to
    ``MotionPipeline`` without re-parsing and the tracked-motion result is
    returned in ``pipeline``. A failed solve does not fail the upload: the
    recording is still registered and ``pipeline.success`` is ``False`` with
    the error message, so the playback half never depends on the solve.

    See issues #7454, #8865
    """
    filename = file.filename or "upload.c3d"
    if not filename.lower().endswith(".c3d"):
        raise HTTPException(
            status_code=400,
            detail=f"Expected a .c3d file, got '{filename}'",
        )

    available, reason = _source_availability("c3d")
    if not available:
        raise HTTPException(
            status_code=503,
            detail=f"C3D import is unavailable: {reason}",
        )

    trajectory = await _load_c3d_trajectory(file, filename)
    marker_names = [str(label) for label in trajectory.metadata["source_labels"]]
    frame_rate = float(trajectory.metadata["fps"])
    frames = _frames_from_trajectory(trajectory, marker_names)
    native_units = (
        str(trajectory.metadata["units"])
        if trajectory.metadata.get("units_declared")
        else ""
    )
    recording_name = _register_c3d_recording(
        filename,
        frame_rate,
        frames,
        marker_names,
        declared_units=bool(native_units.strip()),
    )

    pipeline_response = None
    if run_pipeline:
        pipeline_response = _hand_off_to_pipeline(
            trajectory,
            request_id=recording_name,
            ik_backend=ik_backend,
            matching_backend=matching_backend,
            matching_model_urdf=matching_model_urdf,
        )

    duration = len(frames) / frame_rate if frame_rate > 0 else 0.0
    return C3DUploadResponse(
        recording_name=recording_name,
        marker_names=marker_names,
        frame_rate=frame_rate,
        total_frames=len(frames),
        duration_seconds=duration,
        native_units=native_units,
        converted_units="m",
        pipeline=pipeline_response,
    )


@router.post("/grip-relative")
def grip_relative(request: GripRelativeRequest, response: Response) -> dict[str, Any]:
    """Compare two measured marker triangles off the event loop."""
    recording = _recordings.get(request.recording_name)
    if recording is None:
        raise HTTPException(status_code=404, detail="Recording unavailable")
    response.headers["Cache-Control"] = "no-store"
    try:
        return compare_recording(recording, request.reference)
    except (
        KeyError,
        ValueError,
        TypeError,
        OverflowError,
        np.linalg.LinAlgError,
    ) as exc:
        raise HTTPException(
            status_code=422,
            detail="Need a C3D recording with declared units, both labelled clusters and an observed reference within 16384 frames.",
        ) from exc


@router.post("/keypoint-ik", response_model=KeypointIkResponse)
def solve_keypoint_ik_seed(request: KeypointIkRequest) -> KeypointIkResponse:
    """Solve body-plus-club keypoints into a WP-2 coaching IK seed.

    A plain ``def`` so the CPU-bound solve runs in the worker threadpool.
    Every solver contract violation, including a fit that does not converge,
    is a 422 whose ``detail.code`` names the typed error.

    See issue #16390
    """
    try:
        solution = solve_keypoint_ik(
            _keypoint_ik_payload(request), min_conf=request.min_confidence
        )
    except KeypointIkSolverContractError as exc:
        raise _contract_422(exc) from exc
    is_3d = len(request.keypoints[0][0]) == 3
    return _keypoint_ik_response(solution, "m" if is_3d else "px")


@router.post("/club-tempo", response_model=ClubTempoResponse)
def estimate_club_tempo(request: ClubTempoRequest) -> ClubTempoResponse:
    """Estimate swing tempo from detected grip and club-head pixels.

    Unobserved frames are masked, never bridged: a swing whose backswing, top
    pause or impact was not observed is a 422, not an invented tempo. The
    ``detail.code`` of every contract violation names the typed error.

    See issue #16390
    """
    try:
        _screen_source_model(request.source_model_id)
        track = track_club_shaft(
            _rectangular(request.grip_px, "grip_px"),
            _rectangular(request.head_px, "head_px"),
            _rectangular(request.confidence, "confidence"),
            request.fps,
            min_confidence=request.min_confidence,
        )
        tempo = estimate_swing_tempo(track)
    except (KeypointIkSolverContractError, ContractViolationError) as exc:
        raise _contract_422(exc) from exc
    claim = ModelScenarioClaim(
        WP2_COACHING, "tempo", tempo.provenance_tag, tempo.authoritative
    )
    return ClubTempoResponse(
        pipeline=claim.pipeline,
        scope=claim.scope,
        provenance_tag=claim.provenance_tag,
        authoritative=claim.authoritative,
        frames=track.frames,
        frames_observed=track.frames_observed,
        start_frame=tempo.start_frame,
        transition_frame=tempo.transition_frame,
        impact_frame=tempo.impact_frame,
        backswing_s=tempo.backswing_s,
        downswing_s=tempo.downswing_s,
        tempo_ratio=tempo.tempo_ratio,
    )


# ── Helpers ──


def _contract_422(exc: Exception) -> HTTPException:
    """A 422 whose ``detail.code`` names the typed contract error."""
    return HTTPException(
        status_code=422,
        detail={"code": type(exc).__name__, "message": str(exc)},
    )


def _screen_source_model(source_model_id: str) -> None:
    """Refuse a detector that is unnamed or names a restricted source."""
    if not source_model_id.strip():
        raise RestrictedProvenanceError("source_model_id must be a non-empty str")
    if hits := restricted_token_hits(source_model_id):
        raise RestrictedProvenanceError(f"source_model_id names restricted {hits}")


@overload
def _rectangular(rows: list[Any], name: str) -> FloatArray: ...
@overload
def _rectangular(rows: list[Any] | None, name: str) -> FloatArray | None: ...
def _rectangular(rows: list[Any] | None, name: str) -> FloatArray | None:
    """Float array of nested ``rows`` (``None`` leaves become NaN)."""
    if rows is None:
        return None
    try:
        return np.array(rows, dtype=np.float64)
    except ValueError as exc:
        raise TopologyShapeContractError(f"{name} must be rectangular") from exc


def _keypoint_ik_payload(request: KeypointIkRequest) -> KeypointIkSolverInput:
    """Translate the wire request; the solver owns all contract validation."""
    return KeypointIkSolverInput(
        keypoints=_rectangular(request.keypoints, "keypoints"),
        confidence=_rectangular(request.confidence, "confidence"),
        joint_names=tuple(request.joint_names),
        bone_constraints=tuple(
            BoneSegmentConstraint(
                segment_name=f"{bone.parent_joint}->{bone.child_joint}",
                parent_joint=bone.parent_joint,
                child_joint=bone.child_joint,
                length_m=bone.length_m,
            )
            for bone in request.bones
        ),
        camera_intrinsics_px=_rectangular(
            request.camera_intrinsics_px, "camera_intrinsics_px"
        ),
        source_model_id=request.source_model_id,
        camera_extrinsics=_rectangular(request.camera_extrinsics, "camera_extrinsics"),
    )


def _keypoint_ik_response(
    solution: KeypointIkSolution, residual_units: str
) -> KeypointIkResponse:
    """Badge a solution through the ADR 0041 claim contract."""
    claim = ModelScenarioClaim(WP2_COACHING, "ik_seed_pose", solution.provenance_badge)
    return KeypointIkResponse(
        pipeline=claim.pipeline,
        scope=claim.scope,
        provenance_tag=claim.provenance_tag,
        authoritative=claim.authoritative,
        joint_names=list(REQUIRED_JOINTS),
        qpos=solution.qpos.tolist(),
        fk_positions_m=solution.fk_positions_m.tolist(),
        active_mask=solution.active_mask.tolist(),
        max_bone_drift_m=solution.max_bone_drift_m,
        weighted_rms_residual=solution.weighted_rms_residual,
        residual_units=residual_units,
        receipt_sha256=solution.receipt_sha256,
    )


# Non-estimator sources keep a local probe table; estimator sources are
# probed through the registry (C2/#8402). C3D is served by the motion
# pipeline's C3DAdapter, which accepts either of its backends (#8865).
_UNAVAILABLE_REASONS = {
    "c3d": (
        ("upstream_mocap_io", "ezc3d"),
        "no C3D backend is installed on the server "
        "(pip install ezc3d, or build upstream_mocap_io locally: see CONTRIBUTING.md)",
    ),
}


def _source_availability(source_id: str) -> tuple[bool, str | None]:
    """Probe whether a capture source's backing package is importable.

    Returns ``(available, reason)`` where ``reason`` is ``None`` when the
    source is available and a human-readable explanation otherwise.
    """
    if source_id not in _UNAVAILABLE_REASONS:
        return estimator_availability(source_id)
    module_names, reason = _UNAVAILABLE_REASONS[source_id]
    for module_name in module_names:
        try:
            if importlib.util.find_spec(module_name) is not None:
                return True, None
        except (ImportError, ValueError):  # broken partial installs
            logger.warning("Probing importability of %s failed", module_name)
    return False, reason


def _hand_off_to_pipeline(
    trajectory: MarkerTrajectory,
    *,
    request_id: str,
    ik_backend: str,
    matching_backend: str,
    matching_model_urdf: str | None,
) -> PipelineResponse:
    """Run the motion pipeline on an already-parsed trajectory.

    Mirrors ``POST /api/v1/motion-pipeline/run`` but skips the adapter
    stage: the trajectory is passed through as canonical data so the C3D
    file is parsed exactly once. Failures are reported in the response
    rather than raised, because the caller's upload has already succeeded.
    """
    from src.shared.python.motion_pipeline.orchestrator import (
        AdapterOverride,
        MotionPipeline,
        PipelineConfig,
    )

    config = PipelineConfig(
        adapter=AdapterOverride(format="c3d"),
        ik_backend=ik_backend,
        matching_backend=matching_backend,
        matching_model_urdf=matching_model_urdf,
    )
    pipeline = MotionPipeline(config)
    try:
        result = pipeline.run(trajectory)
    except (ValueError, RuntimeError) as exc:
        logger.exception("Motion pipeline hand-off failed for %s", request_id)
        return PipelineResponse.from_error(request_id, str(exc))
    return PipelineResponse.from_result(result, pipeline.get_audit_log())


def _recording_joint_names(recording: dict[str, Any]) -> list[str]:
    """Joint names for a recording: stored names (C3D markers) or skeleton."""
    stored = recording.get("joint_names")
    if stored:
        return list(stored)
    skeleton = _estimator_skeleton(recording["source_type"]) or _MEDIAPIPE_SKELETON
    return [j["name"] for j in skeleton]


def _skeleton_parent_for(source_type: str, joint_name: str) -> str | None:
    """Parent joint from the source's skeleton template (None for C3D markers)."""
    skeleton = _estimator_skeleton(source_type)
    if skeleton is None:
        return None
    for joint in skeleton:
        if joint["name"] == joint_name:
            return joint.get("parent")
    return None


def _frames_from_trajectory(
    trajectory: MarkerTrajectory, marker_names: list[str]
) -> list[dict[str, Any]]:
    """Convert a canonical ``MarkerTrajectory`` into playback frames.

    The adapter drops occluded / non-finite markers from a frame; they are
    re-emitted here zeroed with confidence 0 so every frame lists the full
    marker set and stays JSON-serializable. Present markers get confidence 1.
    """
    frames: list[dict[str, Any]] = []
    for out_index, frame in enumerate(trajectory.frames):
        joints = []
        for name in marker_names:
            marker = frame.markers.get(name)
            position, confidence = [0.0, 0.0, 0.0], 0.0
            if marker is not None and all(
                math.isfinite(v) for v in (marker.x, marker.y, marker.z)
            ):
                position, confidence = [marker.x, marker.y, marker.z], 1.0
            joints.append(
                {
                    "name": name,
                    "position": position,
                    "confidence": confidence,
                    "parent": None,
                }
            )
        frames.append(
            {
                "frame_index": out_index,
                "timestamp": float(frame.timestamp),
                "joints": joints,
            }
        )
    return frames
