"""Verify a measured flexible-shaft QP swing against the frozen E1 anchor (#17924)."""

import json
import re
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.club_face import horizontal_face_angle_deg
from src.shared.python.model_appearance.skinned_body import spec_body_poses

from .canonical_anchor_gate import (
    DEFAULT_REPLAY_CHECKPOINTS,
    SWING_EVENT_NAMES,
    VariantArtifact,
    detect_canonical_swing_events,
    evaluate_variant_against_anchor,
    verify_canonical_anchor_integrity,
)
from .club_face_target import face_axis_in_frame, face_centre_in_frame
from .club_shaft_chain import passive_coordinates
from .forward_qp import ForwardQPContractError, QPRollout
from .full_body_schema import require_full_body_schema
from .full_body_spec import validate_full_body_structure
from .measured_rom import ShoulderFK, verify_measured_rom
from .same_input.bundle import InputBundle
from .strength_surface import StrengthSurface, verify_active_torque

Array = NDArray[np.float64]


@dataclass(frozen=True)
class QPTrace:
    """States in spec order including address, moments in active joint order."""

    spec_bytes: bytes
    joints: tuple[str, ...]
    time_s: Array
    qpos: Array
    qvel: Array
    rollout: QPRollout
    active_nm: Array
    passive_nm: Array
    grip_nm: Array


@dataclass(frozen=True)
class SwingSummary:
    """Five event indices, impact observables and peak hand separation."""

    indices: tuple[int, ...]
    speed_m_s: float
    face_deg: float
    path_deg: float
    closure_m: float


@dataclass(frozen=True)
class QPComparison:
    """Side-by-side observations and the sealed E1 verdict."""

    anchor: SwingSummary
    candidate: SwingSummary
    artifact: VariantArtifact


def _summary(spec: dict[str, Any], time: Array, q: Array) -> SwingSummary:
    frames = {f["name"]: f for f in spec["frames"]}
    head = frames["Clubhead"]
    centre = np.r_[face_centre_in_frame(spec, "Clubhead"), 1.0]
    normal = face_axis_in_frame(spec, "Clubhead")
    weld = spec["closure"]
    tracks = np.empty((4, len(time), 3))
    club, shoulder, wrist, normals = tracks
    gaps = np.empty(len(time))
    for i, row in enumerate(q):
        poses = spec_body_poses(
            spec,
            dict(zip(spec["coordinate_order"], np.asarray(row).tolist(), strict=True)),
        )
        pose = poses[head["body"]] @ head["placement"]
        club[i] = (pose @ centre)[:3]
        normals[i] = pose[:3, :3] @ normal
        shoulder[i] = poses[frames["LS"]["body"]][:3, 3]
        wrist[i] = poses[frames["LF"]["body"]][:3, 3]
        a = poses[weld["body_a"]] @ weld["placement_a"]
        b = poses[weld["body_b"]] @ weld["placement_b"]
        gaps[i] = np.linalg.norm(a[:3, 3] - b[:3, 3])

    events = detect_canonical_swing_events(
        time, clubhead=club, lead_shoulder=shoulder, lead_wrist=wrist
    )
    k = events.impact.index
    velocity = (club[k] - club[k - 1]) / (time[k] - time[k - 1])
    return SwingSummary(
        tuple(events.indices().values()),
        float(np.linalg.norm(velocity)),
        horizontal_face_angle_deg(normals[k]),
        horizontal_face_angle_deg(velocity),
        float(gaps.max()),
    )


def _check_sample(data: Array, shape: tuple[int, ...]) -> None:
    if not isinstance(data, np.ndarray) or data.dtype.kind not in "fiu":
        raise ValueError("expected numeric rollout arrays")
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"expected finite data of shape {shape}")


def _check_alignment(trace: QPTrace, anchor: InputBundle, spec: dict[str, Any]) -> None:
    require_full_body_schema(
        spec,
        consumer="QP receipt",
        accepted=[json.loads(anchor.spec_bytes)["schema_version"]],
    )
    validate_full_body_structure(spec)
    passive = passive_coordinates(spec)
    if not passive:
        raise ValueError("expected flexible shaft coordinates")
    shaft = spec["club"]["shaft"]
    heads = [frame["body"] for frame in spec["frames"] if frame["name"] == "Clubhead"]
    if heads != [shaft["tip_link"]] or shaft["tip_link"] == shaft["club_body"]:
        raise ValueError("Clubhead must be on the flexible shaft tip")
    order = anchor.coordinate_order + passive
    if (
        tuple(spec["coordinate_order"]) != order
        or len(set(order)) != len(order)
        or trace.joints != anchor.coordinate_order[6:]
    ):
        raise ValueError("state or active joint order mismatch")
    n = anchor.steps
    _check_sample(trace.time_s, (n + 1,))
    if not np.array_equal(trace.time_s, np.arange(n + 1) * anchor.dt_s):
        raise ValueError("clock must match every frozen sample")
    for state in (trace.qpos, trace.qvel):
        _check_sample(state, (n + 1, len(order)))
    for channel in (
        trace.active_nm,
        trace.grip_nm,
        trace.passive_nm,
        trace.rollout.active_nm,
        trace.rollout.measured,
    ):
        _check_sample(channel, (n, len(trace.joints)))
    if not np.array_equal(trace.rollout.active_nm, trace.active_nm):
        raise ValueError("applied active torque differs from QP output")
    if not np.array_equal(
        trace.rollout.measured, trace.qpos[1:, 6 : len(anchor.coordinate_order)]
    ):
        raise ValueError("post-step positions differ from the measured rollout")


def _check_limits(
    trace: QPTrace,
    spec: dict[str, Any],
    mirrored: bool,
    shoulder_fk: ShoulderFK,
    profiles: Mapping[str, StrengthSurface],
) -> None:
    try:
        verify_measured_rom(
            spec["coordinate_order"],
            trace.qpos,
            mirrored=mirrored,
            shoulder_fk=shoulder_fk,
        )
        active = slice(6, 6 + len(trace.joints))
        verify_active_torque(
            names=trace.joints,
            profiles=profiles,
            qpos=trace.qpos[:-1, active],
            qvel=trace.qvel[:-1, active],
            active_nm=trace.active_nm,
            passive_nm=trace.passive_nm,
            grip_nm=trace.grip_nm,
        )
    except ValueError as exc:
        match = re.fullmatch(
            r"(?:ROM|active torque) violation at joint (.+), frame (\d+)", str(exc)
        )
        if not match:
            raise
        phase = bisect_right(DEFAULT_REPLAY_CHECKPOINTS, int(match[2])) - 1
        raise ForwardQPContractError(
            f"infeasible at joint {match[1]}, phase {SWING_EVENT_NAMES[phase]}"
        ) from exc


def _angle_delta(a: float, b: float) -> float:
    return (a - b + 180) % 360 - 180


def verify_qp_rollout(
    trace: QPTrace,
    *,
    mirrored: bool,
    shoulder_fk: ShoulderFK,
    profiles: Mapping[str, StrengthSurface],
    variant_id: str,
    output_path: Path | str,
) -> QPComparison:
    """Gate all measured samples and seal the comparison without writing any files.

    A contract or hard-limit failure raises. Tracking failures return a failed
    artifact. The caller owns the simulator and subject-specific calibration.
    """
    if not isinstance(trace, QPTrace) or not isinstance(trace.rollout, QPRollout):
        raise TypeError("expected a QPTrace with a QPRollout")
    if not isinstance(trace.spec_bytes, bytes):
        raise TypeError("expected model specification bytes")
    spec = json.loads(trace.spec_bytes)
    if not isinstance(spec, dict):
        raise ValueError("expected a model specification object")
    integrity = verify_canonical_anchor_integrity()
    anchor = InputBundle.load(Path(integrity.bundle_path))
    try:
        _check_alignment(trace, anchor, spec)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError("malformed model specification or trace") from exc
    _check_limits(trace, spec, mirrored, shoulder_fk, profiles)
    ref = _summary(json.loads(anchor.spec_bytes), trace.time_s, anchor.reference_q)
    if ref.indices != DEFAULT_REPLAY_CHECKPOINTS:
        raise ValueError("reference events disagree with the frozen anchor")
    trial = _summary(spec, trace.time_s, trace.qpos)
    shift = max(abs(i - j) for i, j in zip(trial.indices, ref.indices, strict=True))
    diff = trace.qpos[:, : integrity.nv] - anchor.reference_q
    deltas = {
        "event_time_delta_s": shift * anchor.dt_s,
        "clubhead_speed_delta_ms": trial.speed_m_s - ref.speed_m_s,
        "face_angle_delta_deg": _angle_delta(trial.face_deg, ref.face_deg),
        "club_path_delta_deg": _angle_delta(trial.path_deg, ref.path_deg),
        "joint_angle_rmse_rad": float(np.sqrt(np.mean(diff[:, 6:] ** 2))),
        "pelvis_position_delta_m": float(np.linalg.norm(diff[:, :3], axis=1).max()),
        "closure_residual_m": trial.closure_m,
        "max_rom_violation_rad": 0.0,
        "max_torque_violation_nm": 0.0,
    }
    artifact = evaluate_variant_against_anchor(
        variant_id=variant_id,
        controller_mode="constrained_qp_retuned",
        limits_enabled=True,
        output_path=output_path,
        event_indices=dict(zip(SWING_EVENT_NAMES, trial.indices, strict=True)),
        measured_deltas=deltas,
    )
    return QPComparison(ref, trial, artifact)
