"""Retarget markerless image observations onto the MuJoCo Tiger Woods model.

Observed image joints are projected onto the 12-coordinate bounds of
``mujoco-tiger-woods-2000``. Grip separation is then measured from that
model's two-hand sites. Phase labels, a physical shaft angle, a noise floor,
and pixel reprojection are left unavailable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .tiger_broadcast_facing import (
    FacingIndeterminateError,
    source_facing_from_landmarks,
)
from .tiger_trajectory_fitter import (
    SlidingWindowFitterConfig,
    _LB,
    _N_DOF,
    _UB,
    _hand_grip,
)

SCHEMA_VERSION = "markerless-residual-scorecard/1.0.0"
_MODEL_ID = "mujoco-tiger-woods-2000"
_WIDTH = 1280.0
_HEIGHT = 720.0
_COLUMNS = (
    "spine_flexion",
    "lateral_lean",
    "axial_rotation",
    "lead_shoulder_elevation",
    "lead_elbow",
    "trail_shoulder_elevation",
    "trail_elbow",
    "lead_foot_x",
    "lead_foot_y",
    "trail_foot_x",
    "trail_foot_y",
    "trail_heel_lift",
)
_PROFILE_UNOBSERVED = frozenset({1, 2})
_TORSO = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
_ELEVATION = ("left_wrist", "right_wrist", "left_shoulder", "right_shoulder")
_CLUB = frozenset({"inlier", "rejected", "missing"})
_HONESTY = (
    "noise_floor_unavailable",
    "phase_annotations_unavailable",
    "pixel_reprojection_unavailable",
    "shaft_angle_unavailable",
)


@dataclass(frozen=True, slots=True)
class ResidualScorecard:
    """Image-only residual. The held-out gate cannot pass from this record."""

    schema_version: str
    model_id: str
    config_sha256: str
    qualification: str
    timebase: str
    physical_time_verified: bool
    phase_annotations: str
    shaft_angle: str
    noise_floor: str
    pixel_reprojection: str
    status: str
    failure_reasons: tuple[str, ...]
    mean_observed_joint_residual_rad: float | None
    max_grip_separation_m: float | None
    grip_evaluable: bool
    grip_gate_passed: bool | None
    observed_columns: tuple[str, ...]
    unobserved_columns: tuple[str, ...]
    frame_count: int
    frames_without_joints: int
    club_inlier_count: int
    club_rejected_count: int
    club_missing_count: int
    fitted_angles: tuple[tuple[float, ...], ...] | None
    content_sha256: str = ""

    def __post_init__(self) -> None:
        """Keep the record image-only and hash the canonical payload."""
        if (
            self.schema_version != SCHEMA_VERSION
            or self.model_id != _MODEL_ID
            or self.qualification != "image_observations_only"
            or self.timebase != "unverified"
            or self.physical_time_verified is not False
            or self.phase_annotations != "unavailable"
            or self.shaft_angle != "unavailable"
            or self.noise_floor != "unavailable"
            or self.pixel_reprojection != "unavailable"
            or self.status != "below_gate"
        ):
            raise ValueError("residual scorecard broke its image-only contract")
        if any(name not in self.failure_reasons for name in _HONESTY):
            raise ValueError("scorecard dropped an honesty failure")
        names = set(self.observed_columns) | set(self.unobserved_columns)
        if names != set(_COLUMNS) or set(self.observed_columns) & {
            _COLUMNS[index] for index in _PROFILE_UNOBSERVED
        }:
            raise ValueError("column coverage does not match the model")
        counted = (
            self.club_inlier_count + self.club_rejected_count + self.club_missing_count
        )
        if counted != self.frame_count or self.frame_count < 1:
            raise ValueError("club coverage must account for every frame")
        digest = _sha256(self.to_payload())
        if self.content_sha256 and self.content_sha256 != digest:
            raise ValueError("content_sha256 mismatch")
        if not self.content_sha256:
            object.__setattr__(self, "content_sha256", digest)

    def to_payload(self) -> dict[str, Any]:
        """Canonical fields, excluding the content hash."""
        payload = asdict(self)
        payload.pop("content_sha256")
        return payload

    def to_json(self) -> str:
        """Serialize the scorecard, including its content hash."""
        payload = self.to_payload()
        payload["content_sha256"] = self.content_sha256
        return json.dumps(payload, sort_keys=True, allow_nan=False, indent=2)


def retarget_markerless_observations(
    rows: Sequence[Mapping[str, Any]],
    receipt: Mapping[str, Any],
    config: SlidingWindowFitterConfig | None = None,
) -> ResidualScorecard:
    """Project ingest rows onto the Tiger Woods model and score the residual.

    Preconditions: ``receipt`` is historical-capture/1.0.0, image-only, with
    unverified time and unavailable phases. Rows carry normalized landmarks,
    unavailable pose_3d, and a club status, and no phase or physical time.

    Postconditions: status is ``below_gate``. Lateral lean and axial rotation
    stay unobserved. Unobserved coordinates stay at address and are excluded
    from the residual.
    """
    _require_receipt(receipt)
    checked = _require_rows(rows)
    cfg = config or SlidingWindowFitterConfig()
    if cfg.model_id != _MODEL_ID:
        raise ValueError("retarget target must be the MuJoCo Tiger Woods model")
    targets, observed = _image_targets(checked)
    fitted = None if not observed.any() else _project(targets, observed)
    return _scorecard(cfg, checked, targets, observed, fitted)


def write_residual_scorecard(card: ResidualScorecard, destination: Path) -> None:
    """Write the scorecard JSON. The file contains no image and no video."""
    if not isinstance(card, ResidualScorecard):
        raise TypeError("card must be a ResidualScorecard")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(card.to_json() + "\n", encoding="utf-8")


def _scorecard(
    cfg: SlidingWindowFitterConfig,
    rows: list[dict[str, Any]],
    targets: np.ndarray,
    observed: np.ndarray,
    fitted: np.ndarray | None,
) -> ResidualScorecard:
    coverage = np.atleast_1d(np.asarray(observed.any(axis=0), dtype=bool))
    seen = [bool(coverage[index]) for index in range(int(coverage.shape[0]))]
    present = tuple(name for name, flag in zip(_COLUMNS, seen, strict=True) if flag)
    absent = tuple(name for name, flag in zip(_COLUMNS, seen, strict=True) if not flag)
    mean = None if fitted is None else _residual(targets, observed, fitted)
    armed = np.all(observed[:, 3:7], axis=1)
    separation = _grip(fitted, armed) if fitted is not None and armed.any() else None
    reasons = list(_HONESTY)
    if fitted is None:
        reasons.append("observed_joints_missing")
    if _incomplete(observed):
        reasons.append("joint_coverage_incomplete")
    if mean is not None and mean > cfg.reprojection_gate:
        reasons.append("joint_residual_above_gate")
    if separation is not None and separation > cfg.grip_tol_m:
        reasons.append("grip_above_gate")
    counts = dict.fromkeys(_CLUB, 0)
    for row in rows:
        counts[_observation(row)["club"]["status"]] += 1
    angles = None
    if fitted is not None:
        angles = tuple(tuple(float(value) for value in row) for row in fitted)
    return ResidualScorecard(
        schema_version=SCHEMA_VERSION,
        model_id=cfg.model_id,
        config_sha256=cfg.config_sha256,
        qualification="image_observations_only",
        timebase="unverified",
        physical_time_verified=False,
        phase_annotations="unavailable",
        shaft_angle="unavailable",
        noise_floor="unavailable",
        pixel_reprojection="unavailable",
        status="below_gate",
        failure_reasons=tuple(sorted(set(reasons))),
        mean_observed_joint_residual_rad=mean,
        max_grip_separation_m=separation,
        grip_evaluable=separation is not None,
        grip_gate_passed=None if separation is None else separation <= cfg.grip_tol_m,
        observed_columns=present,
        unobserved_columns=absent,
        frame_count=len(rows),
        frames_without_joints=int((~observed.any(axis=1)).sum()),
        club_inlier_count=counts["inlier"],
        club_rejected_count=counts["rejected"],
        club_missing_count=counts["missing"],
        fitted_angles=angles,
    )


def _project(targets: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Hold unobserved coordinates at address and clip the rest to the model."""
    pose = np.where(observed, np.clip(targets, _LB, _UB), 0.0)
    if np.any(np.abs(pose[~observed]) > 1e-12):
        raise ValueError("unobserved model coordinates were filled")
    return pose


def _residual(targets: np.ndarray, observed: np.ndarray, pose: np.ndarray) -> float:
    diff = (pose - targets)[observed]
    mean = float(np.sqrt(np.mean(np.square(diff))))
    if not math.isfinite(mean) or mean < 0.0:
        raise ValueError("joint residual must be finite and non-negative")
    return mean


def _grip(pose: np.ndarray, armed: np.ndarray) -> float:
    lead, trail = _hand_grip(pose)
    separation = float(np.max(np.linalg.norm(lead - trail, axis=1)[armed]))
    if not math.isfinite(separation) or separation < 0.0:
        raise ValueError("grip separation must be finite and non-negative")
    return separation


def _incomplete(observed: np.ndarray) -> bool:
    for index in range(len(_COLUMNS)):
        if index in _PROFILE_UNOBSERVED:
            continue
        if not bool(observed[:, index].all()):
            return True
    return False


def _image_targets(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    targets = np.zeros((len(rows), _N_DOF))
    observed = np.zeros((len(rows), _N_DOF), dtype=bool)
    sign = _facing_sign(rows)
    scale = _trunk_scale(rows)
    origin = _ankle_origin(rows[0])
    for index, row in enumerate(rows):
        landmarks = _observation(row)["landmarks"]
        _fill_pose(targets, observed, index, landmarks, sign, scale, origin)
    return targets, observed


def _fill_pose(
    targets: np.ndarray,
    observed: np.ndarray,
    index: int,
    landmarks: Mapping[str, Any],
    sign: float | None,
    scale: float | None,
    origin: tuple[np.ndarray, np.ndarray] | None,
) -> None:
    if sign is not None and _has(landmarks, _TORSO):
        spine = _mid(landmarks, "shoulder") - _mid(landmarks, "hip")
        targets[index, 0] = math.atan2(float(spine[0]) * sign, -float(spine[1]))
        observed[index, 0] = True
    if sign is not None and _has(landmarks, _ELEVATION):
        arm = _xy(landmarks, "left_wrist") + _xy(landmarks, "right_wrist")
        arm -= _xy(landmarks, "left_shoulder") + _xy(landmarks, "right_shoulder")
        targets[index, 3] = targets[index, 5] = math.atan2(
            float(arm[0]) * sign, float(arm[1])
        )
        observed[index, 3] = observed[index, 5] = True
    for side, column in (("left", 4), ("right", 6)):
        names = (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")
        if sign is not None and _has(landmarks, names):
            targets[index, column] = _angle_at(
                _xy(landmarks, names[0]),
                _xy(landmarks, names[1]),
                _xy(landmarks, names[2]),
                sign,
            )
            observed[index, column] = True
    if sign is None or scale is None or origin is None:
        return
    for side, column, anchor in (("left", 7, origin[0]), ("right", 9, origin[1])):
        name = f"{side}_ankle"
        if name not in landmarks:
            continue
        ankle = _xy(landmarks, name)
        targets[index, column] = (float(ankle[0]) - float(anchor[0])) * sign * scale
        targets[index, column + 1] = (float(anchor[1]) - float(ankle[1])) * scale
        observed[index, column] = observed[index, column + 1] = True
    if observed[index, 10]:
        targets[index, 11] = max(0.0, float(targets[index, 10]))
        observed[index, 11] = True


def _facing_sign(rows: list[dict[str, Any]]) -> float | None:
    votes = []
    for row in rows:
        try:
            votes.append(source_facing_from_landmarks(_observation(row)["landmarks"]))
        except (KeyError, FacingIndeterminateError, TypeError, ValueError):
            continue
    if not votes:
        return None
    right = sum(item == "right" for item in votes)
    return 1.0 if right > len(votes) - right else -1.0


def _trunk_scale(rows: list[dict[str, Any]]) -> float | None:
    lengths = []
    for row in rows:
        landmarks = _observation(row)["landmarks"]
        if _has(landmarks, _TORSO):
            spine = _mid(landmarks, "shoulder") - _mid(landmarks, "hip")
            lengths.append(float(math.hypot(float(spine[0]), float(spine[1]))))
    if not lengths:
        return None
    lengths.sort()
    return 0.55 / max(lengths[len(lengths) // 2], 1e-6)


def _ankle_origin(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    landmarks = _observation(row)["landmarks"]
    if not _has(landmarks, ("left_ankle", "right_ankle")):
        return None
    return _xy(landmarks, "left_ankle"), _xy(landmarks, "right_ankle")


def _has(landmarks: Mapping[str, Any], names: tuple[str, ...]) -> bool:
    return all(name in landmarks for name in names)


def _mid(landmarks: Mapping[str, Any], stem: str) -> np.ndarray:
    return 0.5 * (_xy(landmarks, f"left_{stem}") + _xy(landmarks, f"right_{stem}"))


def _xy(landmarks: Mapping[str, Any], name: str) -> np.ndarray:
    point = landmarks[name]
    if not isinstance(point, Mapping):
        raise TypeError(f"{name} must be a landmark mapping")
    return np.array(
        [
            _number(point.get("x"), name) * _WIDTH,
            _number(point.get("y"), name) * _HEIGHT,
        ]
    )


def _angle_at(
    proximal: np.ndarray, joint: np.ndarray, distal: np.ndarray, sign: float
) -> float:
    inward = proximal - joint
    outward = distal - joint
    cross = float(inward[0] * outward[1] - inward[1] * outward[0])
    return sign * math.atan2(cross, float(inward @ outward))


def _require_receipt(receipt: Mapping[str, Any]) -> None:
    if not isinstance(receipt, Mapping):
        raise TypeError("receipt must be a mapping")
    pose = receipt.get("pose_3d")
    if (
        receipt.get("schema_version") != "historical-capture/1.0.0"
        or receipt.get("qualification") != "image_observations_only"
        or receipt.get("timebase") != "unverified"
        or receipt.get("physical_time_verified") is not False
        or receipt.get("phase_annotations") != "unavailable"
        or not isinstance(pose, Mapping)
        or pose.get("status") != "unavailable"
    ):
        raise ValueError("physical time is not verified for this image-only receipt")
    if "noise_floor" in receipt and receipt.get("noise_floor") != "unavailable":
        raise ValueError("noise floor must stay unavailable")
    if "shaft_angle_deg" in receipt or (
        "shaft_angle" in receipt and receipt.get("shaft_angle") != "unavailable"
    ):
        raise ValueError("shaft angle must not be invented")


def _require_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        raise ValueError("observations must be a non-empty sequence of rows")
    checked: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError("each observation row must be a mapping")
        observation = _observation(row)
        if "phase" in row or "phase" in observation:
            raise ValueError(
                "phase annotations are unavailable and must not be supplied"
            )
        frame = row.get("frame")
        if not isinstance(frame, Mapping):
            raise TypeError("frame must be a mapping")
        frame_id = frame.get("frame_id")
        if (
            not isinstance(frame_id, str)
            or not frame_id
            or frame_id.strip() != frame_id
        ):
            raise ValueError("frame_id must be a non-empty trimmed string")
        if frame_id in seen:
            raise ValueError(f"duplicate frame_id {frame_id}")
        seen.add(frame_id)
        if frame.get("physical_time_s") is not None:
            raise ValueError("physical time is not verified")
        pose = observation.get("pose_3d")
        club = observation.get("club")
        if observation.get("coordinate_system") != "normalized_image_xy":
            raise ValueError("landmarks must be normalized image coordinates")
        if not isinstance(pose, Mapping) or pose.get("status") != "unavailable":
            raise ValueError("pose_3d must stay unavailable")
        if not isinstance(club, Mapping) or club.get("status") not in _CLUB:
            raise ValueError("ingest club observation is required")
        if not isinstance(observation.get("landmarks"), Mapping):
            raise TypeError("landmarks must be a mapping")
        checked.append(dict(row))
    return checked


def _observation(row: Mapping[str, Any]) -> dict[str, Any]:
    observation = row.get("observation")
    if not isinstance(observation, Mapping):
        raise TypeError("observation must be a mapping")
    return dict(observation)


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
