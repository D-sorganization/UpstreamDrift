"""Tiger 2000 broadcast-facing camera resolution and overlay alignment (#16056).

The shipped Tiger Woods 2000 side-by-side render used a fixed profile camera
azimuth and showed the MuJoCo golfer facing 180 degrees away from the
broadcast source. This module keeps facing as measured data: derive the
source-facing direction from pinned observation landmarks, project the posed
model through the renderer's own camera frame, and flip the azimuth by 180
degrees whenever the two facings disagree. It also fits the scale plus
translation that aligns projected model pixels onto source pixels for the
overlay comparison view. Pure data: no MuJoCo or OpenCV imports; camera
poses arrive as ``CameraFrame`` records from ``mujoco.mjv_cameraFrame``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from ._validation import check_id, check_pos_int, check_strict_float
from .projection import PinholeCameraModel

Facing = Literal["left", "right"]
_SIGN: Final = {"right": 1.0, "left": -1.0}


class FacingIndeterminateError(ValueError):
    """Raised when observations carry no horizontal witness of facing."""


def _pair(point: object, field_name: str) -> tuple[float, float]:
    if len(point) != 2:  # type: ignore[arg-type]
        raise ValueError(f"{field_name} must be a 2-tuple, got {point!r}")
    x = check_strict_float(point[0], f"{field_name}.x")  # type: ignore[index]
    y = check_strict_float(point[1], f"{field_name}.y")  # type: ignore[index]
    return x, y


def facing_from_horizontal(
    anchor_x: float, target_x: float, *, min_separation_px: float = 1e-9
) -> Facing:
    """Classify the head-overs-torso direction as facing left or right.

    Preconditions: both witnesses are finite and |target - anchor| exceeds
    min_separation_px; otherwise FacingIndeterminateError is raised because
    a head horizontally over the hips cannot witness a facing direction.
    """
    a = check_strict_float(anchor_x, "anchor_x")
    t = check_strict_float(target_x, "target_x")
    sep = check_strict_float(min_separation_px, "min_separation_px")
    dx = t - a
    if abs(dx) <= sep:
        raise FacingIndeterminateError(
            f"head-hip separation {dx} px <= {sep} cannot witness facing"
        )
    return "right" if dx > 0.0 else "left"


def source_facing_from_landmarks(landmarks: dict) -> Facing:
    """Facing in the broadcast frame from nose versus hip-mid landmarks.

    Precondition: landmarks carries nose, left_hip and right_hip entries
    with finite x/y. The head sits ahead of the pelvis in the facing
    direction for a down-the-line camera across all swing phases.
    """
    for key in ("nose", "left_hip", "right_hip"):
        if key not in landmarks:
            raise KeyError(f"landmarks missing facing witness {key!r}")
        _pair((landmarks[key]["x"], landmarks[key]["y"]), f"landmarks[{key!r}]")
    hip_mid_x = 0.5 * (landmarks["left_hip"]["x"] + landmarks["right_hip"]["x"])
    return facing_from_horizontal(hip_mid_x, landmarks["nose"]["x"])


def model_facing_from_pixels(head_px: tuple, hip_px: tuple) -> Facing:
    """Facing of the projected model under the same head-ahead-of-hips rule."""
    return facing_from_horizontal(
        _pair(hip_px, "hip_px")[0], _pair(head_px, "head_px")[0]
    )


def facing_mismatch_deg(model_facing: Facing, source_facing: Facing) -> float:
    """Unsigned yaw disagreement between model and source facings (0 or 180)."""
    if model_facing not in _SIGN or source_facing not in _SIGN:
        raise ValueError("facing must be 'left' or 'right'")
    return 0.0 if _SIGN[model_facing] == _SIGN[source_facing] else 180.0


def resolve_profile_azimuth(
    azimuth_deg: float, model_facing: Facing, source_facing: Facing
) -> float:
    """Return the profile azimuth that makes the model face like the source.

    Postcondition: result lies in (-180, 180]; a 180-degree camera flip
    mirrors the apparent facing, so a mismatch flips and a match keeps.
    """
    az = check_strict_float(azimuth_deg, "azimuth_deg")
    resolved = az + facing_mismatch_deg(model_facing, source_facing)
    return ((resolved + 180.0) % 360.0) - 180.0


def gate_facing_evidence(
    *,
    source_facing: Facing,
    model_facing_at_request: Facing,
    azimuth_requested_deg: float,
    azimuth_resolved_deg: float,
    model_facing_after_gate: Facing,
) -> dict[str, object]:
    """Record what the facing gate measured against what it actually applied.

    Every facing here is a witness in the declared broadcast image-horizontal
    frame (``right`` = head ahead of hips toward image right); the dots compare
    apparent facing, never world axes. The record separates the flip the
    measurement required from the flip the camera applied and re-checks facing
    after the flip, so a gate that skipped its flip or ran on stale data
    reports itself as failing instead of certifying the intended outcome.
    """
    for name, facing in (
        ("source_facing", source_facing),
        ("model_facing_at_request", model_facing_at_request),
        ("model_facing_after_gate", model_facing_after_gate),
    ):
        if facing not in _SIGN:
            raise ValueError(f"{name} must be 'left' or 'right', got {facing!r}")
    requested = check_strict_float(azimuth_requested_deg, "azimuth_requested_deg")
    resolved = check_strict_float(azimuth_resolved_deg, "azimuth_resolved_deg")
    raw_dot = _SIGN[model_facing_at_request] * _SIGN[source_facing]
    required_flip = facing_mismatch_deg(model_facing_at_request, source_facing)
    applied = ((resolved - requested + 180.0) % 360.0) - 180.0
    post_dot = _SIGN[model_facing_after_gate] * _SIGN[source_facing]
    return {
        "frame": "broadcast image horizontal; right = +1",
        "raw_dot": raw_dot,
        "required_flip_deg": required_flip,
        "applied_flip_deg": applied,
        "gate_consistent": abs(abs(applied) - required_flip) <= 1e-6,
        "post_gate_dot": post_dot,
        "post_gate_verified": post_dot > 0.0,
    }


def _cross(a: tuple, b: tuple) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class CameraFrame:
    """Orthonormal free-camera pose as reported by mujoco.mjv_cameraFrame."""

    position: tuple[float, float, float]
    forward: tuple[float, float, float]
    up: tuple[float, float, float]
    right: tuple[float, float, float]

    def __post_init__(self) -> None:
        for name in ("position", "forward", "up", "right"):
            vec = getattr(self, name)
            if len(vec) != 3:
                raise ValueError(f"{name} must be 3 floats, got {vec!r}")
            for i, c in enumerate(vec):
                check_strict_float(c, f"{name}[{i}]")
        for name in ("forward", "up", "right"):
            vec = getattr(self, name)
            norm = math.sqrt(sum(c * c for c in vec))
            if abs(norm - 1.0) > 1e-9:
                raise ValueError(f"{name} must be unit length, got norm {norm}")
        if any(
            abs(x - y) > 1e-9
            for x, y in zip(_cross(self.forward, self.up), self.right, strict=True)
        ):
            raise ValueError("camera frame must satisfy right = forward x up")


def camera_frame_to_pinhole(
    frame: CameraFrame,
    *,
    camera_id: str,
    width_px: int,
    height_px: int,
    fovy_deg: float,
) -> PinholeCameraModel:
    """Convert a MuJoCo camera frame to the canonical analytic pinhole model.

    Postconditions: image x runs along ``right``, image y (down) along
    ``-up``, depth along ``forward``; fx == fy == (height/2)/tan(fovy/2)
    with the principal point at the image center, matching MuJoCo's own
    vertical-fovy offscreen projection.
    """
    check_id(camera_id, "camera_id")
    w, h = check_pos_int(width_px, "width_px"), check_pos_int(height_px, "height_px")
    fovy = check_strict_float(fovy_deg, "fovy_deg")
    if not 0.0 < fovy < 180.0:
        raise ValueError(f"fovy_deg must lie in (0, 180), got {fovy}")
    focal = (h / 2.0) / math.tan(math.radians(fovy) / 2.0)
    rot = frame.right + tuple(-c for c in frame.up) + frame.forward
    pos = frame.position
    t = tuple(-sum(rot[i * 3 + k] * pos[k] for k in range(3)) for i in range(3))
    return PinholeCameraModel(
        camera_id=camera_id,
        width_px=w,
        height_px=h,
        fx=focal,
        fy=focal,
        cx=w / 2.0,
        cy=h / 2.0,
        rotation_world_to_camera=rot,
        translation_world_to_camera=t,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class SimilarityTransform:
    """Isotropic scale + translation mapping model pixels onto source pixels."""

    scale: float
    tx: float
    ty: float

    def __post_init__(self) -> None:
        for name in ("scale", "tx", "ty"):
            check_strict_float(getattr(self, name), name)

    def apply(
        self, points: Sequence[tuple[float, float]]
    ) -> tuple[tuple[float, float], ...]:
        """Map each model-space point into source-pixel space."""
        return tuple(
            (self.scale * x + self.tx, self.scale * y + self.ty) for x, y in points
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class OverlayAlignment:
    """Similarity fit plus measured reprojection residuals in source pixels."""

    transform: SimilarityTransform
    mean_residual_px: float
    max_residual_px: float


def fit_similarity_transform(
    model_points: Sequence[tuple[float, float]],
    source_points: Sequence[tuple[float, float]],
) -> OverlayAlignment:
    """Least-squares fit of scale + translation between two pixel point sets.

    Preconditions: at least 3 corresponding finite pairs and a non-zero
    model-point spread (coincident points cannot witness a scale).
    Postcondition: residuals are measured, never assumed, so the overlay
    reports its own alignment quality.
    """
    if len(model_points) != len(source_points):
        raise ValueError("model_points and source_points must pair up")
    m = [_pair(p, "model_point") for p in model_points]
    q = [_pair(p, "source_point") for p in source_points]
    if len(m) < 3:
        raise ValueError(f"need >= 3 correspondence pairs, got {len(m)}")
    n = float(len(m))
    mx, my = sum(p[0] for p in m) / n, sum(p[1] for p in m) / n
    qx, qy = sum(p[0] for p in q) / n, sum(p[1] for p in q) / n
    dm = [(p[0] - mx, p[1] - my) for p in m]
    dq = [(p[0] - qx, p[1] - qy) for p in q]
    spread = sum(dx * dx + dy * dy for dx, dy in dm)
    if spread <= 1e-12:
        raise ValueError("model points are coincident; scale is unidentifiable")
    s = (
        sum(dx * ex + dy * ey for (dx, dy), (ex, ey) in zip(dm, dq, strict=True))
        / spread
    )
    tx, ty = qx - s * mx, qy - s * my
    residuals = [
        math.hypot(s * x + tx - x2, s * y + ty - y2)
        for (x, y), (x2, y2) in zip(m, q, strict=True)
    ]
    return OverlayAlignment(
        transform=SimilarityTransform(scale=s, tx=tx, ty=ty),
        mean_residual_px=sum(residuals) / n,
        max_residual_px=max(residuals),
    )
