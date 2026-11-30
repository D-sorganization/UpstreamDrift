"""Track C 4-keyframe orientation fixture and 4-phase visual contact sheet (#16066)."""

from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo

logger = logging.getLogger(__name__)

FOUR_PHASE_KEYS: tuple[str, ...] = (
    "address",
    "early_downswing",
    "impact",
    "follow_through",
)
PHASE_DISPLAY_LABELS: dict[str, str] = {
    "address": "address",
    "early_downswing": "early_downswing",
    "impact": "impact",
    "follow_through": "follow_through",
}
_HEADER_HEIGHT = 28
_PADDING = 8

FrameInput: TypeAlias = Path | str | Image.Image | np.ndarray


class FacingOrientationError(AssertionError):
    """Raised when golfer facing normals or shoulder ordering fail closed."""


@dataclass(frozen=True)
class PhaseLandmarkFrame:
    """Camera-space orientation normals and shoulder screen-X positions for one phase."""

    pelvis_normal: tuple[float, float, float]
    torso_normal: tuple[float, float, float]
    lead_shoulder_x: float
    trail_shoulder_x: float


@dataclass(frozen=True)
class FacingLandmarkReport:
    """Verification report across the four Track C keyframes."""

    passed: bool
    violations: tuple[str, ...]
    phase_metrics: dict[str, dict[str, float]]


@dataclass(frozen=True)
class FourPhaseSheetReceipt:
    """Verification receipt produced alongside a 4-phase reference contact sheet PNG."""

    output_path: Path
    phases: tuple[str, ...]
    alpha: float
    image_size: tuple[int, int]
    sha256: str
    facing_verified: bool
    phase_labels: dict[str, str]
    metadata: dict[str, str]


def _normalize_vec3(vec: Sequence[float], label: str) -> tuple[float, float, float]:
    if len(vec) != 3:
        raise FacingOrientationError(f"{label} must have length 3, got {len(vec)}")
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise FacingOrientationError(f"{label} contains non-finite values")
    norm = math.sqrt(x * x + y * y + z * z)
    if norm <= 1e-6:
        raise FacingOrientationError(f"{label} has near-zero norm ({norm})")
    return (x / norm, y / norm, z / norm)


def _dot3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _evaluate_phase_landmarks(
    phase: str,
    frame: PhaseLandmarkFrame,
    expected_normal: tuple[float, float, float],
    min_facing_dot: float,
    lead_side: Literal["left", "right"],
) -> tuple[dict[str, float], list[str]]:
    violations: list[str] = []
    try:
        pelvis = _normalize_vec3(frame.pelvis_normal, f"{phase}.pelvis_normal")
        torso = _normalize_vec3(frame.torso_normal, f"{phase}.torso_normal")
    except FacingOrientationError as exc:
        return {}, [str(exc)]

    if not (
        math.isfinite(frame.lead_shoulder_x) and math.isfinite(frame.trail_shoulder_x)
    ):
        return {}, [f"{phase}: shoulder screen-X coordinates must be finite"]

    pelvis_dot = _dot3(pelvis, expected_normal)
    torso_dot = _dot3(torso, expected_normal)
    shoulder_dx = float(frame.lead_shoulder_x) - float(frame.trail_shoulder_x)

    if pelvis_dot <= min_facing_dot:
        violations.append(
            f"{phase}: pelvis facing dot {pelvis_dot:.4f} <= {min_facing_dot:.4f}"
        )
    if torso_dot <= min_facing_dot:
        violations.append(
            f"{phase}: torso facing dot {torso_dot:.4f} <= {min_facing_dot:.4f}"
        )
    if lead_side == "left" and shoulder_dx >= 0.0:
        violations.append(
            f"{phase}: lead shoulder X ({frame.lead_shoulder_x:.4f}) "
            f"not left of trail ({frame.trail_shoulder_x:.4f})"
        )
    elif lead_side == "right" and shoulder_dx <= 0.0:
        violations.append(
            f"{phase}: lead shoulder X ({frame.lead_shoulder_x:.4f}) "
            f"not right of trail ({frame.trail_shoulder_x:.4f})"
        )

    metrics = {
        "pelvis_facing_dot": pelvis_dot,
        "torso_facing_dot": torso_dot,
        "shoulder_dx": shoulder_dx,
    }
    return metrics, violations


def check_golfer_facing_landmarks(
    keyframes: Mapping[str, PhaseLandmarkFrame],
    *,
    expected_facing_vector: tuple[float, float, float] = (0.0, 0.0, 1.0),
    min_facing_dot: float = 0.0,
    lead_side: Literal["left", "right"] = "left",
    raise_on_error: bool = True,
) -> FacingLandmarkReport:
    """Assert signed golfer facing normals and lead/trail shoulder X order across 4 phases."""
    if not isinstance(keyframes, Mapping):
        raise FacingOrientationError("keyframes must be a mapping")
    if lead_side not in ("left", "right"):
        raise ValueError(f"lead_side must be 'left' or 'right', got {lead_side!r}")

    expected_normal = _normalize_vec3(expected_facing_vector, "expected_facing_vector")
    all_violations: list[str] = []
    phase_metrics: dict[str, dict[str, float]] = {}

    for phase in FOUR_PHASE_KEYS:
        frame = keyframes.get(phase)
        if frame is None:
            all_violations.append(f"Missing required keyframe: {phase}")
            continue
        metrics, violations = _evaluate_phase_landmarks(
            phase, frame, expected_normal, min_facing_dot, lead_side
        )
        if metrics:
            phase_metrics[phase] = metrics
        all_violations.extend(violations)

    report = FacingLandmarkReport(
        passed=len(all_violations) == 0,
        violations=tuple(all_violations),
        phase_metrics=phase_metrics,
    )
    if raise_on_error and not report.passed:
        raise FacingOrientationError("; ".join(report.violations))
    return report


def _load_rgb_image(source: FrameInput, tile_size: tuple[int, int]) -> Image.Image:
    if isinstance(source, (Path, str)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Frame image not found: {path}")
        with Image.open(path) as opened:
            rgb = opened.convert("RGB")
    elif isinstance(source, Image.Image):
        rgb = source.convert("RGB")
    elif isinstance(source, np.ndarray):
        arr = np.asarray(source)
        if arr.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        rgb = Image.fromarray(arr).convert("RGB")
    else:
        raise TypeError(f"Unsupported frame input type: {type(source).__name__}")

    if rgb.size != tile_size:
        rgb = rgb.resize(tile_size, Image.Resampling.BILINEAR)
    return rgb


def _render_labeled_tile(
    rendered: Image.Image,
    reference: Image.Image,
    alpha: float,
    label: str,
    tile_size: tuple[int, int],
) -> Image.Image:
    blended = Image.blend(rendered, reference, alpha)
    tile_w, tile_h = tile_size
    tile = Image.new("RGB", (tile_w, tile_h + _HEADER_HEIGHT), color=(24, 28, 34))
    tile.paste(blended, (0, _HEADER_HEIGHT))
    draw = ImageDraw.Draw(tile)
    draw.text((8, 7), label, fill=(240, 244, 248), font=ImageFont.load_default())
    return tile


def _validate_sheet_inputs(
    rendered_frames: Mapping[str, FrameInput],
    reference_frames: Mapping[str, FrameInput],
    alpha: float,
    tile_size: tuple[int, int],
) -> None:
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}")
    if len(tile_size) != 2 or tile_size[0] <= 0 or tile_size[1] <= 0:
        raise ValueError(f"tile_size must be positive (w, h), got {tile_size}")
    for phase in FOUR_PHASE_KEYS:
        if phase not in rendered_frames:
            raise ValueError(f"Missing rendered frame for phase: {phase}")
        if phase not in reference_frames:
            raise ValueError(f"Missing reference frame for phase: {phase}")


def build_four_phase_contact_sheet(
    rendered_frames: Mapping[str, FrameInput],
    reference_frames: Mapping[str, FrameInput],
    output_path: Path | str,
    *,
    alpha: float = 0.45,
    tile_size: tuple[int, int] = (320, 240),
    landmark_check: Mapping[str, PhaseLandmarkFrame] | None = None,
    title: str = "Track C 4-Phase Reference Overlay",
) -> FourPhaseSheetReceipt:
    """Build a labeled 4-phase alpha-blended reference-overlay contact sheet PNG."""
    _validate_sheet_inputs(rendered_frames, reference_frames, alpha, tile_size)

    facing_verified = False
    if landmark_check is not None:
        check_golfer_facing_landmarks(landmark_check)
        facing_verified = True

    tile_w, tile_h = tile_size
    cell_h = tile_h + _HEADER_HEIGHT
    sheet_w = 2 * tile_w + 3 * _PADDING
    sheet_h = 2 * cell_h + 3 * _PADDING
    canvas = Image.new("RGB", (sheet_w, sheet_h), color=(14, 16, 20))

    phase_labels: dict[str, str] = {}
    for idx, phase in enumerate(FOUR_PHASE_KEYS):
        rendered_rgb = _load_rgb_image(rendered_frames[phase], tile_size)
        reference_rgb = _load_rgb_image(reference_frames[phase], tile_size)
        label = PHASE_DISPLAY_LABELS[phase]
        phase_labels[phase] = label
        tile = _render_labeled_tile(
            rendered_rgb, reference_rgb, alpha, label, tile_size
        )
        col = idx % 2
        row = idx // 2
        x_pos = _PADDING + col * (tile_w + _PADDING)
        y_pos = _PADDING + row * (cell_h + _PADDING)
        canvas.paste(tile, (x_pos, y_pos))

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "title": title,
        "phases": ",".join(FOUR_PHASE_KEYS),
        "alpha": f"{alpha:.4f}",
        "facing_verified": str(facing_verified).lower(),
    }
    png_info = PngInfo()
    for key, value in metadata.items():
        png_info.add_text(key, value)
    canvas.save(out_file, format="PNG", pnginfo=png_info)

    digest = hashlib.sha256(out_file.read_bytes()).hexdigest()
    logger.info("Wrote 4-phase contact sheet %s (sha256=%s)", out_file, digest[:12])
    return FourPhaseSheetReceipt(
        output_path=out_file,
        phases=FOUR_PHASE_KEYS,
        alpha=alpha,
        image_size=canvas.size,
        sha256=digest,
        facing_verified=facing_verified,
        phase_labels=phase_labels,
        metadata={**metadata, "sha256": digest},
    )
