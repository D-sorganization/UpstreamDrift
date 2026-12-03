"""Versioned render-rig schema and calibrated lighting qualification (#15448).

Provides fail-closed validation for camera depth bounds, light-role ratios,
shadow resolution, units, provenance, and reference-calibrated luminance and
contrast qualification floors (follow-up to #15383 / #15392).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.engines.physics_engines.mujoco.python.scene_lighting import (
    Light,
    SceneLighting,
    load_scene_lighting,
)

SCHEMA_VERSION = "render-rig-v1"
SETTINGS_PATH = Path(__file__).with_name("render_rig_settings.json")
EXPECTED_UNITS: dict[str, str] = {
    "length": "m",
    "angle": "deg",
    "shadowsize": "texels",
    "color": "linear_rgb_0_1",
    "luminance": "srgb_luma_0_255",
}
_REC709_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
#: studio light roles the rig's key/fill and key/rim ratio bounds depend on
_STUDIO_ROLES = ("key", "fill", "rim")


def _require_pos(value: float, label: str) -> None:
    """Raise ValueError unless ``value`` is finite and strictly positive."""
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{label} must be finite and positive, got {value}")


def _require_share(value: float, label: str, *, allow_zero: bool = True) -> None:
    """Raise ValueError unless ``value`` is finite and within [0, 1] or (0, 1]."""
    ok = (value >= 0.0 if allow_zero else value > 0.0) and value <= 1.0
    if not (math.isfinite(value) and ok):
        raise ValueError(f"{label} must be in [0, 1], got {value}")


def _require_bounded(val: float, low: float, high: float, label: str) -> None:
    """Raise ValueError unless ``0 < low <= val <= high`` with finite bounds."""
    ok = math.isfinite(low) and math.isfinite(high) and math.isfinite(val)
    if not (ok and 0.0 < low <= val <= high):
        raise ValueError(f"{label} {val} outside [{low}, {high}]")


def _rgb_luma(rgb: tuple[float, float, float]) -> float:
    """Compute Rec.709 linear luminance from an RGB triplet."""
    return float(np.dot(_REC709_WEIGHTS, rgb))


@dataclass(frozen=True)
class ProvenanceSpec:
    """Provenance metadata identifying calibration source and reference fixture."""

    source: str
    calibrated_on: str
    reference_fixture_id: str
    notes: str

    def __post_init__(self) -> None:
        """Validate non-empty provenance metadata fields."""
        for attr in ("source", "calibrated_on", "reference_fixture_id", "notes"):
            if not str(getattr(self, attr)).strip():
                raise ValueError(f"provenance.{attr} must be non-empty")


@dataclass(frozen=True)
class CameraRigBounds:
    """Locked depth planes and field-of-view / distance bounds for EGL masks."""

    znear_m: float
    zfar_m: float
    max_depth_ratio: float
    fovy_deg: float
    min_fovy_deg: float
    max_fovy_deg: float
    min_distance_m: float
    max_distance_m: float
    default_distance_m: float

    def __post_init__(self) -> None:
        """Validate positive depth planes, depth ratio, fovy, and distance bounds."""
        _require_pos(self.znear_m, "znear_m")
        _require_pos(self.zfar_m, "zfar_m")
        _require_pos(self.max_depth_ratio, "max_depth_ratio")
        if self.zfar_m <= self.znear_m:
            raise ValueError(f"zfar_m ({self.zfar_m}) <= znear_m ({self.znear_m})")
        ratio = self.zfar_m / self.znear_m
        if ratio > self.max_depth_ratio:
            raise ValueError(f"depth ratio {ratio:.1f} > {self.max_depth_ratio}")
        _require_bounded(
            self.fovy_deg, self.min_fovy_deg, self.max_fovy_deg, "fovy_deg"
        )
        if self.max_fovy_deg >= 180.0:
            raise ValueError("max_fovy_deg must be < 180")
        d_min, d_max = self.min_distance_m, self.max_distance_m
        _require_bounded(self.default_distance_m, d_min, d_max, "distance_m")


@dataclass(frozen=True)
class LightRoleRatios:
    """Calibrated key-to-fill and key-to-rim ratios with allowed bounds."""

    key_to_fill_ratio: float
    key_to_rim_ratio: float
    min_key_to_fill_ratio: float
    max_key_to_fill_ratio: float
    min_key_to_rim_ratio: float
    max_key_to_rim_ratio: float

    def __post_init__(self) -> None:
        """Validate key/fill and key/rim ratios against configured bounds."""
        for role in ("fill", "rim"):
            name = f"key_to_{role}_ratio"
            low, high = getattr(self, f"min_{name}"), getattr(self, f"max_{name}")
            _require_bounded(getattr(self, name), low, high, name)


@dataclass(frozen=True)
class ShadowRigSpec:
    """Shadow-map texel resolution, extent coverage, and PCF sampling spec."""

    shadowsize_texels: int
    shadowclip_extents: float
    extent_m: float
    offsamples: int

    def __post_init__(self) -> None:
        """Validate power-of-two shadowsize and non-negative sampling parameters."""
        sz, off = self.shadowsize_texels, self.offsamples
        if isinstance(sz, bool) or not isinstance(sz, int) or sz <= 0 or sz & (sz - 1):
            raise ValueError(f"shadowsize_texels must be power of two, got {sz}")
        _require_pos(self.shadowclip_extents, "shadowclip_extents")
        _require_pos(self.extent_m, "extent_m")
        if isinstance(off, bool) or not isinstance(off, int) or off < 0:
            raise ValueError(f"offsamples must be >= 0 int, got {off}")


@dataclass(frozen=True)
class ReferenceCalibrationFixture:
    """Reference fixture luminance and contrast constants for calibrated floors."""

    reference_white_luma: float
    reference_mid_gray_luma: float
    reference_skin_target_luma: float
    reference_contrast_spread: float
    min_skin_luma_fraction_of_reference: float
    min_contrast_fraction_of_reference: float
    max_clipped_share: float
    clip_threshold_luma: float

    def __post_init__(self) -> None:
        """Validate reference luminance anchors and fractional qualification floors."""
        mid, skin = self.reference_mid_gray_luma, self.reference_skin_target_luma
        white, clip = self.reference_white_luma, self.clip_threshold_luma
        _require_bounded(mid, 1.0, 255.0, "reference_mid_gray_luma")
        _require_bounded(skin, 1.0, 255.0, "reference_skin_target_luma")
        _require_bounded(white, skin, 255.0, "reference_white_luma")
        _require_bounded(clip, white, 255.0, "clip_threshold_luma")
        _require_pos(self.reference_contrast_spread, "reference_contrast_spread")
        f_luma = self.min_skin_luma_fraction_of_reference
        f_ctr = self.min_contrast_fraction_of_reference
        _require_share(f_luma, "min_skin_luma_fraction_of_reference", allow_zero=False)
        _require_share(f_ctr, "min_contrast_fraction_of_reference", allow_zero=False)
        _require_share(self.max_clipped_share, "max_clipped_share")


@dataclass(frozen=True)
class RenderRigSettings:
    """Versioned, unit-explicit render-rig and calibration contract."""

    schema_version: str
    provenance: ProvenanceSpec
    units: Mapping[str, str]
    camera: CameraRigBounds
    lighting_ratios: LightRoleRatios
    shadow: ShadowRigSpec
    reference_calibration: ReferenceCalibrationFixture

    def __post_init__(self) -> None:
        """Validate schema version and canonical unit declarations."""
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {SCHEMA_VERSION!r}")
        if dict(self.units) != EXPECTED_UNITS:
            raise ValueError(f"units mismatch: {dict(self.units)!r}")


@dataclass(frozen=True)
class LightingQualificationVerdict:
    """Outcome of calibrated luminance, contrast, and clipping qualification."""

    passed: bool
    clipped_share: float
    mean_skin_luma: float
    contrast_spread: float
    calibrated_min_luma: float
    calibrated_min_contrast: float
    max_clipped_share: float
    reasons: tuple[str, ...] = field(default_factory=tuple)


def load_render_rig_settings(path: Path | None = None) -> RenderRigSettings:
    """Read and validate a versioned render-rig settings JSON file."""
    target = path or SETTINGS_PATH
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        cal = ReferenceCalibrationFixture(**raw["reference_calibration"])
        return RenderRigSettings(
            schema_version=str(raw["schema_version"]),
            provenance=ProvenanceSpec(**raw["provenance"]),
            units={str(k): str(v) for k, v in raw["units"].items()},
            camera=CameraRigBounds(**raw["camera"]),
            lighting_ratios=LightRoleRatios(**raw["lighting_ratios"]),
            shadow=ShadowRigSpec(**raw["shadow"]),
            reference_calibration=cal,
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"render rig settings incomplete: {exc}") from exc


def _role_ratio(lights: tuple[Light, ...], role: str, fallback: float) -> float:
    """Compute key-to-``role`` diffuse luminance ratio, or return ``fallback``."""
    by_name = {light.name: light for light in lights}
    key, other = by_name.get("key"), by_name.get(role)
    if key is None or other is None:
        return fallback
    other_luma = _rgb_luma(other.diffuse)
    _require_pos(other_luma, f"{role} diffuse luma")
    return _rgb_luma(key.diffuse) / other_luma


def from_scene_lighting(
    scene_lighting: SceneLighting,
    base: RenderRigSettings | None = None,
) -> RenderRigSettings:
    """Bridge ``SceneLighting`` into a validated ``RenderRigSettings`` instance."""
    tpl = base or load_render_rig_settings()
    sl = scene_lighting
    ratios, acc, ref = tpl.lighting_ratios, sl.acceptance, tpl.reference_calibration
    max_clip = float(acc.get("max_clipped_share", ref.max_clipped_share))
    clip_thr = float(acc.get("clip_level", ref.clip_threshold_luma))
    return replace(
        tpl,
        camera=replace(tpl.camera, znear_m=sl.znear, zfar_m=sl.zfar),
        lighting_ratios=replace(
            ratios,
            key_to_fill_ratio=_role_ratio(sl.studio, "fill", ratios.key_to_fill_ratio),
            key_to_rim_ratio=_role_ratio(sl.studio, "rim", ratios.key_to_rim_ratio),
        ),
        shadow=replace(
            tpl.shadow,
            shadowsize_texels=sl.shadowsize,
            shadowclip_extents=sl.shadowclip,
            offsamples=sl.offsamples,
        ),
        reference_calibration=replace(
            ref, max_clipped_share=max_clip, clip_threshold_luma=clip_thr
        ),
    )


def _locked_pairs(
    lit: SceneLighting, tpl: RenderRigSettings
) -> tuple[tuple[str, float, float], ...]:
    """Pair each scene value the rig locks with the rig's own value."""
    cam, shadow = tpl.camera, tpl.shadow
    return (
        ("znear", lit.znear, cam.znear_m),
        ("zfar", lit.zfar, cam.zfar_m),
        ("shadowclip", lit.shadowclip, shadow.shadowclip_extents),
        ("shadowsize", lit.shadowsize, shadow.shadowsize_texels),
        ("offsamples", lit.offsamples, shadow.offsamples),
    )


def load_qualified_scene_lighting(
    path: Path | None = None, rig: RenderRigSettings | None = None
) -> SceneLighting:
    """Load scene lighting only if it agrees with the versioned render rig.

    Preconditions: the scene's depth planes and shadow map equal the rig's
    locked values, the studio rig has key, fill and rim lights (``from_scene_lighting``
    would otherwise substitute the in-bounds template ratio), their key ratios
    lie inside the rig bounds and
    every acceptance view distance lies inside the rig's camera distance bounds.
    Postcondition: returns the same ``SceneLighting`` as ``load_scene_lighting``.
    Raises ``ValueError`` naming the first drifted setting otherwise.
    """
    lit = load_scene_lighting(path)
    tpl = rig or load_render_rig_settings()
    for name, scene_value, locked in _locked_pairs(lit, tpl):
        if not math.isclose(scene_value, locked, rel_tol=1e-9, abs_tol=0.0):
            raise ValueError(f"scene {name} {scene_value} != render rig {locked}")
    studio_roles = {light.name for light in lit.studio}
    for role in _STUDIO_ROLES:
        if role not in studio_roles:
            ratio = "key ratios" if role == "key" else f"key_to_{role}_ratio"
            raise ValueError(f"studio rig has no {role} light; {ratio} unverifiable")
    from_scene_lighting(lit, tpl)
    d_min, d_max = tpl.camera.min_distance_m, tpl.camera.max_distance_m
    for view in lit.acceptance.get("views_azimuth_elevation_distance", ()):
        _require_bounded(float(view[2]), d_min, d_max, "acceptance view distance")
    return lit


def qualify_rendered_frame(
    rgb_image: NDArray[np.uint8],
    skin_mask: NDArray[np.bool_],
    settings: RenderRigSettings,
) -> LightingQualificationVerdict:
    """Qualify rendered skin pixels against reference-calibrated luminance and contrast."""
    rgb, mask = np.asarray(rgb_image), np.asarray(skin_mask, dtype=bool)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"rgb_image must be (H, W, 3) RGB, got shape {rgb.shape}")
    if mask.shape != rgb.shape[:2]:
        raise ValueError(f"skin_mask shape {mask.shape} != image shape {rgb.shape[:2]}")
    if not np.any(mask):
        raise ValueError("skin_mask must select at least one skin pixel")

    skin = rgb[mask].astype(np.float64)
    luma = skin @ _REC709_WEIGHTS
    ref = settings.reference_calibration
    clipped = float(np.mean(skin.max(axis=1) >= ref.clip_threshold_luma))
    mean_luma = float(np.mean(luma))
    spread = float(np.percentile(luma, 95) - np.percentile(luma, 5))
    min_luma = ref.reference_skin_target_luma * ref.min_skin_luma_fraction_of_reference
    min_ctr = ref.reference_contrast_spread * ref.min_contrast_fraction_of_reference
    reasons = tuple(
        msg
        for cond, msg in (
            (clipped > ref.max_clipped_share, f"clipped_share {clipped:.4f} > max"),
            (mean_luma < min_luma, f"mean_skin_luma {mean_luma:.2f} < {min_luma:.2f}"),
            (spread < min_ctr, f"contrast_spread {spread:.2f} < {min_ctr:.2f}"),
        )
        if cond
    )
    return LightingQualificationVerdict(
        passed=not reasons,
        clipped_share=clipped,
        mean_skin_luma=mean_luma,
        contrast_spread=spread,
        calibrated_min_luma=min_luma,
        calibrated_min_contrast=min_ctr,
        max_clipped_share=ref.max_clipped_share,
        reasons=reasons,
    )
