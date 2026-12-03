"""Slice 4 parkland tree-lined fairway scene and showcase camera/HUD config (#15665).

Coordinate convention aligns with ``src/tools/golf_environment/shots.py`` and
``FlightSummary.trajectory_m``: tee at ``(0, 0, 0)``, ``+X`` downrange toward
the pin at ``(fairway_length_m, 0, 0)``, ``+Y`` left of the target line, and
``+Z`` up.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from typing import Any, Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from .camera_perspective import projection_from_viewer_perspective

METRES_PER_YARD: float = 0.9144
DEFAULT_YARDAGE_MARKERS: tuple[float, ...] = (100.0, 150.0, 200.0, 250.0)
SHOWCASE_PRESET_NAMES = ("behind_tee", "follow_flight", "green_approach")
_VALID_SIDES, _VALID_UNITS = ("left", "right"), ("m", "yd")
_VALID_ANCHORS = ("top_left", "top_right", "bottom_left", "bottom_right")
_UNIT_TOL = 1e-8
_CORRIDOR_POS = (
    "inner_lateral_m",
    "outer_lateral_m",
    "spacing_m",
    "tree_height_m",
    "canopy_radius_m",
)
_CFG_POS = (
    "fairway_length_m",
    "fairway_width_m",
    "rough_width_m",
    "green_radius_m",
    "corridor_depth_m",
    "tree_spacing_m",
)


def _require_finite(value: float, name: str, *, strict_pos: bool = True) -> float:
    """Validate that ``value`` is finite and positive (or non-negative)."""
    ok = isinstance(value, (int, float)) and math.isfinite(value)
    if not ok or (value <= 0.0 if strict_pos else value < 0.0):
        raise ValueError(f"{name} must be finite and positive/non-neg, got {value!r}")
    return float(value)


def _check_pos_attrs(obj: object, *names: str) -> None:
    """Validate that every named attribute on ``obj`` is finite and positive."""
    for name in names:
        _require_finite(getattr(obj, name), name)


def _require_vec3(
    value: Sequence[float] | NDArray[np.float64], name: str
) -> tuple[float, float, float]:
    """Validate a finite 3D vector and return it as a float 3-tuple."""
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-vector, got {value!r}")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _unit(vec: NDArray[np.floating[Any]], name: str) -> NDArray[np.float64]:
    """Return unit vector for ``vec``, raising ``ValueError`` if degenerate."""
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm < _UNIT_TOL:
        raise ValueError(f"{name} must have non-zero finite magnitude")
    return np.asarray(arr / norm, dtype=np.float64)


class TreePlacement(NamedTuple):
    """Single deterministic parkland tree placement in world coordinates."""

    x_m: float
    y_m: float
    z_m: float
    height_m: float
    canopy_radius_m: float
    side: Literal["left", "right"]


class YardageMarker(NamedTuple):
    """Fairway distance marker placed along the ``+X`` target centerline."""

    distance_label_value: float
    unit: Literal["m", "yd"]
    x_m: float
    y_m: float = 0.0


@dataclass(frozen=True)
class TreeCorridorSpec:
    """Bounds and spacing for one lateral parkland tree-line corridor."""

    side: Literal["left", "right"]
    inner_lateral_m: float
    outer_lateral_m: float
    start_x_m: float
    end_x_m: float
    spacing_m: float = 18.0
    tree_height_m: float = 14.0
    canopy_radius_m: float = 3.2

    def __post_init__(self) -> None:
        """Validate corridor side, lateral bounds, downrange extent, and tree sizing."""
        if self.side not in _VALID_SIDES:
            raise ValueError(f"side must be one of {_VALID_SIDES}")
        _check_pos_attrs(self, *_CORRIDOR_POS)
        if self.outer_lateral_m <= self.inner_lateral_m:
            raise ValueError("outer_lateral_m must exceed inner_lateral_m")
        if not (math.isfinite(self.start_x_m) and math.isfinite(self.end_x_m)):
            raise ValueError("start_x_m and end_x_m must be finite")
        if self.end_x_m <= self.start_x_m:
            raise ValueError("end_x_m must exceed start_x_m")


@dataclass(frozen=True)
class ParklandFairwayConfig:
    """Validated configuration for the default parkland tree-lined fairway."""

    fairway_length_m: float = 380.0
    fairway_width_m: float = 34.0
    rough_width_m: float = 96.0
    green_radius_m: float = 15.0
    tree_clearance_margin_m: float = 6.0
    corridor_depth_m: float = 20.0
    tree_spacing_m: float = 18.0
    marker_distances: tuple[float, ...] = DEFAULT_YARDAGE_MARKERS
    distance_unit: Literal["m", "yd"] = "m"
    tree_placements: tuple[TreePlacement, ...] = field(default_factory=tuple)
    left_corridor: TreeCorridorSpec | None = None
    right_corridor: TreeCorridorSpec | None = None

    def __post_init__(self) -> None:
        """Reject invalid dimensions, rough <= fairway, or invalid marker specs."""
        _check_pos_attrs(self, *_CFG_POS)
        if self.rough_width_m <= self.fairway_width_m:
            raise ValueError("rough_width_m must exceed fairway_width_m")
        _require_finite(self.tree_clearance_margin_m, "clearance", strict_pos=False)
        if self.distance_unit not in _VALID_UNITS:
            raise ValueError(f"distance_unit must be one of {_VALID_UNITS}")
        for d in self.marker_distances:
            _require_finite(d, "marker_distances")


@dataclass(frozen=True)
class ShowcaseCameraPreset:
    """Named showcase camera viewpoint in world golf coordinates."""

    name: str
    label: str
    position_m: tuple[float, float, float]
    target_m: tuple[float, float, float]
    up_vector: tuple[float, float, float] = (0.0, 0.0, 1.0)
    fov_vertical_deg: float = 40.0
    aspect_ratio: float = 16.0 / 9.0

    def __post_init__(self) -> None:
        """Validate camera vectors, non-zero viewing axis, FOV, and aspect ratio."""
        if not self.name or not self.label:
            raise ValueError("name and label must be non-empty")
        pos = np.asarray(_require_vec3(self.position_m, "position_m"))
        tgt = np.asarray(_require_vec3(self.target_m, "target_m"))
        up = _unit(np.asarray(_require_vec3(self.up_vector, "up_vector")), "up")
        _unit(np.cross(_unit(tgt - pos, "view direction"), up), "camera right axis")
        fov = self.fov_vertical_deg
        if not (math.isfinite(fov) and 0.0 < fov < 180.0):
            raise ValueError("fov_vertical_deg must lie strictly inside (0, 180)")
        _require_finite(self.aspect_ratio, "aspect_ratio")


@dataclass(frozen=True)
class HudShowcaseLayout:
    """Showcase HUD safe-zone and flight readout panel layout configuration."""

    viewport_size_px: tuple[int, int] = (1280, 720)
    edge_margin_px: int = 16
    panel_gap_px: int = 8
    safe_margin_fraction: float = 0.08
    hud_anchor: Literal["top_left", "top_right", "bottom_left", "bottom_right"] = (
        "bottom_left"
    )
    show_carry_banner: bool = True
    show_apex_badge: bool = True
    show_landing_marker: bool = True

    def __post_init__(self) -> None:
        """Validate viewport dimensions, pixel margins, and safe-zone fraction."""
        w, h = self.viewport_size_px
        if w <= 0 or h <= 0 or self.edge_margin_px < 0 or self.panel_gap_px < 0:
            raise ValueError("viewport_size_px must be > 0 and margins >= 0")
        m = self.safe_margin_fraction
        if not (math.isfinite(m) and 0.0 <= m < 0.45):
            raise ValueError("safe_margin_fraction must lie in [0.0, 0.45)")
        if self.hud_anchor not in _VALID_ANCHORS:
            raise ValueError(f"hud_anchor must be one of {_VALID_ANCHORS}")


@dataclass(frozen=True)
class ParklandSceneGeometry:
    """Deterministic parkland fairway geometry, camera presets, HUD, and SHA-256."""

    config: ParklandFairwayConfig
    tee_position_m: tuple[float, float, float]
    pin_position_m: tuple[float, float, float]
    fairway_bounds_m: tuple[float, float, float, float]
    rough_bounds_m: tuple[float, float, float, float]
    left_corridor: TreeCorridorSpec
    right_corridor: TreeCorridorSpec
    trees: tuple[TreePlacement, ...]
    yardage_markers: tuple[YardageMarker, ...]
    camera_presets: tuple[ShowcaseCameraPreset, ...]
    hud_layout: HudShowcaseLayout
    scene_sha256: str


def default_showcase_presets(
    config: ParklandFairwayConfig | None = None,
) -> dict[str, ShowcaseCameraPreset]:
    """Return the default ``behind_tee``, ``follow_flight``, and ``green_approach`` presets."""
    ln = (config or ParklandFairwayConfig()).fairway_length_m
    p = ShowcaseCameraPreset
    t_tee, t_flt = (min(160.0, ln * 0.55), 0.0, 8.0), (min(140.0, ln * 0.45), 0.0, 12.0)
    p_app = (max(20.0, ln - 75.0), -28.0, 18.0)
    return {
        "behind_tee": p("behind_tee", "Behind Tee", (-12.0, 0.0, 2.4), t_tee),
        "follow_flight": p(
            "follow_flight", "Follow Flight", (-18.0, -24.0, 14.0), t_flt
        ),
        "green_approach": p("green_approach", "Green Approach", p_app, (ln, 0.0, 1.0)),
    }


def fit_camera_to_flight_arc(
    preset: ShowcaseCameraPreset,
    trajectory_m: NDArray[np.float64] | Sequence[Sequence[float]],
    *,
    image_size: tuple[int, int] = (1280, 720),
    margin_fraction: float = 0.10,
) -> ShowcaseCameraPreset:
    """Adjust ``preset`` target and distance so every trajectory point fits inside bounds."""
    pts = np.asarray(trajectory_m, dtype=float)
    bad = pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] != 3
    if bad or not np.all(np.isfinite(pts)):
        raise ValueError("trajectory_m must be a finite (N>=2, 3) array")
    w, h = image_size
    m_ok = math.isfinite(margin_fraction) and 0.0 <= margin_fraction < 0.45
    if w <= 0 or h <= 0 or not m_ok:
        raise ValueError("image_size must be > 0 and margin_fraction in [0.0, 0.45)")

    target = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    fwd = _unit(np.asarray(preset.target_m) - np.asarray(preset.position_m), "view")
    right = _unit(np.cross(fwd, np.asarray(preset.up_vector)), "camera_right")
    cam_up = _unit(np.cross(right, fwd), "camera_up")

    rel, p_fwd = pts - target, (pts - target) @ fwd
    tan_v = math.tan(math.radians(preset.fov_vertical_deg) / 2.0)
    tan_h, bound = tan_v * (w / h), 1.0 - 2.0 * margin_fraction
    d_h = float(np.max(np.abs(rel @ right) / (bound * tan_h) - p_fwd))
    d_v = float(np.max(np.abs(rel @ cam_up) / (bound * tan_v) - p_fwd))
    pos = target - max(1.0, d_h, d_v, float(np.max(0.1 - p_fwd))) * 1.01 * fwd
    up, fov = preset.up_vector, preset.fov_vertical_deg
    projection_from_viewer_perspective(pos, target, up, image_size, fov).project(pts)
    pos_t = (float(pos[0]), float(pos[1]), float(pos[2]))
    tgt_t = (float(target[0]), float(target[1]), float(target[2]))
    return replace(preset, position_m=pos_t, target_m=tgt_t, aspect_ratio=w / h)


def _resolve_corridor(
    spec: TreeCorridorSpec | None,
    side: Literal["left", "right"],
    cfg: ParklandFairwayConfig,
    clearance_half: float,
) -> TreeCorridorSpec:
    """Resolve default or custom corridor and enforce fairway clearance."""
    end_x = cfg.fairway_length_m + cfg.green_radius_m
    outer = clearance_half + cfg.corridor_depth_m
    c = spec or TreeCorridorSpec(
        side, clearance_half, outer, 15.0, end_x, cfg.tree_spacing_m
    )
    if c.side != side or c.inner_lateral_m < clearance_half:
        raise ValueError(f"{side} corridor ({c.side}) violates clearance")
    return c


def _populate_corridor_trees(c: TreeCorridorSpec) -> list[TreePlacement]:
    """Generate deterministic non-overlapping tree placements for one corridor."""
    sign = 1.0 if c.side == "left" else -1.0
    band = c.outer_lateral_m - c.inner_lateral_m
    usable = max(0.0, band - 2.0 * c.canopy_radius_m)
    n = int(math.floor((c.end_x_m - c.start_x_m) / c.spacing_m)) + 1
    out: list[TreePlacement] = []
    for i in range(n):
        off = c.canopy_radius_m + ((i % 3) / 2.0) * usable if usable > 0 else 0.5 * band
        x = round(c.start_x_m + i * c.spacing_m, 4)
        y = round(sign * (c.inner_lateral_m + off), 4)
        h = round(c.tree_height_m * (0.85 + 0.1 * (i % 4)), 4)
        out.append(TreePlacement(x, y, 0.0, h, c.canopy_radius_m, c.side))
    return out


def _validate_trees(
    trees: Sequence[TreePlacement], clearance_half: float
) -> tuple[TreePlacement, ...]:
    """Validate explicit tree placements stay finite and outside fairway clearance."""
    for t in trees:
        _require_vec3((t.x_m, t.y_m, t.z_m), "tree_position_m")
        _require_finite(t.height_m, "height_m")
        _require_finite(t.canopy_radius_m, "canopy_radius_m")
        if abs(t.y_m) < clearance_half:
            raise ValueError(f"Tree y={t.y_m} intrudes into corridor clearance")
    return tuple(trees)


def _scene_digest(
    cfg: ParklandFairwayConfig,
    trees: Sequence[TreePlacement],
    markers: Sequence[YardageMarker],
) -> str:
    """Compute deterministic SHA-256 digest over canonical scene geometry."""
    d1 = (cfg.fairway_length_m, cfg.fairway_width_m, cfg.rough_width_m)
    d2 = (cfg.green_radius_m, cfg.tree_clearance_margin_m, cfg.distance_unit)
    data = {"dims": d1 + d2, "trees": list(trees), "markers": list(markers)}
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_parkland_fairway_scene(
    config: ParklandFairwayConfig | None = None,
    hud_layout: HudShowcaseLayout | None = None,
) -> ParklandSceneGeometry:
    """Build deterministic parkland tree-lined fairway geometry, cameras, and HUD."""
    cfg, hud = config or ParklandFairwayConfig(), hud_layout or HudShowcaseLayout()
    half_fw, half_rough = cfg.fairway_width_m / 2.0, cfg.rough_width_m / 2.0
    clearance = half_fw + cfg.tree_clearance_margin_m
    left = _resolve_corridor(cfg.left_corridor, "left", cfg, clearance)
    right = _resolve_corridor(cfg.right_corridor, "right", cfg, clearance)
    if cfg.tree_placements:
        trees = _validate_trees(cfg.tree_placements, clearance)
    else:
        trees = tuple(_populate_corridor_trees(left) + _populate_corridor_trees(right))
    scale = METRES_PER_YARD if cfg.distance_unit == "yd" else 1.0
    markers = tuple(
        YardageMarker(float(d), cfg.distance_unit, float(d) * scale)
        for d in cfg.marker_distances
        if 0.0 < float(d) * scale < cfg.fairway_length_m
    )
    tee, pin = (0.0, 0.0, 0.0), (cfg.fairway_length_m, 0.0, 0.0)
    fw = (0.0, cfg.fairway_length_m, -half_fw, half_fw)
    rough = (
        -20.0,
        cfg.fairway_length_m + cfg.green_radius_m + 20.0,
        -half_rough,
        half_rough,
    )
    presets = tuple(default_showcase_presets(cfg).values())
    digest = _scene_digest(cfg, trees, markers)
    return ParklandSceneGeometry(
        cfg, tee, pin, fw, rough, left, right, trees, markers, presets, hud, digest
    )
