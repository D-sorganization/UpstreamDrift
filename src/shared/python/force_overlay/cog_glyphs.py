"""CoG marker and gravity-arrow glyphs with display modes and club toggle (#15776 WP-4).

Geometry-layer companion to :mod:`force_overlay.glyphs` (ADR-0052). A renderer
receives one :class:`CogGlyphSet` per frame:

- :class:`CogMarkerGlyph` is the classic engineering CoG symbol: a
  camera-facing, constant-screen-size circle with a cross and four alternating
  shaded quadrants plus a thin halo. ``depth_test`` is ``False`` so it stays
  visible through the body mesh.
- The gravity arrow is an ordinary :class:`ArrowGlyph` of kind ``GRAVITY``
  built by the same force-arrow builder as the GRF arrows, so ``m g`` is drawn
  on the identical metres-per-newton scale (``style.force_scale_for``).

Calculation reference (world ``Z``-up, SI): with inclusion ``golfer+club``,
``cog = (m_g c_g + m_c c_c) / (m_g + m_c)`` and ``mass_total = m_g + m_c``;
with ``golfer-only``, ``cog = c_g`` and ``mass_total = m_g``. The gravity
force is ``(0, 0, -mass_total * g)`` applied at ``cog``. Display mode
``off | symbol | arrow | both`` selects which glyphs are emitted; the CoG,
total mass and club mass are reported in every mode so the HUD stays in sync.
Every guard is an explicit ``raise`` and survives ``python -O``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.force_overlay.contracts import (
    OverlayWrench,
    WrenchKind,
    validate_vec3,
)
from src.shared.python.force_overlay.glyphs import (
    ArrowGlyph,
    ForceGlyphStyle,
    _build_force_arrow,
)

Rgba = tuple[float, float, float, float]
Vec3 = tuple[float, float, float]

GRAVITY_LABEL = "gravity:cog"
GRAVITY_SOURCE = "analytic:mass_total_times_g"


class CogDisplayMode(str, Enum):
    """Which CoG glyphs a renderer draws."""

    OFF = "off"
    SYMBOL = "symbol"
    ARROW = "arrow"
    BOTH = "both"


class CogMassInclusion(str, Enum):
    """Which bodies the CoG and total mass include."""

    GOLFER_ONLY = "golfer-only"
    GOLFER_PLUS_CLUB = "golfer+club"


def _real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive(value: object, name: str) -> float:
    number = _real(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return number


def _non_negative(value: object, name: str) -> float:
    number = _real(value, name)
    if number < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return number


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {value!r}")
    return value


def _vec3(value: object, name: str) -> Vec3:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of 3 numbers, got {value!r}")
    for index, item in enumerate(value):
        _real(item, f"{name}[{index}]")
    return validate_vec3(value, name)


def _rgba(value: object, name: str) -> Rgba:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of 4 channels")
    channels = tuple(_real(c, name) for c in value)
    if len(channels) != 4 or not all(0.0 <= c <= 1.0 for c in channels):
        raise ValueError(f"{name} must be 4 channels in [0, 1], got {value!r}")
    return (channels[0], channels[1], channels[2], channels[3])


@dataclass(frozen=True)
class CogGlyphSettings:
    """Display mode, mass inclusion and marker styling (all configurable)."""

    mode: CogDisplayMode = CogDisplayMode.SYMBOL
    inclusion: CogMassInclusion = CogMassInclusion.GOLFER_ONLY
    marker_screen_radius_px: float = 12.0
    halo_width_px: float = 2.0
    #: Two alternating quadrant colours (dark, light), repeated around the circle.
    quadrant_rgba: tuple[Rgba, Rgba] = ((0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0, 1.0))
    halo_rgba: Rgba = (1.0, 1.0, 1.0, 0.85)
    gravity_m_s2: float = float(GRAVITY_M_S2)

    def __post_init__(self) -> None:
        """Reject settings no renderer could honour."""
        if not isinstance(self.mode, CogDisplayMode):
            raise TypeError(f"mode must be a CogDisplayMode, got {self.mode!r}")
        if not isinstance(self.inclusion, CogMassInclusion):
            raise TypeError(
                f"inclusion must be a CogMassInclusion, got {self.inclusion!r}"
            )
        _positive(self.marker_screen_radius_px, "marker_screen_radius_px")
        _non_negative(self.halo_width_px, "halo_width_px")
        _positive(self.gravity_m_s2, "gravity_m_s2")
        if len(self.quadrant_rgba) != 2:
            raise ValueError("quadrant_rgba must hold exactly two colours")
        dark, light = (_rgba(c, "quadrant_rgba") for c in self.quadrant_rgba)
        if dark == light:
            raise ValueError("quadrant_rgba colours must differ to alternate")
        _rgba(self.halo_rgba, "halo_rgba")


@dataclass(frozen=True)
class CogMarkerGlyph:
    """Renderer-neutral classic quadrant CoG symbol at a world point."""

    center_m: Vec3
    screen_radius_px: float
    halo_width_px: float
    quadrant_rgba: tuple[Rgba, Rgba, Rgba, Rgba]
    halo_rgba: Rgba
    camera_facing: bool = True
    depth_test: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON form."""
        return {
            "center_m": list(self.center_m),
            "screen_radius_px": self.screen_radius_px,
            "halo_width_px": self.halo_width_px,
            "quadrant_rgba": [list(c) for c in self.quadrant_rgba],
            "halo_rgba": list(self.halo_rgba),
            "camera_facing": self.camera_facing,
            "depth_test": self.depth_test,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CogMarkerGlyph:
        """Rebuild from the JSON form, validating every field."""
        quads = tuple(_rgba(c, "quadrant_rgba") for c in data["quadrant_rgba"])
        if len(quads) != 4:
            raise ValueError("quadrant_rgba must hold four quadrants")
        return cls(
            center_m=_vec3(data["center_m"], "center_m"),
            screen_radius_px=_positive(data["screen_radius_px"], "screen_radius_px"),
            halo_width_px=_non_negative(data["halo_width_px"], "halo_width_px"),
            quadrant_rgba=(quads[0], quads[1], quads[2], quads[3]),
            halo_rgba=_rgba(data["halo_rgba"], "halo_rgba"),
            camera_facing=_flag(data["camera_facing"], "camera_facing"),
            depth_test=_flag(data["depth_test"], "depth_test"),
        )


@dataclass(frozen=True)
class CogGlyphSet:
    """One frame of CoG glyphs plus the HUD values they were built from."""

    mode: CogDisplayMode
    inclusion: CogMassInclusion
    cog_m: Vec3
    mass_total_kg: float
    club_mass_kg: float | None
    force_scale_m_per_n: float
    marker: CogMarkerGlyph | None
    gravity_arrow: ArrowGlyph | None

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON form."""
        return {
            "mode": self.mode.value,
            "inclusion": self.inclusion.value,
            "cog_m": list(self.cog_m),
            "mass_total_kg": self.mass_total_kg,
            "club_mass_kg": self.club_mass_kg,
            "force_scale_m_per_n": self.force_scale_m_per_n,
            "marker": None if self.marker is None else self.marker.to_dict(),
            "gravity_arrow": (
                None if self.gravity_arrow is None else self.gravity_arrow.to_dict()
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CogGlyphSet:
        """Rebuild from the JSON form, validating every field."""
        club = data["club_mass_kg"]
        marker, arrow = data["marker"], data["gravity_arrow"]
        return cls(
            mode=CogDisplayMode(data["mode"]),
            inclusion=CogMassInclusion(data["inclusion"]),
            cog_m=_vec3(data["cog_m"], "cog_m"),
            mass_total_kg=_positive(data["mass_total_kg"], "mass_total_kg"),
            club_mass_kg=None if club is None else _positive(club, "club_mass_kg"),
            force_scale_m_per_n=_positive(
                data["force_scale_m_per_n"], "force_scale_m_per_n"
            ),
            marker=None if marker is None else CogMarkerGlyph.from_dict(marker),
            gravity_arrow=None if arrow is None else ArrowGlyph.from_dict(arrow),
        )


def _combined_cog(
    golfer_com: Vec3,
    golfer_mass: float,
    club_com_m: object,
    club_mass_kg: object,
    inclusion: CogMassInclusion,
) -> tuple[Vec3, float, float | None]:
    if inclusion is CogMassInclusion.GOLFER_ONLY:
        return golfer_com, golfer_mass, None
    if club_com_m is None or club_mass_kg is None:
        raise ValueError("golfer+club inclusion needs club_com_m and club_mass_kg")
    club_com = _vec3(club_com_m, "club_com_m")
    club_mass = _positive(club_mass_kg, "club_mass_kg")
    total = golfer_mass + club_mass
    cog = tuple(
        (golfer_mass * g + club_mass * c) / total
        for g, c in zip(golfer_com, club_com, strict=True)
    )
    return (cog[0], cog[1], cog[2]), total, club_mass


def build_cog_glyphs(
    *,
    golfer_com_m: Sequence[float],
    golfer_mass_kg: float,
    club_com_m: Sequence[float] | None = None,
    club_mass_kg: float | None = None,
    settings: CogGlyphSettings | None = None,
    style: ForceGlyphStyle | None = None,
) -> CogGlyphSet:
    """Build the frame's CoG glyphs.

    Preconditions: finite world-frame CoM 3-vectors and masses > 0; club inputs
    are required for ``golfer+club`` and validated whenever given.
    Postcondition: the marker and gravity arrow (when emitted) sit at
    ``cog_m``, and the arrow magnitude is ``mass_total_kg * gravity_m_s2``.
    """
    cfg = CogGlyphSettings() if settings is None else settings
    if not isinstance(cfg, CogGlyphSettings):
        raise TypeError("settings must be a CogGlyphSettings")
    glyph_style = ForceGlyphStyle() if style is None else style
    if not isinstance(glyph_style, ForceGlyphStyle):
        raise TypeError("style must be a ForceGlyphStyle")
    golfer_com = _vec3(golfer_com_m, "golfer_com_m")
    golfer_mass = _positive(golfer_mass_kg, "golfer_mass_kg")
    if club_mass_kg is not None:
        _positive(club_mass_kg, "club_mass_kg")
    if club_com_m is not None:
        _vec3(club_com_m, "club_com_m")
    cog, total, club = _combined_cog(
        golfer_com, golfer_mass, club_com_m, club_mass_kg, cfg.inclusion
    )
    marker = None
    if cfg.mode in (CogDisplayMode.SYMBOL, CogDisplayMode.BOTH):
        dark, light = cfg.quadrant_rgba
        marker = CogMarkerGlyph(
            center_m=cog,
            screen_radius_px=float(cfg.marker_screen_radius_px),
            halo_width_px=float(cfg.halo_width_px),
            quadrant_rgba=(dark, light, dark, light),
            halo_rgba=cfg.halo_rgba,
        )
    arrow = None
    if cfg.mode in (CogDisplayMode.ARROW, CogDisplayMode.BOTH):
        weight = OverlayWrench(
            kind=WrenchKind.GRAVITY,
            label=GRAVITY_LABEL,
            body="golfer",
            point_m=cog,
            force_n=(0.0, 0.0, -total * cfg.gravity_m_s2),
            source=GRAVITY_SOURCE,
        )
        color = glyph_style.palette.get(WrenchKind.GRAVITY.value, "#888888")
        arrow = _build_force_arrow(weight, glyph_style, color)
    return CogGlyphSet(
        mode=cfg.mode,
        inclusion=cfg.inclusion,
        cog_m=cog,
        mass_total_kg=total,
        club_mass_kg=club,
        force_scale_m_per_n=glyph_style.force_scale_for(WrenchKind.GRAVITY),
        marker=marker,
        gravity_arrow=arrow,
    )
