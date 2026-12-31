"""Before and after cases of the trail hand's stills, and their measures (#15278).

The owner asked for the trail thumb on the target side of the shaft and the
trail hand closed on the grip. This module poses the pair as it was before that
work and as it ships, measures both from the posed hands, and gives the golf
cameras in the pair's grip frame: ``z`` along the shaft from butt to head,
``+x`` the top of the grip and ``+y`` away from the target. Settings:
``scripts/config/trail_hand_stills.json``. Appearance only.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.golf_view_presets.presets import get_view_preset
from src.shared.python.grip_spec.types import GripSpec
from src.shared.python.model_appearance.hand_backends.qa import (
    hand_pair_penetration_m,
    load_hand_visual_quality,
    open_space_gaps_m,
    thumb_azimuth_deg,
)
from src.shared.python.model_appearance.hand_backends.skinned_pair import (
    build_grip_hands,
)
from src.shared.python.model_appearance.hand_backends.skinned_settings import (
    load_settings_mapping,
    settings_from_mapping,
)
from src.shared.python.model_appearance.hand_backends.types import HandVisualResult
from src.shared.python.model_appearance.skinned_club_hands import owner_grip_spec

SETTINGS_PATH = (
    Path(__file__).resolve().parents[5]
    / "scripts"
    / "config"
    / "trail_hand_stills.json"
)
CASES = ("before", "after")


def load_stills_settings() -> dict[str, Any]:
    """The stills' settings, read afresh so a caller may change its copy."""
    return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))


def _merged(base: Mapping[str, Any], changes: Mapping[str, Any]) -> dict[str, Any]:
    """``base`` with ``changes`` laid over it, key by key. A key ``base`` lacks
    raises ``ValueError``: a misspelt setting would otherwise change nothing."""
    out = dict(base)
    for key, value in changes.items():
        if key not in out:
            raise ValueError(f"unknown hand setting {key!r}")
        out[key] = _merged(out[key], value) if isinstance(value, Mapping) else value
    return out


def build_case(name: str) -> tuple[GripSpec, dict[str, HandVisualResult]]:
    """The owner's grip and the posed pair of case ``name``.

    Precondition: ``name`` is one of :data:`CASES` (``ValueError``).
    Postcondition: ``after`` is the hand as shipped, with no setting changed.
    """
    if name not in CASES:
        raise ValueError(f"unknown case {name!r}; expected one of {CASES}")
    spec, raw = owner_grip_spec(), load_settings_mapping()
    if name == "before":
        before = load_stills_settings()["before"]
        thumb = float(before["trail_thumb_azimuth_deg"])
        spec = replace(spec, trail=replace(spec.trail, thumb_azimuth_deg=thumb))
        raw = _merged(raw, before["hand"])
    radius = float(str(load_hand_visual_quality()["grip_radius_m"]))
    return spec, build_grip_hands(
        spec, grip_radius_m=radius, settings=settings_from_mapping(raw)
    )


def trail_hand_measures(
    lead: HandVisualResult, trail: HandVisualResult
) -> dict[str, float]:
    """The issue's measures, read from a right-handed posed pair.

    ``thumb_target_side_deg``: the trail thumb pad's angle round the shaft from
    the top of the grip, positive toward the target. ``open_space_median_mm``
    and ``open_space_share``: :func:`qa.open_space_gaps_m` with the quality
    settings. ``pair_penetration_mm``: the deepest either hand is in the other.
    Precondition: the lead hand first, then the trail (``ValueError``).
    """
    if (lead.side, trail.side) != ("lead", "trail"):
        raise ValueError("give the lead hand, then the trail hand")
    quality: Mapping[str, Any] = load_hand_visual_quality()
    gaps = open_space_gaps_m(
        trail,
        lead,
        bones=tuple(quality["trail_open_space_bones"]),
        min_facing=float(quality["trail_open_space_facing"]),
    )
    return {
        "thumb_target_side_deg": -thumb_azimuth_deg(trail),
        "open_space_median_mm": 1e3 * float(np.median(gaps)),
        "open_space_share": float(np.mean(gaps > float(quality["trail_open_space_m"]))),
        "pair_penetration_mm": 1e3 * hand_pair_penetration_m(lead, trail),
    }


def improvements(
    before: Mapping[str, float], after: Mapping[str, float]
) -> dict[str, bool]:
    """Which of the issue's measures ``after`` betters ``before`` on: a thumb
    further to the target side, less open space, and hands no deeper in each
    other. Both hold :func:`trail_hand_measures`' keys (``KeyError``)."""
    thumb, depth = "thumb_target_side_deg", "pair_penetration_mm"
    space = ("open_space_median_mm", "open_space_share")
    return {
        thumb: after[thumb] > before[thumb],
        **{name: after[name] < before[name] for name in space},
        depth: after[depth] <= before[depth],
    }


def grip_view_rotation(view: str, shaft_lie_deg: float) -> NDArray[np.float64]:
    """Rotation from the grip frame to a golf camera (right, up, toward it).

    ``view`` names a preset of :mod:`golf_view_presets`, whose golfer faces
    ``-X`` with the target toward ``-Y``; the shaft runs down and away from the
    golfer, ``shaft_lie_deg`` above level. Preconditions: a known view and a lie
    strictly between 0 and 90 degrees (``ValueError``). Postcondition: a proper
    rotation.
    """
    if not 0.0 < shaft_lie_deg < 90.0:
        raise ValueError(f"shaft_lie_deg must be in (0, 90), got {shaft_lie_deg}")
    lie = math.radians(shaft_lie_deg)
    to_head = np.array([-math.cos(lie), 0.0, -math.sin(lie)])
    away = np.array([0.0, 1.0, 0.0])
    world_from_grip = np.column_stack([np.cross(away, to_head), away, to_head])
    preset = get_view_preset(view)
    camera = np.vstack(
        [preset.image_right(), preset.image_up(), -preset.view_direction()]
    )
    return np.asarray(camera @ world_from_grip, dtype=np.float64)


__all__ = [
    "CASES",
    "build_case",
    "grip_view_rotation",
    "improvements",
    "load_stills_settings",
    "trail_hand_measures",
]
