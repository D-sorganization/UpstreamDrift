"""Backends shown side by side by the comparison harness (#15146).

Columns are the capsule baseline followed by every default-enabled backend in
the shared registry (ADR-0057 A3), in registry order.
"""

from __future__ import annotations

import dataclasses
import math

from src.shared.python.grip_spec.types import GripSpec
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.grip_pose import Hand
from src.shared.python.model_appearance.hand_backends import capsule
from src.shared.python.model_appearance.hand_backends.golf_grip import load_golf_grip
from src.shared.python.model_appearance.hand_backends.placement import (
    axial_offset_vs_lead_m,
    mesh_in_shared_visual_frame,
)
from src.shared.python.model_appearance.hand_backends.preview import (
    club_context_drawables,
    tapered_club_drawables,
)
from src.shared.python.model_appearance.hand_backends.registry import (
    build_hand_visual,
    list_hand_visual_backends,
)
from src.shared.python.model_appearance.hand_backends.procedural_settings import (
    DEFAULT_HAND_VISUAL_SETTINGS,
    HandVisualSettings,
)
from src.shared.python.model_appearance.hand_backends.types import (
    HandSide,
    HandVisualResult,
)


def comparison_backend_names() -> tuple[str, ...]:
    """``("capsule", <registered backends>...)``: stable harness column order."""
    return (capsule.BACKEND_ID, *list_hand_visual_backends())


def build_for_comparison(
    name: str,
    grip_spec: GripSpec,
    side: HandSide,
    *,
    grip_radius_m: float,
    settings: HandVisualSettings = DEFAULT_HAND_VISUAL_SETTINGS,
) -> HandVisualResult:
    """One hand from the capsule baseline or a registered backend, by name."""
    if name == capsule.BACKEND_ID:
        return capsule.build_hand_visual(
            grip_spec, side, grip_radius_m=grip_radius_m, settings=settings
        )
    return build_hand_visual(grip_spec, side, grip_radius_m=grip_radius_m, backend=name)


def build_pair_for_comparison(
    name: str,
    grip_spec: GripSpec,
    *,
    grip_radius_m: float,
    settings: HandVisualSettings = DEFAULT_HAND_VISUAL_SETTINGS,
) -> tuple[HandVisualResult, Mesh]:
    """The lead hand, and the trail hand's mesh in the lead hand's frame.

    One club runs under both hands, so the trail hand is built on the radius
    the lead hand's grip has at the trail station (#15185).
    """
    lead = build_for_comparison(
        name, grip_spec, "lead", grip_radius_m=grip_radius_m, settings=settings
    )
    trail_radius_m = grip_radius_m + lead.grip_taper * axial_offset_vs_lead_m(
        grip_spec, "trail"
    )
    trail = build_for_comparison(
        name, grip_spec, "trail", grip_radius_m=trail_radius_m, settings=settings
    )
    return lead, mesh_in_shared_visual_frame(trail.mesh, grip_spec, "trail")


def club_under_hand(
    result: HandVisualResult, grip_spec: GripSpec
) -> list[tuple[Mesh, tuple[float, float, float], float]]:
    """The club ``result`` was solved on, in that hand's own frame (#15185).

    The grip the hand carries is the grip drawn: a carried profile (with its
    station) is drawn as-is, a plain taper (the shipped ``grip.butt_cap``
    off) is drawn without the butt-cap flare it was not solved on, and a
    plain cylinder keeps today's uniform club. ``ValueError`` when a plain
    taper is not ``golf_grip.json``'s, since the picture would then show a
    grip the hand was not solved on.
    """
    taper = result.grip_taper
    if isinstance(taper, bool) or not isinstance(taper, (int, float)):
        raise TypeError("grip_taper must be a number")
    if not math.isfinite(taper):
        raise ValueError("grip_taper must be finite")
    if result.grip_profile is not None:
        below_butt_m = result.grip_below_butt_m
        if below_butt_m is None:  # the type pairs them; fail closed anyway
            raise ValueError("grip profile without its station")
        return tapered_club_drawables(
            result.grip_profile, result.grip_radius_m, float(below_butt_m)
        )
    if taper == 0.0:
        return club_context_drawables(result.grip_radius_m)
    grip = load_golf_grip()
    if not math.isclose(taper, grip.taper, rel_tol=1e-9):
        raise ValueError(f"hand solved on taper {taper}, golf grip has {grip.taper}")
    hand = Hand.LEAD if result.side == "lead" else Hand.TRAIL
    plain = dataclasses.replace(grip.to_tapered_profile(), butt_cap_flare_m=0.0)
    return tapered_club_drawables(
        plain,
        result.grip_radius_m,
        grip_spec.to_grip_pose().distance_below_butt_m(hand),
    )


__all__ = [
    "build_for_comparison",
    "build_pair_for_comparison",
    "club_under_hand",
    "comparison_backend_names",
]
