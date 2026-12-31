"""Both skinned hands on one club (epic #15150, #15148).

The lead hand is posed on the bare grip. The trail hand is then slid along the
grip until its fingers meet the lead forefinger and posed around the grip
*and* the lead hand (its skin, or capsules standing in for its digits), so
the two hands rest on each other instead of passing through. In an overlap
grip the trail little finger lies in the groove between the lead forefinger
and middle finger. This is a visual model only; contact physics stays on the
capsule hand.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable
from functools import lru_cache, partial
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.grip_contact.contact_topology import GripStyle
from src.shared.python.grip_spec.shaft_roll import (
    APPEARANCE_GRIP_SHAFT_AXIS,
    apply_shaft_roll,
    resolved_shaft_roll_deg,
)
from src.shared.python.grip_spec.types import GripSpec
from src.shared.python.model_appearance.hand_backends.joint_angles import FINGERS
from src.shared.python.model_appearance.hand_backends.posing import (
    JoinedObstacle,
    MovedObstacle,
    ObstacleDistance,
    capsule_union_distance,
    cylinder_distance,
    inset_distance,
    skin_distance,
    tapered_grip_obstacle,
)
from src.shared.python.model_appearance.hand_backends.qa import (
    hand_to_finger_gaps_m,
    segment_grip_gap_m,
)
from src.shared.python.model_appearance.hand_backends.skinned_human import (
    _SEGMENTS,
    _THUMB_BONES,
    SkinnedHumanSettings,
    _bone_skin_radius,
    _check_inputs,
    _club_from_build,
    _result,
    _Scene,
    _solve_right_hand,
    _SolvedHand,
    _targets,
    default_settings,
)
from src.shared.python.model_appearance.hand_backends.skinning import vertex_normals
from src.shared.python.model_appearance.hand_backends.types import HandVisualResult

Array = NDArray[np.float64]
logger = logging.getLogger(__name__)
#: Posed pairs kept in a process (see :func:`_solved_pair`).
_PAIR_MEMO_SIZE = 4


def _bone_capsules(
    solved: _SolvedHand, settings: SkinnedHumanSettings, radius_scale: float
) -> tuple[Array, Array, Array]:
    """The solved hand's digits and metacarpals as capsules (its build frame),
    ``radius_scale`` times as thick as the skin around each bone."""
    hand = solved.hand
    bones = [f"{f}_{s}" for f in FINGERS for s in _SEGMENTS]
    bones += [f"meta_{f}" for f in FINGERS] + list(_THUMB_BONES)
    starts = [hand.joint_position(b, solved.angles) for b in bones]
    ends = [hand.joint_position(b, solved.angles, tail=True) for b in bones]
    radii = [
        _bone_skin_radius(hand.asset, b)
        * radius_scale
        * (settings.pair_thumb_radius_scale if b in _THUMB_BONES else 1.0)
        + settings.pair_capsule_margin_m
        for b in bones
    ]
    return np.array(starts), np.array(ends), np.array(radii)


def _nothing(points: Array) -> Array:
    """The distance to no obstacle at all."""
    return np.full(len(points), np.inf)


class _LeadObstacle:
    """The grip and the lead hand, seen from the trail hand's build frame."""

    def __init__(
        self, spec: GripSpec, grip_radius_m: float, settings: SkinnedHumanSettings
    ) -> None:
        self.spec, self.settings = spec, settings
        self.radius_m, self.taper = grip_radius_m, settings.grip_taper
        self.profile = settings.grip_profile
        self.below_butt_m = spec.lead_below_butt_m
        self.lead = _solve_right_hand(
            spec, "lead", grip_radius_m, settings, None, below_butt_m=self.below_butt_m
        )
        #: The lead hand as it is shown, in the club frame.
        self.lead_result = _result(
            self.lead,
            spec,
            "lead",
            grip_radius_m,
            settings,
            0.0,
            below_butt_m=self.below_butt_m,
        )
        shown = self.lead_result.mesh
        #: The lead hand's skin vertices, in the club frame.
        self._lead_skin: Array = shown.vertices
        self._skin = skin_distance(
            self._lead_skin,
            vertex_normals(shown.vertices, shown.faces),
            settings.pair_skin_reach_m,
        )
        # Without its thumb: what the trail hand is slid up against.
        asset = self.lead.skin_asset
        fingers = np.setdiff1d(
            np.arange(len(shown.vertices)), asset.dominant_vertex_ids(_THUMB_BONES)
        )
        self._finger_skin = skin_distance(
            self._lead_skin[fingers],
            vertex_normals(shown.vertices, shown.faces)[fingers],
            settings.pair_skin_reach_m,
        )
        scale = settings.pair_capsule_radius_scale
        self._capsules = _bone_capsules(self.lead, settings, scale)
        self._palm_radii = _bone_capsules(
            self.lead, settings, settings.pair_palm_capsule_radius_scale
        )[2]
        lead_targets = self.lead.targets
        self._club_from_lead = _club_from_build(
            spec, "lead", lead_targets.mirrored, 0.0
        )
        self._trail_mirrored = _targets(spec, "trail", settings).mirrored

    def hand(
        self, spacing_m: float, *, palm: bool = False, thumb: bool = True
    ) -> ObstacleDistance:
        """The lead hand alone with the trail hand ``spacing_m`` away.

        It is its skin, ``pair.skin_margin_m`` thicker, or, with
        ``pair.obstacle`` set to ``capsules``, its digits as capsules;
        ``palm`` then selects the capsules the trail palm must clear, which
        are scaled by ``pair.palm_capsule_radius_scale`` instead. With
        ``thumb`` false the lead thumb is left out: it lies along the grip,
        so no slide along the grip clears it.
        """
        club_from_trail = _club_from_build(
            self.spec, "trail", self._trail_mirrored, spacing_m
        )
        if self.settings.pair_obstacle == "skin":
            turn, shift = club_from_trail[:3, :3].T, club_from_trail[:3, 3]
            margin = self.settings.pair_skin_margin_m
            skin = self._skin if thumb else self._finger_skin
            return MovedObstacle(skin, turn, shift, margin)
        move = np.linalg.inv(club_from_trail) @ self._club_from_lead
        starts, ends, radii = self._capsules
        keep = slice(None) if thumb else slice(0, -len(_THUMB_BONES))
        return capsule_union_distance(
            _nothing,
            (starts @ move[:3, :3].T + move[:3, 3])[keep],
            (ends @ move[:3, :3].T + move[:3, 3])[keep],
            (self._palm_radii if palm else radii)[keep],
        )

    def at(
        self, spacing_m: float, inset_m: float = 0.0, *, palm: bool = False
    ) -> ObstacleDistance:
        """Grip plus lead hand (see :meth:`hand`) for a trail hand ``spacing_m``
        away. ``inset_m`` shrinks the grip, not the lead hand, by a squeeze."""
        if self.profile is None:
            grip = cylinder_distance(self.radius_at_m(spacing_m) - inset_m, self.taper)
        else:
            grip = inset_distance(
                tapered_grip_obstacle(
                    self.profile,
                    self.radius_at_m(spacing_m),
                    self.below_butt_m + spacing_m,
                ),
                inset_m,
            )
        return JoinedObstacle(grip, self.hand(spacing_m, palm=palm))

    def radius_at_m(self, spacing_m: float) -> float:
        """The grip's radius where a hand ``spacing_m`` toward the head sits."""
        return self.radius_m + self.taper * spacing_m

    def skin_points(self, spacing_m: float) -> Array:
        """The lead hand's skin vertices in the trail hand's build frame."""
        club_from_trail = _club_from_build(
            self.spec, "trail", self._trail_mirrored, spacing_m
        )
        turn, shift = club_from_trail[:3, :3], club_from_trail[:3, 3]
        return (self._lead_skin - shift) @ np.linalg.inv(turn).T

    def thumb_points(self, spacing_m: float) -> Array:
        """The lead thumb's skin (``pair.palm_fold.thumb_bones``) in the trail
        hand's build frame: what the trail palm folds round."""
        fold = self.settings.pair_palm_fold
        asset = self.lead.skin_asset
        ids = asset.dominant_vertex_ids(fold.thumb_bones)
        return self.skin_points(spacing_m)[ids]

    def groove(self, spacing_m: float) -> Callable[[Array], Array] | None:
        """Where the trail little finger overlaps, in the trail build frame.

        Signed: the distance to the lead forefinger's bones less that to the
        lead middle finger's, so zero along the groove between them;
        ``pair.overlap_bias_m`` moves that zero toward the middle finger.
        ``None`` unless the grip style is overlap.
        """
        if self.spec.style is not GripStyle.OVERLAP:
            return None
        hand, angles = self.lead.hand, self.lead.angles
        turn, shift = self._club_from_lead[:3, :3].T, self._club_from_lead[:3, 3]

        def bones(finger: str) -> ObstacleDistance:
            names = [f"{finger}_{s}" for s in _SEGMENTS]
            ends = [
                np.array([hand.joint_position(b, angles, tail=t) for b in names]) @ turn
                + shift
                for t in (False, True)
            ]
            return capsule_union_distance(_nothing, ends[0], ends[1], np.zeros(3))

        index, middle = bones("index"), bones("middle")
        bias = self.settings.pair_overlap_bias_m
        club_from_trail = _club_from_build(
            self.spec, "trail", self._trail_mirrored, spacing_m
        )
        to_club, station = club_from_trail[:3, :3].T, club_from_trail[:3, 3]

        def offset(points: Array) -> Array:
            in_club = points @ to_club + station
            return index(in_club) - middle(in_club) - bias

        return offset


def _settled_spacing_m(scene: _LeadObstacle, trail: _SolvedHand, at_m: float) -> float:
    """Spacing at which the trail hand's grip fingers just meet the lead hand.

    ``trail`` is the trail hand as posed ``at_m`` from the lead hand. Held in
    that pose it slides along the grip until its ``pair.grip_fingers`` stand
    ``pair.finger_gap_m`` off the lead hand's fingers and palm (its thumb lies
    along the grip, and a fingertip may rest against it), staying within
    ``pair.max_spacing_close_m`` toward the lead hand and
    ``pair.max_spacing_adjust_m`` toward the club head of the spec's
    ``hand_spacing_m``. The fingers not listed (the little finger of an
    overlap grip) are left to rest on the lead hand.
    """
    spec, settings = scene.spec, scene.settings
    nearest = spec.hand_spacing_m - min(
        settings.pair_max_spacing_close_m, 0.5 * spec.hand_spacing_m
    )
    farthest = spec.hand_spacing_m + settings.pair_max_spacing_adjust_m
    bones = [f"{f}_{s}" for f in settings.pair_grip_fingers for s in _SEGMENTS]
    hand = trail.hand
    skin = hand.points(trail.angles, hand.asset.dominant_vertex_ids(bones))
    need = settings.pair_finger_gap_m
    if settings.pair_obstacle != "skin":  # slimmed capsules: let the skin in
        need = -settings.curl.penetration_allowance_m

    def free(spacing_m: float) -> bool:
        return float(scene.hand(spacing_m, thumb=False)(skin).min()) >= need

    low, high = (nearest, at_m) if free(at_m) else (at_m, farthest)
    if low >= high or free(low):
        return min(low, high)
    for _ in range(settings.seat_iterations):
        mid = 0.5 * (low + high)
        low, high = (low, mid) if free(mid) else (mid, high)
    return high


def pair_fault_m(
    trail: HandVisualResult, lead: HandVisualResult, settings: SkinnedHumanSettings
) -> float:
    """How badly a posed trail hand holds, as one length (zero is a clean hold).

    The worst of three gaps: the widest between a middle or end finger segment
    and what it should rest on (``contact_gaps_m``), the widest between such a
    segment of the ``pair.grip_fingers`` and the grip itself (they reach the
    grip, not the lead hand), and that between the lead forefinger and the
    nearest of those fingers.
    """
    ends = ("_mid", "_dist")
    seat = max(
        [gap for name, gap in trail.contact_gaps_m.items() if name.endswith(ends)]
        + [
            segment_grip_gap_m(trail, f"{finger}{end}")
            for finger in settings.pair_grip_fingers
            for end in ends
        ]
    )
    to_lead = hand_to_finger_gaps_m(trail, lead, "index")
    touch = min((to_lead[f] for f in settings.pair_grip_fingers), default=0.0)
    return max(seat, touch, 0.0)


def _copied(hand: HandVisualResult) -> HandVisualResult:
    """``hand`` with arrays and a gap table of its own, for a caller to change.

    Only its rest asset is shared: a frozen record, the one every hand of that
    size is posed from.
    """
    skin = hand.mesh
    own: dict[str, Any] = {
        "mesh": dataclasses.replace(
            skin, vertices=skin.vertices.copy(), faces=skin.faces.copy()
        )
    }
    for field in dataclasses.fields(hand):
        held = getattr(hand, field.name)
        if isinstance(held, np.ndarray | dict):
            own[field.name] = held.copy()
    return dataclasses.replace(hand, **own)


def _turned(hand: HandVisualResult, turn: NDArray[np.float64]) -> HandVisualResult:
    """``hand`` turned rigidly about the shaft by the rotation ``turn``."""
    frame = np.eye(4)
    frame[:3, :3] = turn
    normals = hand.vertex_normals
    return dataclasses.replace(
        hand,
        mesh=dataclasses.replace(hand.mesh, vertices=hand.mesh.vertices @ turn.T),
        vertex_normals=None if normals is None else normals @ turn.T,
        frame_from_rest=None
        if hand.frame_from_rest is None
        else frame @ hand.frame_from_rest,
    )


def build_grip_hands(
    grip_spec: GripSpec,
    *,
    grip_radius_m: float,
    settings: SkinnedHumanSettings | None = None,
) -> dict[str, HandVisualResult]:
    """Both hands on one club, in the lead hand's grip frame.

    The lead hand is posed on the bare grip. The trail hand sits toward the
    club head, up against the lead forefinger (see :func:`_settled_spacing_m`),
    and is posed around the grip *and* the lead hand, so it rests on it
    instead of passing through. Its ``contact_gaps_m`` are clearances to that
    combined obstacle.

    Posing the trail hand moves its fingers, so the slide and the pose are
    repeated ``pair.spacing_passes`` times, each pass ending with a slide of
    up to ``pair.final_slide_max_m`` in the pose it found, and with
    ``pair.spacing_pick`` set to ``best`` the pass that holds best is kept
    (:func:`pair_fault_m`).

    Preconditions: as :func:`skinned_human.build_hand_visual`. Postconditions:
    the lead hand equals the single-hand build; the trail hand's frame is
    toward the head, within ``pair.max_spacing_close_m`` and
    ``pair.max_spacing_adjust_m`` of ``hand_spacing_m``.
    """
    _check_inputs(grip_spec, "lead", grip_radius_m)
    settings = settings or default_settings()
    roll_deg = grip_spec.lead.shaft_roll_deg
    if roll_deg:
        # Solve with the lead hand unrolled and turn the answer: rolling both
        # hands is then exactly a rigid turn, not a second, slightly different
        # solve in a turned frame.
        level = dataclasses.replace(
            grip_spec,
            lead=dataclasses.replace(grip_spec.lead, shaft_roll_deg=0.0),
            trail=dataclasses.replace(
                grip_spec.trail,
                shaft_roll_deg=grip_spec.trail.shaft_roll_deg - roll_deg,
            ),
        )
        solved = build_grip_hands(level, grip_radius_m=grip_radius_m, settings=settings)
        turn = apply_shaft_roll(
            np.eye(3),
            APPEARANCE_GRIP_SHAFT_AXIS,
            resolved_shaft_roll_deg(grip_spec, "lead"),
        )[:3, :3]
        return {side: _turned(hand, turn) for side, hand in solved.items()}
    solved = _solved_pair(grip_spec, float(grip_radius_m), settings)
    return {side: _copied(hand) for side, hand in solved.items()}


@lru_cache(maxsize=_PAIR_MEMO_SIZE)
def _solved_pair(
    grip_spec: GripSpec, grip_radius_m: float, settings: SkinnedHumanSettings
) -> dict[str, HandVisualResult]:
    """:func:`build_grip_hands` of a grip whose lead hand is not rolled.

    The last ``_PAIR_MEMO_SIZE`` pairs posed in this process are kept, by grip
    spec, grip radius and settings (all frozen values, compared by value), so
    posing the same pair again costs nothing. What is kept is never handed
    out: callers get :func:`_copied` hands.
    """
    scene = _LeadObstacle(grip_spec, grip_radius_m, settings)

    def posed(spacing_m: float) -> _SolvedHand:
        around = _Scene(
            partial(scene.at, spacing_m),
            scene.groove(spacing_m),
            scene.skin_points(spacing_m),
            scene.thumb_points(spacing_m),
        )
        return _solve_right_hand(
            grip_spec,
            "trail",
            scene.radius_at_m(spacing_m),
            settings,
            None,
            around,
            below_butt_m=scene.below_butt_m + spacing_m,
        )

    def closed_up(trail: _SolvedHand, spacing_m: float) -> HandVisualResult:
        """The posed hand, slid as it is up against the lead hand if that is
        within ``pair.final_slide_max_m`` (posing it moved its fingers). The
        slide is rigid, so keep it to the few millimetres the skin gives."""
        to_m = _settled_spacing_m(scene, trail, spacing_m)
        if to_m == spacing_m or (
            abs(to_m - spacing_m) > settings.pair_final_slide_max_m
        ):
            return shown(trail, spacing_m)
        there = dataclasses.replace(  # its skin gives way to the lead hand there
            trail,
            obstacle=scene.at(to_m),
            palm_obstacle=scene.at(to_m, palm=True),
            other_skin=scene.skin_points(to_m),
        )
        return shown(there, to_m)

    def shown(trail: _SolvedHand, spacing_m: float) -> HandVisualResult:
        radius_m = scene.radius_at_m(spacing_m)
        return _result(
            trail,
            grip_spec,
            "trail",
            radius_m,
            settings,
            spacing_m,
            below_butt_m=scene.below_butt_m + spacing_m,
        )

    spacing = grip_spec.hand_spacing_m
    trail = posed(spacing)
    slides = settings.pair_max_spacing_close_m or settings.pair_max_spacing_adjust_m
    passes = settings.pair_spacing_passes if slides else 0
    tried: list[HandVisualResult] = []
    for _ in range(passes if settings.pair_grip_fingers else 0):
        spacing = _settled_spacing_m(scene, trail, spacing)
        trail = posed(spacing)
        tried.append(closed_up(trail, spacing))
    if not tried:
        tried.append(shown(trail, spacing))
    kept = tried[-1]
    if settings.pair_spacing_pick == "best":  # the earliest of the best
        lead = scene.lead_result
        faults = [pair_fault_m(hand, lead, settings) for hand in tried]
        logger.debug("pair settle faults by pass (m): %s", faults)
        kept = tried[int(np.argmin(faults))]
    return {"lead": scene.lead_result, "trail": kept}
