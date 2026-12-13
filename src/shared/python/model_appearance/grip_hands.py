"""Both curled-finger hands placed on the club's grip (OSV-2 slice 2b, #11728).

:mod:`grip_hand_mesh` bakes each hand in its own hand-grip frame. This module
places the two hands on the visual grip tube of a :class:`ClubAssembly`, in the
club-body frame every engine already uses for the shaft, grip and head
(origin at the sole point on the shaft axis, grip toward ``-y``, shaft axis
offset ``axis_offset_m`` along ``+z``). An engine that draws
:func:`assembly_meshes_with_hands` on the club body therefore shows both hands
wrapped on the grip, whatever its hand bodies look like.

The hands ride the club body, not the hand bodies: the golfer's hands are
welded to the grip (the spec closure), so the hand-to-grip transform is
constant and drawing them on the club keeps them exactly on the grip.
Visual only: nothing here touches a mass, an inertia or a constraint.

Hand-grip frame in the club-body frame
--------------------------------------
``z`` is the grip axis ``g`` from the butt toward the head (club ``+y``);
``x`` is :mod:`grip_pose` azimuth 0, ``+t`` with ``t`` the heel-to-toe axis
projected off the shaft, which is the top of the grip toward the golfer's chin
(the shaft leans toward the golfer, so the top is the toe side, not ``-n``);
``y = z x x`` is azimuth 90 deg, ``-n`` with ``n`` the face normal projected
off the shaft (the rendered head, so the club's ``face_roll_deg`` squares the
hands with the face), which is the trail side (away from the target). HRG-A1
(#13162) replaced the earlier ``x = -n`` convention, which rolled both hands
about 90 deg under the grip. The origin is on the grip axis
``GripPose.distance_below_butt_m(hand)`` below the butt.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from dataclasses import replace
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.club_assembly import (
    GRIP_BUTT_RADIUS_M,
    GRIP_TIP_RADIUS_M,
    ClubAssembly,
    assembly_meshes,
    clubface_vector,
)
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.grip_spec import GripSpec
from src.shared.python.model_appearance.grip_hand_mesh import (
    DEFAULT_HAND_MESH_PARAMS,
    GripHandMesh,
    HandMeshParams,
    build_grip_hand_mesh,
)
from src.shared.python.model_appearance.hand_backends.registry import (
    build_hand_visual as build_registered_hand_visual,
)
from src.shared.python.model_appearance.hand_backends.types import HandSide
from src.shared.python.hand_size import (
    DEFAULT_HAND_LENGTH_M,
    hand_mesh_scale,
)
from src.shared.python.grip_spec.shaft_roll import appearance_frame_with_shaft_roll
from src.shared.python.model_appearance.grip_pose import (
    DEFAULT_GRIP_POSE,
    GripPose,
    Hand,
)

from src.shared.python.model_appearance.hand_spec import (
    ResolvedHandSpec,
    wrist_follower_dorsal_axis,
)

Array = NDArray[np.float64]

#: Mesh label of each hand, as drawn next to ``shaft``, ``grip`` and ``head``.
HAND_PARTS: dict[Hand, str] = {Hand.LEAD: "lead_hand", Hand.TRAIL: "trail_hand"}
_GRIP_AXIS = np.array([0.0, 1.0, 0.0])  # butt toward head in the club frame


def _check_club(club: object) -> None:
    """Reject an object that is not a club assembly."""
    if not isinstance(club, ClubAssembly):
        raise TypeError(f"club must be a ClubAssembly, got {type(club).__name__}")


def _check_pose(pose: object) -> None:
    """Reject an object that is not a grip pose."""
    if not isinstance(pose, GripPose):
        raise TypeError(f"pose must be a GripPose, got {type(pose).__name__}")


def grip_radius_at(club: ClubAssembly, distance_below_butt_m: float) -> float:
    """Radius of the visual grip tube ``distance_below_butt_m`` below the butt.

    The tube tapers linearly from ``GRIP_BUTT_RADIUS_M`` at the butt to
    ``GRIP_TIP_RADIUS_M`` at the grip's lower end. Preconditions: ``club`` a
    :class:`ClubAssembly`; the distance finite and on the grip
    (``[0, grip_length_m]``), else ``ValueError``.
    """
    _check_club(club)
    d = float(distance_below_butt_m)
    if not (math.isfinite(d) and 0.0 <= d <= club.grip_length_m):
        raise ValueError(
            f"distance {d} m below the butt is off the grip [0, {club.grip_length_m}] m"
        )
    f = d / club.grip_length_m
    return GRIP_BUTT_RADIUS_M + f * (GRIP_TIP_RADIUS_M - GRIP_BUTT_RADIUS_M)


def face_square_axes(club: ClubAssembly) -> tuple[Array, Array]:
    """(top of grip, trail side) unit axes, at right angles to the shaft and
    squared to the clubface. ``ValueError`` if the face is parallel to the shaft.

    A left-handed club's face normal is the right-handed one with club ``x``
    negated (#15682): turning the cross product back gives the left frame
    ``(N x, -N y)`` of the right-handed axes, so left club-frame points are
    the right ones with ``x`` negated.
    """
    normal = np.asarray(clubface_vector(club), dtype=float)
    normal = normal - float(normal @ _GRIP_AXIS) * _GRIP_AXIS
    size = float(np.linalg.norm(normal))
    if size < 1e-6:
        raise ValueError("the club face normal is parallel to the shaft")
    x = np.cross(_GRIP_AXIS, normal / size)  # +t: the top of the grip (chin side)
    if club.handedness == "left":
        x = -x
    return x, np.cross(_GRIP_AXIS, x)


def _resolve_dorsal_axis(
    hand: Hand,
    pose: GripPose,
    wrist_follower: Array | Mapping[str, Any] | None,
    hands: ResolvedHandSpec | None,
) -> Array | None:
    """Dorsal axis of ``hand`` in the grip frame for ``pose``."""
    if isinstance(wrist_follower, Mapping):
        return wrist_follower_dorsal_axis(wrist_follower, hand, pose)
    if wrist_follower is not None:
        arr = np.asarray(wrist_follower, dtype=float)
        dorsal = arr[:3, 0] if arr.ndim == 2 else arr[:3]
    elif hands is not None and hand in hands.wrist_dorsal_axes:
        dorsal = np.asarray(hands.wrist_dorsal_axes[hand], dtype=float)
    else:
        return None
    proj = dorsal - float(dorsal @ _GRIP_AXIS) * _GRIP_AXIS
    size = float(np.linalg.norm(proj))
    if size < 1e-6:
        raise ValueError("wrist follower dorsal axis is parallel to the shaft")
    return proj / size


@lru_cache(maxsize=32)
def _dorsum_azimuth_rad(hand: Hand, pose: GripPose) -> float:
    """Azimuth of the baked dorsum shell about the hand-grip frame ``z`` (rad).

    Measured from the mesh itself (centroid of the dorsum shell, as the tests
    read it), so it follows the V azimuth the hand is baked at (about -35 deg
    lead, +75 deg trail) and no copy of that number lives here (#14747). It is
    independent of the grip radius and hand scale (baking at
    ``GRIP_BUTT_RADIUS_M`` vs tapered radius is checked within 2° by
    ``test_grip_hand_dorsum_follows_wrist.py``).
    """
    baked = build_grip_hand_mesh(hand, grip_radius_m=GRIP_BUTT_RADIUS_M, pose=pose)
    dorsum = next(c for c in baked.components if c.finger == "dorsum")
    centroid = dorsum.mesh.vertices.mean(axis=0)
    return math.atan2(float(centroid[1]), float(centroid[0]))


def grip_hand_frame(
    club: ClubAssembly,
    hand: Hand,
    pose: GripPose = DEFAULT_GRIP_POSE,
    *,
    wrist_follower: Array | Mapping[str, Any] | None = None,
    hands: ResolvedHandSpec | None = None,
) -> Array:
    """4x4 transform from ``hand``'s hand-grip frame to the club-body frame.

    When ``wrist_follower`` or ``hands`` (with ``wrist_dorsal_axes``) is present,
    the frame is turned about the grip axis ``z`` so the *drawn dorsum shell*,
    which the baked hand carries at azimuth ``a`` from ``x``, points along the
    wrist follower's dorsal axis projected off ``z`` (#14747; #13996 only put the
    dorsal axis on ``x``, leaving the drawn back 35 deg (lead) and 75 deg (trail)
    away). Otherwise it falls back to ``face_square_axes(club)``.
    """
    _check_club(club)
    if not isinstance(hand, Hand):
        raise TypeError(f"hand must be a Hand, got {hand!r}")
    _check_pose(pose)
    dorsal = _resolve_dorsal_axis(hand, pose, wrist_follower, hands)
    if dorsal is not None:
        a = _dorsum_azimuth_rad(hand, pose)
        tangent = np.cross(_GRIP_AXIS, dorsal)
        x = math.cos(a) * dorsal - math.sin(a) * tangent
        y = np.cross(_GRIP_AXIS, x)
    else:
        x, y = face_square_axes(club)
    frame = np.eye(4)
    frame[:3, 0], frame[:3, 1], frame[:3, 2] = x, y, _GRIP_AXIS
    butt = np.array([0.0, -club.length_m, club.axis_offset_m])
    frame[:3, 3] = butt + pose.distance_below_butt_m(hand) * _GRIP_AXIS
    return appearance_frame_with_shaft_roll(frame, pose, hand)


def _mesh_params(hand_length_m: float | None) -> HandMeshParams:
    """Hand mesh parameters for an optional hand length."""
    length = DEFAULT_HAND_LENGTH_M if hand_length_m is None else float(hand_length_m)
    return replace(DEFAULT_HAND_MESH_PARAMS, scale=hand_mesh_scale(length))


def _grip_spec_for_pose(
    pose: GripPose,
    grip_spec: GripSpec | None,
) -> GripSpec:
    """Grip spec that places one hand at ``pose``."""
    if grip_spec is not None:
        return grip_spec
    base = GripSpec.legacy()
    projected = base.to_grip_pose()
    if projected == pose:
        return base
    return replace(
        base,
        style=pose.style,
        trigger_finger=pose.trigger_finger,
        lead_below_butt_m=pose.lead_below_butt_m,
        hand_spacing_m=pose.hand_spacing_m,
        handedness=pose.handedness,
        lead=replace(
            base.lead,
            shaft_roll_deg=float(pose.lead_shaft_roll_deg),
        ),
        trail=replace(
            base.trail,
            shaft_roll_deg=float(pose.trail_shaft_roll_deg),
        ),
    )


def baked_grip_hand(
    club: ClubAssembly,
    hand: Hand,
    pose: GripPose,
    *,
    hand_length_m: float | None = None,
) -> GripHandMesh:
    """Hand mesh baked on the butt-most on-grip grip radius for ``club``'s taper."""
    _check_club(club)
    if not isinstance(hand, Hand):
        raise TypeError(f"hand must be a Hand, got {hand!r}")
    _check_pose(pose)
    params = _mesh_params(hand_length_m)
    depth = pose.distance_below_butt_m(hand)
    nominal = build_grip_hand_mesh(
        hand, grip_radius_m=grip_radius_at(club, depth), pose=pose, params=params
    )
    nearest, _ = nominal.on_grip_extent_below_butt_m()
    radius = grip_radius_at(club, min(max(nearest, 0.0), club.grip_length_m))
    return build_grip_hand_mesh(hand, grip_radius_m=radius, pose=pose, params=params)


def _placed_hand(
    club: ClubAssembly,
    hand: Hand,
    pose: GripPose,
    *,
    hand_length_m: float | None = None,
    hands: ResolvedHandSpec | None = None,
    grip_spec: GripSpec | None = None,
    hand_backend: str | None = None,
) -> Mesh:
    """One hand in the club frame, wrapped on the thickest grip radius it spans.

    ``hand_backend=None`` draws the capsule hand; a registered backend name
    (ADR-0057 A3) draws that backend's visual mesh instead. Contact stays on
    the capsule pads either way.
    """
    if hand_backend is None:
        baked = baked_grip_hand(club, hand, pose, hand_length_m=hand_length_m).mesh
    else:
        side: HandSide = "trail" if hand == Hand.TRAIL else "lead"
        depth = pose.distance_below_butt_m(hand)
        baked = build_registered_hand_visual(
            _unrolled(_grip_spec_for_pose(pose, grip_spec)),
            side,
            None,
            grip_radius_m=grip_radius_at(club, depth),
            backend=hand_backend,
        ).mesh
    frame = grip_hand_frame(club, hand, pose, hands=hands)
    vertices = baked.vertices @ frame[:3, :3].T + frame[:3, 3]
    return Mesh(vertices, baked.faces)


def _unrolled(spec: GripSpec) -> GripSpec:
    """``spec`` with zero shaft roll: :func:`grip_hand_frame` applies the roll."""
    return replace(
        spec,
        lead=replace(spec.lead, shaft_roll_deg=0.0),
        trail=replace(spec.trail, shaft_roll_deg=0.0),
    )


def grip_hand_meshes(
    club: ClubAssembly,
    pose: GripPose = DEFAULT_GRIP_POSE,
    *,
    hand_length_m: float | None = None,
    hands: ResolvedHandSpec | None = None,
    grip_spec: GripSpec | None = None,
    hand_backend: str | None = None,
) -> dict[str, Mesh]:
    """``{"lead_hand", "trail_hand"}`` meshes wrapped on ``club``'s grip.

    Each hand is baked on the grip radius at its butt-most on-grip point (the
    tube tapers toward the head), so no pad enters the tube and every pad
    clears it by at most ``grip_hand_mesh.MAX_PAD_CLEARANCE_M`` plus the
    taper across the hand (0.3 mm). Postcondition: closed, outward-wound
    meshes in the club-body frame.

    With ``hands.visual_backend`` set to ``skinned_human`` the skinned human
    pair of :mod:`skinned_club_hands` is drawn instead, squared to the clubface,
    posed from the spec's grip when ``hands.grip_configured`` (#15654).
    """
    _check_club(club)
    _check_pose(pose)
    if hands is not None and hands.visual_backend == "skinned_human":
        # Imported here: the skinned backend loads a mesh asset and a solver.
        from src.shared.python.model_appearance.skinned_club_hands import (
            skinned_hand_meshes,
        )

        under_skin = hands.forearm_skin
        return skinned_hand_meshes(
            club,
            with_ball=not under_skin,
            sleeve=under_skin,
            grip=hands.pose if hands.grip_configured else None,
        )
    return {
        label: _placed_hand(
            club,
            hand,
            pose,
            hand_length_m=hand_length_m,
            hands=hands,
            grip_spec=grip_spec,
            hand_backend=hand_backend,
        )
        for hand, label in HAND_PARTS.items()
    }


def assembly_meshes_with_hands(
    club: ClubAssembly,
    pose: GripPose = DEFAULT_GRIP_POSE,
    *,
    hand_length_m: float | None = None,
    hands: ResolvedHandSpec | None = None,
    grip_spec: GripSpec | None = None,
    hand_backend: str | None = None,
) -> dict[str, Mesh]:
    """Shaft, grip and head of :func:`assembly_meshes`, then both grip hands.

    ``hands`` (#13995), when given, supplies the pose and hand length and
    overrides ``pose`` and ``hand_length_m``.
    """
    if hands is not None:
        pose, hand_length_m = hands.pose, hands.hand_length_m
    return {
        **assembly_meshes(club),
        **grip_hand_meshes(
            club,
            pose,
            hand_length_m=hand_length_m,
            hands=hands,
            grip_spec=grip_spec,
            hand_backend=hand_backend,
        ),
    }
