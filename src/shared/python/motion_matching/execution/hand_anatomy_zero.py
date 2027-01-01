"""Wrist zero on the seated hand's own anatomy, and the angles read from it (#18390).

:func:`skinned_hand_wrists.align_wrist_zero_to_forearm_cuffs` turns a wrist's
zero onto the posed hand's forearm *direction* by the least rotation. That
leaves the turn about the forearm wherever the old frame had it, so the two
wrist coordinates need not be flexion and deviation of the drawn hand: a hand
bent toward its thumb can be reported as extended. Here zero is a full frame.

* hand axes, from the posed skeleton: ``distal`` runs from the wrist joint to
  the middle knuckle, ``radial`` from the little to the index knuckle at right
  angles to it, ``dorsal`` away from the palm;
* forearm axes, from the spec's anatomy: ``distal`` from the elbow joint to the
  wrist joint, ``radial`` toward the side the elbow flexes to (the thumb of a
  neutral forearm), ``dorsal`` lateral.

At wrist zero the two triads coincide. The angles are model estimates: no
marker on the hand observes how it is turned on the grip, so they inherit the
grip spec's seat.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.shared.python.anatomical_angles.wrist import decompose_relative
from src.shared.python.core.handedness import (
    lead_side,
    subject_handedness,
    trail_side,
)
from src.shared.python.model_appearance.club_assembly import assembly_from_spec
from src.shared.python.model_appearance.hand_spec import spec_grip_pose
from src.shared.python.model_appearance.skinned_club_hands import seated_hand_points_m
from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
    _forearm_in_base,
    _wrist_joints,
    uses_skinned_hands,
)

Array = NDArray[np.float64]

#: Side of the forearm body the elbow flexes to, and its outer side by arm.
_FLEXION_SIDE = np.array([1.0, 0.0, 0.0])
_LATERAL = {"L": 1.0, "R": -1.0}
_MIN_LENGTH_M = 1e-6


@dataclass(frozen=True)
class AnatomicalAxes:
    """Unit, mutually perpendicular directions of a hand or forearm."""

    distal: Array
    radial: Array
    dorsal: Array

    def __post_init__(self) -> None:
        """Require an orthonormal triad (``ValueError`` otherwise)."""
        basis = self.matrix()
        if basis.shape != (3, 3) or not np.allclose(
            basis.T @ basis, np.eye(3), atol=1e-9
        ):
            raise ValueError("anatomical axes must be orthonormal")

    def matrix(self) -> Array:
        """The axes as columns; determinant +1 or -1, by side of the body."""
        return np.column_stack([self.distal, self.radial, self.dorsal])


def _unit(vector: Array, what: str) -> Array:
    length = float(np.linalg.norm(vector))
    if not length > _MIN_LENGTH_M:
        raise ValueError(f"{what} has no length")
    return np.asarray(vector / length, dtype=float)


def hand_axes(points_m: Mapping[str, Array]) -> AnatomicalAxes:
    """Anatomical axes of a hand from its skeleton's named points.

    Preconditions: ``points_m`` holds ``wrist``, the ``index``, ``middle`` and
    ``little`` knuckles and ``middle_tip`` (``KeyError`` otherwise), and the
    middle finger is curled, which tells palm from back (``ValueError``
    otherwise). Postcondition: orthonormal, in the points' own frame.
    """
    points = {name: np.asarray(p, dtype=float) for name, p in points_m.items()}
    distal = _unit(points["middle_knuckle"] - points["wrist"], "metacarpal")
    across = points["index_knuckle"] - points["little_knuckle"]
    radial = _unit(across - (across @ distal) * distal, "knuckle line")
    normal = np.cross(distal, radial)
    curl = float(normal @ (points["middle_tip"] - points["middle_knuckle"]))
    if abs(curl) < _MIN_LENGTH_M:
        raise ValueError("a flat middle finger does not tell palm from back")
    return AnatomicalAxes(distal, radial, -np.sign(curl) * normal)


def forearm_axes(distal: Array, side: str) -> AnatomicalAxes:
    """Axes of the ``side`` (``"L"``/``"R"``) forearm body lying along ``distal``.

    Preconditions: a known side, and ``distal`` not along the flexion side
    (``ValueError`` otherwise).
    """
    if side not in _LATERAL:
        raise ValueError(f"side must be 'L' or 'R', got {side!r}")
    along = _unit(np.asarray(distal, dtype=float), "forearm")
    radial = _unit(_FLEXION_SIDE - (_FLEXION_SIDE @ along) * along, "flexion side")
    outward = np.array([0.0, _LATERAL[side], 0.0])
    dorsal = _unit(outward - outward @ along * along - outward @ radial * radial, "arm")
    return AnatomicalAxes(along, radial, dorsal)


def _trail_weld(document: Mapping[str, Any]) -> Array:
    """Rotation from the trail hand body to the club body, through the weld."""
    on_hand, on_club = (
        np.asarray(document["closure"][key], dtype=float)[:3, :3]
        for key in ("placement_a", "placement_b")
    )
    return np.asarray(on_club @ on_hand.T, dtype=float)


def _hands(document: Mapping[str, Any]) -> dict[str, AnatomicalAxes]:
    """Axes of the seated hands by role, each in its own follower body's frame."""
    if not uses_skinned_hands(document):
        raise ValueError("document does not declare skinned_human hands")
    club = assembly_from_spec(document)
    if club is None:
        raise ValueError("document has no club to hold")
    points = seated_hand_points_m(club, spec_grip_pose(document))
    carriers = {"lead": np.eye(3), "trail": _trail_weld(document)}
    axes = {}
    for role, carrier in carriers.items():
        seated = hand_axes(points[role]).matrix()
        axes[role] = AnatomicalAxes(*(carrier.T @ seated).T)
    return axes


def _sides(document: Mapping[str, Any]) -> dict[str, str]:
    hand = subject_handedness(document)
    return {"lead": lead_side(hand), "trail": trail_side(hand)}


def zero_wrists_on_hand_anatomy(document: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of a skinned-hand ``document`` whose wrist zero is a straight hand.

    At zero ``WInputX`` and ``WInputY`` the third metacarpal continues the
    forearm, and at zero ``FInput`` the thumb side is the side the elbow
    flexes to. A pose fitted to the old zero holds the club differently and
    must be solved again against its markers.

    Preconditions: ``document`` declares ``skinned_human`` hands and has a
    club, wrist joints and a closure (``ValueError`` otherwise).
    Postconditions: the input is not mutated; only the rotations of the two
    wrist joints' ``child_to_follower`` change and stay proper; repeating it
    changes nothing.
    """
    hands, sides = _hands(document), _sides(document)
    out = copy.deepcopy(dict(document))
    for role, joint in _wrist_joints(out).items():
        base = np.asarray(joint["parent_to_base"], dtype=float)[:3, :3]
        arm = forearm_axes(-base @ _forearm_in_base(out, joint), sides[role])
        turn = hands[role].matrix() @ arm.matrix().T @ base
        if np.linalg.det(turn) < 0.0:
            raise ValueError(f"the {role} hand is not a {sides[role]} hand")
        follower = np.array(joint["child_to_follower"], dtype=float)
        follower[:3, :3] = turn
        joint["child_to_follower"] = follower.tolist()
    return out


def _isb_frame(axes: Array) -> Array:
    """ISB segment axes (volar, proximal, ``X x Y``) of ``(..., 3, 3)`` triads."""
    volar, proximal = -axes[..., 2], -axes[..., 0]
    return np.stack([volar, proximal, np.cross(volar, proximal)], axis=-1)


def seated_wrist_angles_rad(
    document: Mapping[str, Any], coordinates: Array
) -> dict[str, Array]:
    """Per role, ``(frames, 3)`` ISB wrist angles of the drawn hands.

    The columns are flexion, ulnar deviation and the turn about the hand's long
    axis (``isb_wrist``, :func:`anatomical_angles.wrist.decompose_relative`),
    positive in the same sense on either arm; NaN where indeterminate. They are
    read between the physical hand and the forearm body, so the document's own
    wrist zero does not matter, and forearm rotation (``FInput``) does not
    enter. A wrist has little axial play: a large third angle says the hand is
    drawn twisted on its forearm, and then the first two are not a wrist's.
    Two bends combined are not the values of ``WInputX`` and ``WInputY``, whose
    sequence is the other way round.

    ``coordinates`` are ``(frames, n)`` in ``coordinate_order``, radians
    (``ValueError`` otherwise).
    """
    names = list(document["coordinate_order"])
    q = np.asarray(coordinates, dtype=float)
    if q.ndim != 2 or q.shape[1] != len(names) or not np.isfinite(q).all():
        raise ValueError("expected finite frames in spec coordinate order")
    hands, sides = _hands(document), _sides(document)
    angles = {}
    for role, joint in _wrist_joints(document).items():
        side = sides[role]
        base = np.asarray(joint["parent_to_base"], dtype=float)[:3, :3]
        follower = np.asarray(joint["child_to_follower"], dtype=float)[:3, :3]
        arm = forearm_axes(-base @ _forearm_in_base(document, joint), side)
        bends = q[:, [names.index(side + c) for c in ("WInputX", "WInputY")]]
        turn = base @ Rotation.from_euler("XZ", bends).as_matrix() @ follower.T
        hand = _isb_frame(turn @ hands[role].matrix())
        relative = _isb_frame(arm.matrix()).T @ hand
        angles[role] = decompose_relative(relative, "isb_wrist", side)[0]
    return angles
