"""Move a spec document's wrist joints to the skinned hands' wrists (#15253).

The capsule hands put each wrist joint a fixed anthropometric offset from the
grip axis (``grip_rotation._place_wrist_origins``). The skinned human pair of
:mod:`skinned_club_hands` is posed on the grip with its own wrist joints, a few
centimetres away, so a model forearm stopped short of the hand it should carry.
:func:`apply_skinned_hand_wrists` returns a revision whose wrist joints sit at
the skinned wrists. Only placements move: no mass or inertia changes, and the
point of the trail weld on the club stays where it was.

The move keeps each wrist joint's turn, so a wrist at zero leaves the forearm
tens of degrees from the forearm the skinned hand is posed with (#15297).
:func:`align_wrist_zero_to_forearm_cuffs` turns the joint frames onto it.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.shared.python.core.handedness import (
    Handedness,
    lead_side,
    subject_handedness,
    trail_side,
)
from src.shared.python.model_appearance.club_assembly import assembly_from_spec
from src.shared.python.model_appearance.hand_spec import spec_grip_pose
from src.shared.python.model_appearance.schema import physics_spec_sha256
from src.shared.python.model_appearance.skinned_club_hands import (
    forearm_reach_m,
    wrist_joints_m,
)
from src.shared.python.motion_matching.full_body_spec import canonical_sha256

Array = NDArray[np.float64]

CONFIGURATION = "skinned_hand_wrists"
_BACKEND = "skinned_human"
_CLUB_SUFFIX = "Clubface Vector"


def _trail_hand_suffix(handedness: Handedness) -> str:
    """Child body suffix of the trail wrist joint for ``handedness``."""
    return f"{trail_side(handedness)}HandStandoff"


def _lead_wrist_frame(handedness: Handedness) -> str:
    """Name of the lead wrist frame on the club body for ``handedness``."""
    return f"{lead_side(handedness)}W"


def _wrist_joint(document: Mapping[str, Any], suffix: str) -> dict[str, Any]:
    """Return the wrist joint whose child ends with ``suffix``, or raise ``ValueError``."""
    for joint in document["joints"]:
        if joint["child"].endswith(suffix):
            return joint  # type: ignore[no-any-return]
    handedness = subject_handedness(document)
    raise ValueError(
        f"{handedness}-handed document has no wrist joint whose child ends "
        f"with {suffix}"
    )


def _matrix(value: Any) -> Array:
    """Convert a matrix-like spec field into a fresh float64 array."""
    return np.asarray(value, dtype=float).copy()


def _trail_wrist_in_club(document: Mapping[str, Any]) -> Array:
    """4x4 pose of the trail wrist joint in the club frame, through the weld."""
    closure = document["closure"]
    handedness = subject_handedness(document)
    suffix = _trail_hand_suffix(handedness)
    if not str(closure["body_a"]).endswith(suffix):
        raise ValueError(
            f"{handedness}-handed document closure.body_a must end with "
            f"{suffix}, got {closure['body_a']!r}"
        )
    follower = _matrix(_wrist_joint(document, suffix)["child_to_follower"])
    return (
        _matrix(closure["placement_b"])
        @ np.linalg.inv(_matrix(closure["placement_a"]))
        @ follower
    )


def wrist_joints_in_club_m(document: Mapping[str, Any]) -> dict[str, Array]:
    """Wrist joint centre of each hand (``lead``, ``trail``) in the club frame."""
    lead = _matrix(_wrist_joint(document, _CLUB_SUFFIX)["child_to_follower"])
    return {"lead": lead[:3, 3], "trail": _trail_wrist_in_club(document)[:3, 3]}


def _move(
    out: dict[str, Any], target: Mapping[str, Array], handedness: Handedness
) -> None:
    """Shift the lead wrist joint/frame and trail weld placement to ``target``."""
    lead_joint = _wrist_joint(out, _CLUB_SUFFIX)
    lead = _matrix(lead_joint["child_to_follower"])
    lead[:3, 3] = target["lead"]
    lead_joint["child_to_follower"] = lead.tolist()
    # The trail hand body is welded to the club: keep the weld point on the
    # club and the hand's turn, and move the weld point on the hand body so
    # the wrist joint lands on the target.
    wrist = _trail_wrist_in_club(out)
    wrist[:3, 3] = target["trail"]
    trail_suffix = _trail_hand_suffix(handedness)
    follower = _matrix(_wrist_joint(out, trail_suffix)["child_to_follower"])
    closure = out["closure"]
    closure["placement_a"] = (
        follower @ np.linalg.inv(wrist) @ _matrix(closure["placement_b"])
    ).tolist()
    lead_frame = _lead_wrist_frame(handedness)
    for frame in out["frames"]:
        if frame["name"] == lead_frame and frame["body"].endswith(_CLUB_SUFFIX):
            placement = _matrix(frame["placement"])
            placement[:3, 3] = target["lead"]
            frame["placement"] = placement.tolist()


def _skinned_wrist_targets(document: Mapping[str, Any]) -> dict[str, Array]:
    """Skinned pair's wrist joints in the club frame, posed from the spec's grip."""
    club = assembly_from_spec(document)
    if club is None:
        raise ValueError("document has no club to hold")
    return wrist_joints_m(
        club, spec_grip_pose(document), handedness=subject_handedness(document)
    )


def _forearm_cuffs(document: Mapping[str, Any]) -> dict[str, Array]:
    """Unit wrist-to-elbow direction of each posed skinned hand, club frame."""
    club = assembly_from_spec(document)
    if club is None:
        raise ValueError("document has no club to hold")
    reach = forearm_reach_m(
        club, spec_grip_pose(document), handedness=subject_handedness(document)
    )
    return {side: along for side, (_, along) in reach.items()}


def _wrist_joints(document: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The lead and trail wrist joints of ``document``."""
    trail = _trail_hand_suffix(subject_handedness(document))
    return {
        "lead": _wrist_joint(document, _CLUB_SUFFIX),
        "trail": _wrist_joint(document, trail),
    }


def _forearm_in_base(document: Mapping[str, Any], wrist: Mapping[str, Any]) -> Array:
    """Unit wrist-to-elbow direction in a wrist joint's base frame.

    The elbow is where the forearm body's own parent joint attaches to it. At
    zero wrist angles the follower frame coincides with the base frame, so
    this is also the forearm's direction in the follower frame at wrist zero.
    """
    elbows = [j for j in document["joints"] if j["child"] == wrist["parent"]]
    if len(elbows) != 1:
        raise ValueError(f"{wrist['parent']} needs exactly one parent joint")
    base = _matrix(wrist["parent_to_base"])
    line = _matrix(elbows[0]["child_to_follower"])[:3, 3] - base[:3, 3]
    length = float(np.linalg.norm(line))
    if length < 1e-9:
        raise ValueError(f"{wrist['parent']} has no length from wrist to elbow")
    return np.asarray(base[:3, :3].T @ (line / length), dtype=float)


def _wrist_zero_lines(document: Mapping[str, Any]) -> dict[str, Array]:
    """Unit wrist-to-elbow direction of each forearm at wrist zero, club frame."""
    joints = _wrist_joints(document)
    frames = {
        "lead": _matrix(joints["lead"]["child_to_follower"]),
        "trail": _trail_wrist_in_club(document),
    }
    return {
        side: frames[side][:3, :3] @ _forearm_in_base(document, joints[side])
        for side in frames
    }


def _least_turn(start: Array, end: Array) -> Array:
    """The smallest rotation taking unit vector ``start`` onto ``end``."""
    axis = np.cross(start, end)
    sine, cosine = float(np.linalg.norm(axis)), float(start @ end)
    if sine < 1e-12:
        if cosine < 0.0:
            raise ValueError("a forearm opposite its cuff has no least turn")
        return np.eye(3)
    turn = Rotation.from_rotvec(axis / sine * np.arctan2(sine, cosine))
    return np.asarray(turn.as_matrix(), dtype=float)


def wrist_zero_to_cuff_deg(document: Mapping[str, Any]) -> dict[str, float]:
    """Angle (deg) per hand between the forearm at wrist zero and its cuff.

    The cuff is the forearm direction the posed skinned hand carries
    (:func:`skinned_club_hands.forearm_reach_m`). Zero means a wrist at zero
    angles continues the hand's own forearm. Preconditions: as
    :func:`apply_skinned_hand_wrists`.
    """
    lines, cuffs = _wrist_zero_lines(document), _forearm_cuffs(document)
    return {
        side: float(
            np.degrees(np.arccos(np.clip(float(lines[side] @ cuffs[side]), -1.0, 1.0)))
        )
        for side in cuffs
    }


def align_wrist_zero_to_forearm_cuffs(document: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of a skinned-hand ``document`` with wrist zero on the forearm cuffs.

    Each wrist joint's follower frame is turned, about the joint centre and by
    the least rotation, so the forearm at zero wrist angles lies along the
    posed skinned hand's cuff (#15297). Wrist angles are then read from the
    hand's own forearm and an address sits mid-range instead of near a limit.

    A pose fitted before the turn no longer holds the club the same way:
    solve its arms again (``skinned_arm_refit.refit_arms_to_club``). This is
    why the turn is a separate step and not part of the wrist revision.

    Preconditions: ``document`` declares ``skinned_human`` hands and has a
    club, wrist joints and a closure consistent with its handedness; neither
    forearm points opposite its cuff (``ValueError`` otherwise).
    Postconditions: the input is not mutated; only the rotations of the two
    wrist joints' ``child_to_follower`` change and stay proper rotations; the
    joint centres, the weld, bodies and frames are unchanged;
    :func:`wrist_zero_to_cuff_deg` of the result is zero for both hands, so
    aligning an aligned document returns an equal one.
    """
    if not uses_skinned_hands(document):
        raise ValueError("document does not declare skinned_human hands")
    out = copy.deepcopy(dict(document))
    lines, cuffs = _wrist_zero_lines(document), _forearm_cuffs(document)
    closure = out["closure"]
    # The trail wrist frame reaches the club through the weld; a turn in the
    # club frame is the same turn carried into the trail hand body.
    weld = (
        _matrix(closure["placement_b"]) @ np.linalg.inv(_matrix(closure["placement_a"]))
    )[:3, :3]
    carriers = {"lead": np.eye(3), "trail": weld}
    for side, joint in _wrist_joints(out).items():
        turn = _least_turn(lines[side], cuffs[side])
        if np.allclose(turn, np.eye(3), atol=1e-12):
            continue
        follower = _matrix(joint["child_to_follower"])
        follower[:3, :3] = carriers[side].T @ turn @ carriers[side] @ follower[:3, :3]
        joint["child_to_follower"] = follower.tolist()
    return out


def uses_skinned_hands(document: Mapping[str, Any]) -> bool:
    """Whether ``document`` declares the skinned human hands."""
    return bool(document.get("subject", {}).get("hand_visual_backend") == _BACKEND)


def place_wrists_at_skinned_hands(document: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of a skinned-hand ``document`` with its wrists at the posed pair.

    For editors that change the grip of a spec already on the skinned hands
    (``grip_rotation.apply_grip_config``): the wrists follow the pair posed
    from the document's own ``subject.grip_config``, and the caller records
    the revision. Preconditions: ``document`` declares ``skinned_human``
    hands (``ValueError`` otherwise) and as :func:`apply_skinned_hand_wrists`.
    Postconditions: the input is not mutated; only placements change.
    """
    if not uses_skinned_hands(document):
        raise ValueError("document does not declare skinned_human hands")
    out = copy.deepcopy(dict(document))
    _move(out, _skinned_wrist_targets(document), subject_handedness(document))
    return out


def apply_skinned_hand_wrists(document: Mapping[str, Any]) -> dict[str, Any]:
    """New spec revision with the wrist joints at the skinned hands' wrists.

    The lead wrist joint and its club-body frame (``LW`` for right-handed,
    ``RW`` for left-handed) move on the club body; the trail wrist moves by
    shifting ``closure.placement_a`` on the trail hand body
    (``RHandStandoff`` or ``LHandStandoff``). ``subject.hand_visual_backend``
    becomes ``skinned_human`` and ``spec_revision`` records the parent hashes.
    The pair is posed from the document's ``subject.grip_config`` when it has
    one, else from the owner grip (#15654).

    Preconditions: a document with a club and handedness-consistent wrist
    joints and closure (``ValueError`` otherwise). Postconditions: the input is
    not mutated; bodies, joint rotations and ``placement_b`` are unchanged;
    applying it to its own result returns an equal document.
    """
    handedness = subject_handedness(document)
    target = _skinned_wrist_targets(document)
    now = wrist_joints_in_club_m(document)
    out = copy.deepcopy(dict(document))
    placed = all(np.allclose(now[side], target[side], atol=1e-12) for side in target)
    if placed and out["subject"].get("hand_visual_backend") == _BACKEND:
        return out
    _move(out, target, handedness)
    out["subject"]["hand_visual_backend"] = _BACKEND
    version = int(document.get("spec_revision", {}).get("version", 0)) + 1
    out["spec_revision"] = {
        "version": version,
        "configuration": CONFIGURATION,
        "parent_spec_canonical_sha256": canonical_sha256(document),
        "parent_physics_spec_sha256": physics_spec_sha256(document),
    }
    out["provenance"] = (
        out.get("provenance", "")
        + f"; skinned hand wrist joints revision {version} (#15253)"
    )
    return out


def refit_cuff_trajectory(
    document: Mapping[str, Any], coordinates: Array
) -> tuple[dict[str, Any], Array]:
    """Zero both wrists on hand anatomy and re-solve them in spec order.

    Pass the original scalar position trajectory (radians, metres). Returns
    the revised document and positions together. Rebuild the model and
    regenerate derivatives and dynamics before any physical use. The zero is
    :func:`hand_anatomy_zero.zero_wrists_on_hand_anatomy`, read from the
    drawn hands, with no measured landmark or finger-contact guarantee. No
    range limit is applied. Inputs are not mutated; singular poses raise
    ``ValueError``.
    """
    # Imported here: hand_anatomy_zero imports from this module.
    from src.shared.python.motion_matching.execution import hand_anatomy_zero

    from src.shared.python.motion_matching.grip_fit import refit_wrist_zero

    names = list(document["coordinate_order"])
    q = np.asarray(coordinates)
    if (
        q.ndim != 2
        or not len(q)
        or q.shape[1] != len(names)
        or len(set(names)) != len(names)
        or q.dtype.kind not in "iuf"
        or not np.isfinite(q).all()
    ):
        raise ValueError("expected finite frames in unique spec coordinate order")
    fit = q.astype(float, copy=True)
    aligned = hand_anatomy_zero.zero_wrists_on_hand_anatomy(document)
    old, new = _wrist_joints(document), _wrist_joints(aligned)
    hand = subject_handedness(document)
    for role, side in (("lead", lead_side(hand)), ("trail", trail_side(hand))):
        columns = [
            names.index(side + suffix) for suffix in ("FInput", "WInputX", "WInputY")
        ]
        fit[:, columns] = refit_wrist_zero(
            fit[:, columns],
            _matrix(old[role]["parent_to_base"])[:3, :3],
            _matrix(old[role]["child_to_follower"])[:3, :3],
            _matrix(new[role]["child_to_follower"])[:3, :3],
        )
    return aligned, fit
