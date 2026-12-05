"""Move a spec document's wrist joints to the skinned hands' wrists (#15253).

The capsule hands put each wrist joint a fixed anthropometric offset from the
grip axis (``grip_rotation._place_wrist_origins``). The skinned human pair of
:mod:`skinned_club_hands` is posed on the grip with its own wrist joints, a few
centimetres away, so a model forearm stopped short of the hand it should carry.
:func:`apply_skinned_hand_wrists` returns a revision whose wrist joints sit at
the skinned wrists. Only placements move: no mass or inertia changes, and the
point of the trail weld on the club stays where it was.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.core.handedness import (
    Handedness,
    lead_side,
    subject_handedness,
    trail_side,
)
from src.shared.python.model_appearance.club_assembly import assembly_from_spec
from src.shared.python.model_appearance.hand_spec import spec_grip_pose
from src.shared.python.model_appearance.schema import physics_spec_sha256
from src.shared.python.model_appearance.skinned_club_hands import wrist_joints_m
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
