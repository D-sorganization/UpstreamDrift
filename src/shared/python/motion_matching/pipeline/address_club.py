"""Club sole contact at the fitted address pose (#12969)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from src.shared.python.motion_matching import club_face_target as cft
from src.shared.python.motion_matching.club_models import (
    CLUBS,
    HEAD_HEIGHT_M,
    address_lie_deg,
    document_sole_point_m,
    sole_point_m,
)
from src.shared.python.motion_matching.pipeline.constants import (
    CLUB_SOLE_GROUND_TOLERANCE_M,
)
from src.shared.python.motion_matching.tour_capture_contract import MARKER_SEGMENTS


def lane_has_club_markers(labels: tuple[str, ...] | list[str]) -> bool:
    """True when the capture lane tracks at least one club marker."""
    club = set(MARKER_SEGMENTS["club"])
    return any(label in club for label in labels)


#: Where a capture-derived ``club.sole_point_m`` comes from (#15296, #16120).
ADDRESS_LIE_SOLE_SOURCE = (
    "capture address lie: rigid fit of the document's Clubhead markers to the "
    "club_only_registration address window, ground normal into the club-body "
    "frame, club_models.sole_point_m of the catalogue head at that lie"
)


def address_lie_sole(
    spec: Mapping[str, Any],
    kin: Any,
    labels: tuple[str, ...] | list[str],
    points_m: np.ndarray,
    *,
    ground_normal: tuple[float, float, float],
) -> dict[str, Any]:
    """``club.sole_point_m`` at the capture's address lie, with its provenance.

    ``points_m`` is ``(frames, len(labels), 3)`` in the native z-up world. The
    ``Clubhead`` pose is the rigid fit of the document's club marker offsets to
    the checked address window; ``kin`` supplies the fixed ``Clubhead`` to
    club-body transform. Raises ``ValueError`` (address window, rigidity, lie)
    rather than guess a sole.
    """
    from src.shared.python.model_appearance.hand_backends.registration import (
        kabsch_rigid_transform,
    )
    from src.shared.python.motion_matching.execution.club_markers import (
        CLUB_MARKER_BODY,
    )
    from src.shared.python.motion_matching.execution.club_only_registration import (
        address_cluster,
    )

    marks = spec["marker_attachments"]
    names = [
        name for name in labels if marks.get(name, {}).get("body") == CLUB_MARKER_BODY
    ]
    index = [list(labels).index(name) for name in names]
    address = address_cluster(names, np.asarray(points_m, float)[:, index])
    head = kabsch_rigid_transform(
        np.asarray([marks[name]["offset_m"] for name in names], float), address
    )[:3, :3]
    _, body = cft.require_club_assembly(spec)
    poses = kin.body_poses(
        np.zeros(len(kin.coordinate_order)), [body, CLUB_MARKER_BODY]
    )
    to_body = poses[CLUB_MARKER_BODY][0].T @ poses[body][0]
    up = (head @ to_body).T @ np.asarray(ground_normal, float)
    elevation, roll = address_lie_deg(up)
    point = sole_point_m(CLUBS[spec["club"]["name"]], elevation, roll)
    return {
        "sole_point_m": list(point),
        "shaft_elevation_deg": elevation,
        "head_roll_deg": roll,
        "markers": names,
        "source": ADDRESS_LIE_SOLE_SOURCE,
    }


def club_sole_height_m(
    kin: Any, q: np.ndarray, spec: Mapping[str, Any], ground: Any
) -> float | None:
    """Rendered sole height above ``ground`` at ``q``, or ``None`` without a club."""
    try:
        cft.require_club_assembly(spec)
    except ValueError:
        return None
    sole = cft.model_club_soles(kin, np.asarray(q, dtype=float)[None, :], spec)[0]
    return cft.sole_height_above_ground_m(sole, ground)


def club_sole_report(
    kin: Any, q: np.ndarray, spec: Mapping[str, Any], ground: Any
) -> dict[str, Any]:
    """Receipt block for club sole height at address."""
    height_m = club_sole_height_m(kin, q, spec, ground)
    if height_m is None:
        return {"available": False, "reason": "spec has no club body"}
    report: dict[str, Any] = {
        "available": True,
        "measurement_point": "club_body_origin",
        "height_above_ground_m": height_m,
        "tolerance_m": CLUB_SOLE_GROUND_TOLERANCE_M,
        "within_tolerance": height_m <= CLUB_SOLE_GROUND_TOLERANCE_M,
    }
    sole_point = document_sole_point_m(spec)
    if sole_point is None:  # no stated sole: the club-body origin (#12969)
        return report
    _, body = cft.require_club_assembly(spec)
    rotation, origin = kin.body_poses(np.asarray(q, dtype=float), [body])[body]
    centre = origin + rotation @ np.array([0.0, 0.0, HEAD_HEIGHT_M])
    report["measurement_point"] = "club_sole_point"  # the stated sole (#15296)
    report["sole_point_m"] = list(sole_point)
    for key, point in (("head_centre", centre), ("club_body_origin", origin)):
        height = cft.sole_height_above_ground_m(point, ground)
        report[f"{key}_height_above_ground_m"] = height
    return report


def assert_club_sole_at_ground(
    kin: Any, q: np.ndarray, spec: Mapping[str, Any], ground: Any
) -> None:
    """DbC: the address pose rests the club sole on the ground within tolerance."""
    report = club_sole_report(kin, q, spec, ground)
    if not report.get("available"):
        return
    height_m = float(report["height_above_ground_m"])
    if height_m > CLUB_SOLE_GROUND_TOLERANCE_M:
        raise ValueError(
            "club sole is "
            f"{height_m * 1e3:.1f} mm above ground; "
            f"limit is {CLUB_SOLE_GROUND_TOLERANCE_M * 1e3:.1f} mm"
        )
