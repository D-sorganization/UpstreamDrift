"""Club sole contact at the fitted address pose (#12969)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from src.shared.python.motion_matching import club_face_target as cft
from src.shared.python.motion_matching.club_models import (
    HEAD_HEIGHT_M,
    document_sole_point_m,
)
from src.shared.python.motion_matching.pipeline.constants import (
    CLUB_SOLE_GROUND_TOLERANCE_M,
    DRIVER_SOLE_CLEARANCE_MAX_M,
    DRIVER_SOLE_CLEARANCE_MIN_M,
    DRIVER_SOLE_CLEARANCE_TARGET_M,
)
from src.shared.python.motion_matching.tour_capture_contract import MARKER_SEGMENTS


DRIVER_CLUB_NAME = "driver"


def lane_has_club_markers(labels: tuple[str, ...] | list[str]) -> bool:
    """True when the capture lane tracks at least one club marker."""
    club = set(MARKER_SEGMENTS["club"])
    return any(label in club for label in labels)


def club_is_driver(spec: Mapping[str, Any]) -> bool:
    """True when ``spec``'s club body is a driver (#16386)."""
    club = spec.get("club")
    return isinstance(club, Mapping) and club.get("name") == DRIVER_CLUB_NAME


def driver_sole_clearance_band_m(
    spec: Mapping[str, Any],
) -> tuple[float, float] | None:
    """Acceptable driver sole height band, or ``None`` for every other club."""
    if not club_is_driver(spec):
        return None
    return (DRIVER_SOLE_CLEARANCE_MIN_M, DRIVER_SOLE_CLEARANCE_MAX_M)


def driver_sole_clearance_target_m(spec: Mapping[str, Any]) -> float:
    """IK sole clearance target: the band's middle for a driver, else zero."""
    return DRIVER_SOLE_CLEARANCE_TARGET_M if club_is_driver(spec) else 0.0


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


def assert_driver_sole_clearance(
    kin: Any, q: np.ndarray, spec: Mapping[str, Any], ground: Any
) -> None:
    """DbC: a driver address sole hovers inside the 5-15 mm band (#16386)."""
    band = driver_sole_clearance_band_m(spec)
    if band is None:
        return
    height_m = club_sole_height_m(kin, q, spec, ground)
    if height_m is None:  # no club body: nothing to police
        return
    low, high = band
    if not low <= height_m <= high:
        raise ValueError(
            f"driver sole is {height_m * 1e3:.1f} mm above ground; "
            f"the band is {low * 1e3:.1f}-{high * 1e3:.1f} mm"
        )
