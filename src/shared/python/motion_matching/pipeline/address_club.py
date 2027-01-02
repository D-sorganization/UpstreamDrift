"""Club sole contact at the fitted address pose (#12969)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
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
    TRACKING_CUTOFF_HZ,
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


def ground_floating_iron(
    track: np.ndarray,
    times: np.ndarray,
    address: np.ndarray,
    tee_height: Callable[[np.ndarray], float],
) -> np.ndarray:
    """Recover a floating iron from its sole-constrained calibration before replay."""
    from scipy.optimize import brentq

    from src.shared.python.model_appearance.ball import MAX_TEE_HEIGHT_M

    if (
        track.ndim != 2
        or address.shape != track.shape[1:]
        or times.shape != (len(track),)
    ):
        raise ValueError("address and times must match tracking columns and rows")
    if not len(times) or not np.all(np.diff(times) > 0):
        raise ValueError("expected increasing tracking times")
    if not np.isfinite(times).all() or not np.isfinite(address).all():
        raise ValueError("address and times must be finite")
    if tee_height(track[0]) <= MAX_TEE_HEIGHT_M:
        return track
    # Foot preload can put the calibrated face slightly below ball height.
    # Find the grounded pose along the return to the tracking reference.
    if tee_height(address) < 0:
        delta = track[0] - address
        fraction = brentq(lambda x: tee_height(address + x * delta), 0, 1)
        address = address + fraction * delta
    # A quintic taper preserves endpoint velocity and acceleration, and
    # vanishes after one period of the tracking low-pass cutoff.
    u = np.clip((times - times[0]) * TRACKING_CUTOFF_HZ, 0, 1)
    weight = 1 - u**3 * (10 - 15 * u + 6 * u**2)
    return track + weight[:, None] * (address - track[0])


def iron_tracking_address(
    track: np.ndarray,
    lane: Any,
    sim: Any,
    kin: Any,
    spec: Mapping[str, Any],
    address: np.ndarray,
    report: dict[str, Any],
) -> np.ndarray:
    """Evaluate the iron face after the same foot preload used in replay."""
    from src.shared.python.model_appearance.ball import address_tee_height_m
    from src.shared.python.motion_matching.full_body_forward_dynamics import (
        preload_feet,
    )

    club = spec.get("club")
    if not isinstance(club, Mapping) or club.get("name") != "iron7":
        return track

    def tee_height(q: np.ndarray) -> float:
        loaded = preload_feet(sim, q)
        centre = cft.model_face_centres(kin, loaded[None, :], spec)[0]
        return address_tee_height_m(centre, lane.ground.height_m)

    fixed = ground_floating_iron(track, lane.times, address, tee_height)
    if fixed is not track:
        report["tracking_address"] = {
            "original_tee_m": tee_height(track[0]),
            "restored_tee_m": tee_height(fixed[0]),
            "blend_duration_s": 1 / TRACKING_CUTOFF_HZ,
        }
    return fixed


def seated_iron_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Seat the selected mirrored 7-iron grip before solving the address.

    Preserve capture-fitted and already revised models. The stored trail
    Euler triple is mirrored, whereas GripSpec takes anatomical golf angles.
    """
    from src.shared.python.motion_matching.execution.hand_anatomy_zero import (
        zero_wrists_on_hand_anatomy,
    )
    from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
        apply_skinned_hand_wrists,
    )
    from src.shared.python.motion_matching.grip_contract import (
        GripSpec,
        HandAngles,
        grip_spec_to_physical,
        hand_to_euler,
        trail_grip_euler,
    )

    subject = spec.get("subject", {})
    if (spec.get("club") or {}).get("name") != "iron7" or subject.get(
        "grip_config"
    ) is not None:
        return spec
    selected = HandAngles(15, 40, 0)
    lead = hand_to_euler(selected)
    expected = {"L": lead, "R": trail_grip_euler(lead, selected.alpha_deg)}
    recorded = subject.get("grip_rotation_deg", {})
    if not all(
        side in recorded and np.allclose(recorded[side], target, rtol=0, atol=1e-9)
        for side, target in expected.items()
    ):
        return spec
    grip = GripSpec(lead=selected, trail=selected)
    configured = {
        **spec,
        "subject": {**subject, "grip_config": grip_spec_to_physical(grip)},
    }
    seated = apply_skinned_hand_wrists(configured)
    seated["subject"]["body_visual_backend"] = "skinned_cc0"
    seated["provenance"] += "; wrist zero from seated hand anatomy (#18390)"
    return zero_wrists_on_hand_anatomy(seated)
