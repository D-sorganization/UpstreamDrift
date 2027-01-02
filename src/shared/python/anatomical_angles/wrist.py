"""Wrist and forearm anatomical angles from calibrated segment frames.

Conventions (Wu et al. 2005, ISB part II, section 4.3 and 3.4.1)
----------------------------------------------------------------
* Wrist: radius frame to third-metacarpal (hand) frame, Cardan ``ZXY``
  (profile ``isb_wrist``): flexion about the radius Z, ulnar deviation about
  the floating axis, and a *third* angle about the hand long axis. That third
  angle is a wrist axial rotation; it is NOT forearm pronation.
* Forearm pronation/supination: humerus to forearm, ISB elbow ``ZXY``
  (profile ``isb_elbow``), third angle. Elbow frames differ from the wrist
  frames, so pronation is reported as its own series.
* Per-side frames. Both sides use the proper frame ``X`` volar, ``Y`` proximal,
  ``Z = X x Y`` (radial on the right, ulnar on the left). Raw Cardan angles of
  the left side flip sign for the second and third components; the
  :data:`SIDE_SIGN` table maps them back to anatomical senses so a mirrored
  motion gives identical values: flexion, ulnar deviation and pronation are
  positive on both sides.
* Singularities. At ``|second angle| = 90 deg`` the first and third angles are
  indeterminate: those components are NaN with a reason; the second remains.
* Conditioning. The first and third Cardan angles amplify errors by about
  ``1 / cos(ulnar)`` (2x at 60 deg). :func:`ill_conditioned_frames` flags
  frames at or beyond :data:`ILL_CONDITIONED_ULNAR_DEG`; the flag is
  diagnostic only and never clamps or smooths the reported angles (#18545).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.joint_conventions import (
    AnatomicalFrame,
    anatomical_joint_angles,
)

Side = Literal["L", "R"]
#: Wrist angles come from a fitted grip rotation, not measured hand anatomy.
OBSERVABILITY = "fitted_grip_rotation"
#: Raw ZXY components -> anatomical-sign components, per side (see module doc).
SIDE_SIGN: dict[str, np.ndarray] = {
    "R": np.array([1.0, 1.0, 1.0]),
    "L": np.array([1.0, -1.0, -1.0]),
}
_GIMBAL = "gimbal lock: {} indeterminate when |{}| = 90 deg"
#: ``|ulnar deviation|`` at which the Cardan ZXY amplification of flexion and
#: the third angle reaches 2x (``1 / cos(60 deg)``); frames at or beyond it are
#: flagged ill-conditioned (#18545).
ILL_CONDITIONED_ULNAR_DEG = 60.0


def conditioning_amplification(ulnar_deviation_rad: object) -> np.ndarray:
    """Error amplification ``1 / |cos(ulnar)|`` of the first and third ZXY angles.

    Precondition: ``ulnar_deviation_rad`` is numeric, in radians. Postcondition:
    a new array ``>= 1`` for finite ``|ulnar| < 90 deg``, ``inf`` at 90 deg, and
    NaN where the input is NaN; the input is never modified. The read-out is
    diagnostic: angles are not divided by this factor (#18545).
    """
    ulnar = np.asarray(ulnar_deviation_rad, dtype=float)
    return 1.0 / np.abs(np.cos(ulnar))


def ill_conditioned_frames(
    ulnar_deviation_rad: object, limit_deg: float = ILL_CONDITIONED_ULNAR_DEG
) -> np.ndarray:
    """Boolean mask of frames whose ZXY read-out is ill-conditioned (#18545).

    Preconditions: ``limit_deg`` is a non-bool number in ``(0, 90]``;
    ``ulnar_deviation_rad`` is numeric, in radians. Postcondition: a bool array
    of the same shape, True where ``|ulnar| >= limit_deg`` or the ulnar angle
    is non-finite. The angles are never clamped or smoothed.
    """
    if isinstance(limit_deg, (bool, np.bool_)) or not isinstance(
        limit_deg, (int, float, np.number)
    ):
        raise TypeError(f"limit_deg must be numeric, not {type(limit_deg).__name__}")
    limit = float(limit_deg)
    if not (0.0 < limit <= 90.0):
        raise ValueError(f"limit_deg must be in (0, 90], got {limit_deg!r}")
    ulnar = np.asarray(ulnar_deviation_rad, dtype=float)
    return np.asarray(~np.isfinite(ulnar) | (np.abs(ulnar) >= np.deg2rad(limit)))


def check_side(side: object) -> str:
    """``side`` if ``"L"`` or ``"R"``; ``ValueError`` otherwise."""
    if side not in SIDE_SIGN:
        raise ValueError(f"side must be 'L' or 'R', got {side!r}")
    return str(side)


def check_receipt(receipt_path: object) -> str:
    """Non-empty receipt path; ``ValueError`` otherwise."""
    if not isinstance(receipt_path, str) or not receipt_path.strip():
        raise ValueError("a receipt_path is required for model-estimated angles")
    return receipt_path


@dataclass(frozen=True)
class _Decomposed:
    angles: np.ndarray  # (N, 3) rad, anatomical sign, NaN where indeterminate
    reasons: tuple[np.ndarray, np.ndarray, np.ndarray]
    relative: np.ndarray  # (N, 3, 3)


def _decompose(
    proximal: AnatomicalFrame,
    distal: AnatomicalFrame,
    profile: str,
    side: str,
    names: tuple[str, str, str],
) -> _Decomposed:
    """Relative rotation -> ISB profile angles, side-signed, singular -> NaN."""
    try:  # a single fixed frame broadcasts against a series
        rel = np.swapaxes(proximal.rotation_world, -1, -2) @ distal.rotation_world
    except ValueError as exc:
        raise ValueError("proximal and distal frame shapes must match") from exc
    rel = rel.reshape(-1, 3, 3)
    result = anatomical_joint_angles(rel, profile)
    angles = np.array(result.values, dtype=float).reshape(-1, 3) * SIDE_SIGN[side]
    singular = np.asarray(result.singular, dtype=bool).reshape(-1)
    reasons = tuple(np.full(len(angles), "", dtype=object) for _ in range(3))
    for k in (0, 2):
        angles[singular, k] = np.nan
        reasons[k][singular] = _GIMBAL.format(names[k], names[1])
    return _Decomposed(angles, reasons, rel)  # type: ignore[arg-type]


def decompose_relative(
    relative_rotation: object, profile: str, side: str
) -> tuple[np.ndarray, np.ndarray]:
    """``(angles_rad, singular)`` of ``(N, 3, 3)`` relative rotations.

    Used by the golf-term registry, which receives the relative rotation
    directly. Indeterminate components are NaN, never zero.
    """
    check_side(side)
    rel = np.asarray(relative_rotation, dtype=float)
    origin = np.zeros(rel.shape[:-2] + (3,))
    ident = AnatomicalFrame(np.broadcast_to(np.eye(3), rel.shape), origin, "rel")
    frame = AnatomicalFrame(rel, origin, "rel")
    d = _decompose(ident, frame, profile, side, ("a", "b", "c"))
    singular = np.array([bool(r) for r in d.reasons[0]])
    return d.angles, singular


@dataclass(frozen=True)
class WristAngles:
    """Wrist series (radians; ``*_deg`` properties give degrees).

    ``flexion`` positive = flexion; ``ulnar_deviation`` positive = ulnar;
    ``axial_rotation`` is the third wrist angle about the hand long axis,
    positive in the pronation sense. ``reasons[name][i]`` is empty for a valid
    sample, else why it is NaN. ``observability`` and ``receipt_path`` travel
    with the series.
    """

    flexion_rad: np.ndarray
    ulnar_deviation_rad: np.ndarray
    axial_rotation_rad: np.ndarray
    reasons: dict[str, np.ndarray]
    side: str
    receipt_path: str
    calibration: tuple[str, str]
    observability: str = field(default=OBSERVABILITY)

    @property
    def flexion_deg(self) -> np.ndarray:
        """Return wrist flexion in degrees, preserving indeterminate NaNs."""
        return np.rad2deg(self.flexion_rad)

    @property
    def ulnar_deviation_deg(self) -> np.ndarray:
        """Return ulnar deviation in degrees, preserving indeterminate NaNs."""
        return np.rad2deg(self.ulnar_deviation_rad)

    @property
    def axial_rotation_deg(self) -> np.ndarray:
        """Return wrist axial rotation in degrees, preserving indeterminate NaNs."""
        return np.rad2deg(self.axial_rotation_rad)

    @property
    def ill_conditioned(self) -> np.ndarray:
        """Per-sample flag: True where ``|ulnar| >= 60 deg`` (#18545).

        Diagnostic only; flexion, ulnar deviation and axial rotation are
        reported unmodified alongside the flag.
        """
        return ill_conditioned_frames(self.ulnar_deviation_rad)


@dataclass(frozen=True)
class ForearmAngles:
    """Elbow-profile series: flexion, carrying angle and forearm pronation."""

    flexion_rad: np.ndarray
    carrying_angle_rad: np.ndarray
    pronation_rad: np.ndarray
    reasons: dict[str, np.ndarray]
    side: str
    receipt_path: str
    calibration: tuple[str, str]
    observability: str = field(default=OBSERVABILITY)

    @property
    def pronation_deg(self) -> np.ndarray:
        """Return forearm pronation in degrees, preserving indeterminate NaNs."""
        return np.rad2deg(self.pronation_rad)


@dataclass(frozen=True)
class WristForearm:
    """Wrist and forearm series reported side by side, never merged."""

    wrist: WristAngles
    forearm: ForearmAngles


def wrist_angles(
    radius: AnatomicalFrame,
    hand: AnatomicalFrame,
    side: str,
    *,
    receipt_path: str,
) -> WristAngles:
    """Wrist angles of ``hand`` in ``radius`` for ``side``.

    Preconditions: both frames are Wu wrist frames (see :func:`wu_wrist_frame`)
    of equal batch shape; ``side`` is ``"L"``/``"R"``; ``receipt_path`` names
    the fit receipt. Postcondition: three arrays of equal length with NaN (and
    a reason) only for the indeterminate components of a singular sample.
    """
    check_side(side)
    check_receipt(receipt_path)
    d = _decompose(
        radius, hand, "isb_wrist", side, ("flexion", "ulnar_deviation", "axial")
    )
    names = ("flexion", "ulnar_deviation", "axial_rotation")
    return WristAngles(
        d.angles[:, 0].copy(),
        d.angles[:, 1].copy(),
        d.angles[:, 2].copy(),
        dict(zip(names, d.reasons, strict=True)),
        side,
        receipt_path,
        (radius.calibration_id, hand.calibration_id),
    )


def forearm_pronation(
    humerus: AnatomicalFrame,
    forearm: AnatomicalFrame,
    side: str,
    *,
    receipt_path: str,
) -> ForearmAngles:
    """Forearm pronation (ISB elbow third angle) of ``forearm`` in ``humerus``.

    Elbow frames are the ISB elbow frames (X anterior, Y proximal, Z right at
    the neutral pose, same axes both sides); left-side signs follow
    :data:`SIDE_SIGN`. Reported separately from the wrist's third angle.
    """
    check_side(side)
    check_receipt(receipt_path)
    d = _decompose(humerus, forearm, "isb_elbow", side, ("flexion", "carrying", "pro"))
    names = ("flexion", "carrying_angle", "pronation")
    return ForearmAngles(
        d.angles[:, 0].copy(),
        d.angles[:, 1].copy(),
        d.angles[:, 2].copy(),
        dict(zip(names, d.reasons, strict=True)),
        side,
        receipt_path,
        (humerus.calibration_id, forearm.calibration_id),
    )


def wrist_forearm_angles(
    humerus: AnatomicalFrame,
    forearm: AnatomicalFrame,
    hand: AnatomicalFrame,
    side: str,
    *,
    receipt_path: str,
    radius: AnatomicalFrame | None = None,
) -> WristForearm:
    """Wrist (radius -> hand) and forearm pronation (humerus -> forearm).

    ``radius`` defaults to ``forearm`` when the forearm and radius frames are
    the same calibrated segment.
    """
    return WristForearm(
        wrist_angles(
            forearm if radius is None else radius,
            hand,
            side,
            receipt_path=receipt_path,
        ),
        forearm_pronation(humerus, forearm, side, receipt_path=receipt_path),
    )


def reconstruct_wrist_rotation(angles: WristAngles) -> np.ndarray:
    """Relative rotations ``(N, 3, 3)`` rebuilt from a finite wrist series.

    ``ValueError`` when any component is NaN: an indeterminate sample cannot be
    reconstructed from its angles.
    """
    a = np.column_stack(
        [angles.flexion_rad, angles.ulnar_deviation_rad, angles.axial_rotation_rad]
    )
    if np.isnan(a).any():
        raise ValueError("cannot reconstruct a rotation from NaN components")
    raw = a * SIDE_SIGN[angles.side]
    return np.asarray(Rotation.from_euler("ZXY", raw).as_matrix())


def wu_wrist_frame(
    side: str,
    volar_world: object,
    proximal_world: object,
    origin_world: object,
    calibration_id: str,
) -> AnatomicalFrame:
    """Proper Wu wrist frame from the segment's volar and proximal directions.

    ``X`` = volar, ``Y`` = proximal (orthogonalised against ``X``),
    ``Z = X x Y``: radial on the right, ulnar on the left. Calibration
    directions come from the landmark/neutral-pose calibration, not from engine
    body axes. ``ValueError`` for zero or parallel directions.
    """
    check_side(side)
    x = np.asarray(volar_world, dtype=float)
    y = np.asarray(proximal_world, dtype=float)
    if np.linalg.norm(x) < 1e-9 or np.linalg.norm(y) < 1e-9:
        raise ValueError("volar and proximal directions must be nonzero")
    x = x / np.linalg.norm(x)
    y = y - float(x @ y) * x
    if np.linalg.norm(y) < 1e-6:
        raise ValueError("volar and proximal directions must not be parallel")
    y = y / np.linalg.norm(y)
    rot = np.column_stack([x, y, np.cross(x, y)])
    return AnatomicalFrame(rot, np.asarray(origin_world, float), calibration_id)


@dataclass(frozen=True)
class LandmarkWrist:
    """One paired-landmark sample and independent diagnostic flags."""

    angles: WristAngles
    centre_error_m: float
    range_flag: bool
    coupled_q: float | None = None

    @property
    def centre_flag(self) -> bool:
        """Return whether the independent hinge offset exceeds 10 millimetres."""
        return self.centre_error_m > 0.010


def landmark_wrist(
    side: str,
    *,
    elbow: object,
    radial: object,
    ulnar: object,
    index: object,
    little: object,
    hinge: object,
    receipt_path: str,
) -> LandmarkWrist:
    """Read one world-space sample in metres. See docs/motion_pipeline/rw3_wrist.md.

    Require elbow midpoint, paired styloids, index and little metacarpal
    heads and an independently located model hinge. A grip is insufficient.
    """
    from dataclasses import replace

    from .wrist_rom import evaluate_rom, wrist_array

    sign = SIDE_SIGN[check_side(side)][1]
    points = [
        wrist_array(p, "landmark") for p in (elbow, radial, ulnar, index, little, hinge)
    ]
    if any(p.shape != (3,) for p in points):
        raise ValueError("Expected world XYZ for each landmark")
    e, r, u, i, pinky, pivot = points
    centre = (r + u) / 2

    def frame(y: np.ndarray, across: np.ndarray, name: str) -> AnatomicalFrame:
        # Cross proximal with anatomical right to obtain volar.
        return wu_wrist_frame(side, np.cross(y, sign * across), y, centre, name)

    radius = frame(e - centre, r - u, "styloids")
    hand = frame(centre - (i + pinky) / 2, i - pinky, "metacarpals")
    result = wrist_angles(radius, hand, side, receipt_path=receipt_path)
    # #17982 uses radial positive. Its third column is forearm pronation,
    # which cannot be inferred from the third wrist angle.
    flex, radial_dev = result.flexion_rad[0], -result.ulnar_deviation_rad[0]
    # A singular frame has no defined ellipse score. Only the first two
    # columns enter q, and we never report or test a pronation estimate.
    q = None
    flagged = True
    if np.isfinite([flex, radial_dev]).all():
        rom = evaluate_rom(np.array([[flex, radial_dev, 0.0]]))
        q = float(rom.q[0])
        flagged = bool(q > 1 or np.any(rom.axis_excess_deg[0, :2] > 0))
    return LandmarkWrist(
        replace(result, observability="paired_landmarks"),
        float(np.linalg.norm(pivot - centre)),
        flagged,
        q,
    )
