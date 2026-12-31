"""Engine-neutral helpers and QC for a swing worn by a Necromatcher legend.

A legend's swing is solved from that golfer's swing profile
(``golfer_swing_schema``), whose ``evidence_tier`` and ``sources`` say what backs
it; it is not a motion capture of the golfer. The solver bends the downswing so
the club face strikes the declared ball: contact position, face angle and speed
at impact are constructed, not measured, and a swing that misses is refused.
``SOURCE_SWING`` is the anonymous C3D_TA_Driver capture (500 Hz,
tests/fixtures/club_face), never a legend's own swing, so no golfer without a
profile falls back to it.
"""

from __future__ import annotations

from itertools import pairwise
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np

from src.shared.python.impact.swept_contact import (
    FaceSample,
    SweptContact,
    Vector,
    sweep_face_ball_contact,
)
from src.shared.python.model_appearance.ball import BALL_RADIUS_M

REPO = Path(__file__).resolve().parents[4]
KEYFRAMES: Final = ("address", "top", "early_downswing", "impact", "follow_through")
SOURCE_SPEC: Final = "tests/fixtures/club_face/spec_driver.json"
SOURCE_SWING: Final = "tests/fixtures/club_face/swing_q_driver.npz"
SOURCE_DT_S: Final = 0.002
SOURCE_STATURE_M: Final = 1.71  # subject.stature_m of SOURCE_SPEC
CLUBHEAD_BODY: Final = (
    "solid_reference:GolfSwing3D_Kinetic/Club/Clubface Vector/Shaft Link 3"
)
CLOSURE_SITES: Final = ("native_closure_a", "native_closure_b")
TRAIL_ARM: Final = (
    "RScapInputX", "RScapInputY", "RSInputX", "RSInputY", "RSInputZ",
    "REInput", "RFInput", "RWInputX", "RWInputY",
)  # fmt: skip
FOOT_SITES: Final = tuple(
    f"contact_site_{p}_{s}" for s in "lr" for p in ("heel", "forefoot", "toe")
)
_ARCHIVES: Final = "assets/player_models/"
LEGEND_MODELS: Final = {
    "tiger_woods": (_ARCHIVES + "player-models.zip", "sized/tiger_woods/"),
    "bobby_jones": (_ARCHIVES + "legends/legends-models.zip", "sized/bobby_jones/"),
}
ADDRESS_MAX_SPEED_MPS: Final = 0.5
MIN_POSE_SEPARATION_RAD: Final = 0.5
MIN_CLUBHEAD_SEPARATION_M: Final = 0.25
MAX_CLOSURE_MM: Final = 5.0
MIN_FOOT_Z_M: Final = -0.03
MAX_IMPACT_GAP_MM: Final = 5.0  # face to ball surface
MAX_STRIKE_OFFSET_MM: Final = 10.0  # ball centre line to face centre
FRAME_TIME_TOLERANCE_S: Final = 1e-9  # float rounding when matching frame times


class BallMissError(ValueError):
    """Raised when a solved swing does not strike its declared ball."""


@dataclass(frozen=True)
class FaceStrike:
    """The face relative to the ball in one pose."""

    gap_mm: float  # signed along the face normal: negative inside or behind
    offset_mm: float  # ball centre line to face centre
    closing_speed_mps: float  # face speed along its own normal

    @classmethod
    def measure(
        cls,
        ball: np.ndarray,
        centre: np.ndarray,
        normal: np.ndarray,
        velocity: np.ndarray,
    ) -> FaceStrike:
        """Read a face pose (SI, unit ``normal``) moving at ``velocity``."""
        to_ball = ball - centre
        ahead = float(to_ball @ normal)
        return cls(
            gap_mm=1000.0 * (ahead - BALL_RADIUS_M),
            offset_mm=1000.0 * float(np.linalg.norm(to_ball - ahead * normal)),
            closing_speed_mps=float(velocity @ normal),
        )

    def is_square_hit(self) -> bool:
        """True for a near-centre front-face strike closing on the ball."""
        return (
            abs(self.gap_mm) <= MAX_IMPACT_GAP_MM
            and self.offset_mm <= MAX_STRIKE_OFFSET_MM
            and self.closing_speed_mps > 0.0
        )


@dataclass(frozen=True)
class BallContact:
    """First face/ball contact, and the frame that displays it.

    Contact usually falls between frames, so ``swept`` (the pose at ``time_s``)
    and ``displayed`` (the pose on ``frame``) differ, and both must be a strike.
    """

    frame: int
    time_s: float
    swept: FaceStrike
    displayed: FaceStrike

    @property
    def closing_speed_mps(self) -> float:
        """Closing speed at the moment of contact."""
        return self.swept.closing_speed_mps

    def check(self) -> dict[str, Any]:
        """QC record; passes only when both poses strike the ball."""
        passed = self.swept.is_square_hit() and self.displayed.is_square_hit()
        return {"passed": passed, **asdict(self)}


def _first_contact(samples: Sequence[FaceSample], ball: np.ndarray) -> SweptContact:
    for before, after in pairwise(samples):
        contact = sweep_face_ball_contact(before, after, ball_centre_m=ball)
        if contact is not None:
            return contact
    raise BallMissError(f"the club face never reaches the ball at {ball.tolist()}")


def locate_ball_contact(
    times_s: np.ndarray,
    face_centres_m: np.ndarray,
    face_normals: np.ndarray,
    *,
    ball_m: Vector,
    dt: float,
) -> BallContact:
    """First face/ball contact on a downswing face path, on the ``dt`` frame grid.

    ``times_s`` count from frame 0 and must include every frame time in their
    range. Raises ``ValueError`` when ``dt`` is not positive or the frame
    nearest the contact was not sampled, and ``BallMissError`` when the face
    never touches the ball or :meth:`BallContact.check` fails.
    """
    if not dt > 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    ball = np.asarray(ball_m, dtype=float)
    samples = [
        FaceSample(float(t), c, n, MAX_STRIKE_OFFSET_MM / 1000.0)
        for t, c, n in zip(times_s, face_centres_m, face_normals, strict=True)
    ]
    first = _first_contact(samples, ball)
    frame = round(first.time_s / dt)
    k = int(np.argmin(np.abs(np.asarray(times_s) - frame * dt)))
    shown = samples[k]
    if abs(shown.time_s - frame * dt) > FRAME_TIME_TOLERANCE_S:
        raise ValueError(f"no sample at frame {frame} ({frame * dt:.6f} s)")
    velocities = np.gradient(np.asarray(face_centres_m), times_s, axis=0)
    contact = BallContact(
        frame=frame,
        time_s=first.time_s,
        swept=FaceStrike.measure(
            ball, first.face_centre_m, first.face_normal_m, first.face_velocity_mps
        ),
        displayed=FaceStrike.measure(
            ball, shown.face_centre_m, shown.face_normal_m, velocities[k]
        ),
    )
    if not contact.check()["passed"]:
        raise BallMissError(f"the club does not strike the declared ball: {contact}")
    return contact


def detect_swing_keyframes(
    clubhead_xyz: np.ndarray, dt: float, *, impact: int
) -> dict[str, int]:
    """Five QC keyframes measured from the clubhead path, in swing order.

    Address is the static first frame; ``impact`` is the simulated ball-contact
    frame (:func:`locate_ball_contact`), never inferred from speed; top is
    the slowest frame of the raised half of the backswing; early downswing is
    the first frame after the top a quarter of the way down to impact height;
    follow-through is the highest clubhead after impact.
    """
    xyz = np.asarray(clubhead_xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 10:
        raise ValueError(f"clubhead path must be N x 3 with N >= 10, got {xyz.shape}")
    if not dt > 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    if not 0 <= impact < len(xyz):
        raise ValueError(f"impact frame {impact} is outside the {len(xyz)} frames")
    speed = np.linalg.norm(np.gradient(xyz, dt, axis=0), axis=1)
    if speed[0] > ADDRESS_MAX_SPEED_MPS:
        raise ValueError(f"address is not static: {speed[0]:.2f} m/s at frame 0")
    z = xyz[:, 2]
    raised = np.flatnonzero(z[:impact] > z[0] + 0.5 * (z[: impact + 1].max() - z[0]))
    if raised.size == 0:
        raise ValueError("no backswing rises above address before impact")
    top = int(raised[np.argmin(speed[raised])])
    drop = z[top] - 0.25 * (z[top] - z[impact])
    early = top + 1 + int(np.argmax(z[top + 1 : impact + 1] <= drop))
    frames = [0, top, early, impact, impact + int(np.argmax(z[impact:]))]
    if any(b <= a for a, b in pairwise(frames)):
        raise ValueError(f"keyframes out of swing order: {frames}")
    return dict(zip(KEYFRAMES, frames, strict=True))


def coordinate_addresses(
    qpos_address: Mapping[str, int], coordinate_order: Sequence[str]
) -> np.ndarray:
    """qpos addresses for each source coordinate; every name must exist."""
    missing = [n for n in coordinate_order if n not in qpos_address]
    if missing:
        raise ValueError(f"model lacks source coordinates: {', '.join(missing)}")
    return np.array([qpos_address[n] for n in coordinate_order], dtype=int)


def retarget_rows(
    q: np.ndarray,
    coordinate_order: Sequence[str],
    *,
    base_translation: Mapping[str, float],
    scale: float,
) -> np.ndarray:
    """Angles unchanged; root travel scaled about the legend's base root."""
    if not scale > 0.0:
        raise ValueError(f"stature scale must be positive, got {scale}")
    out = np.array(q, dtype=float, copy=True)
    for i, name in enumerate(coordinate_order):
        if name.startswith("Translation"):
            out[:, i] = base_translation[name] + scale * (out[:, i] - out[0, i])
    return out


def damped_least_squares_step(
    jac: np.ndarray, err: np.ndarray, damping: float
) -> np.ndarray:
    """dq minimising |err - J dq|^2 + damping^2 |dq|^2."""
    jjt = jac @ jac.T + damping**2 * np.eye(jac.shape[0])
    return jac.T @ np.linalg.solve(jjt, err)


def evaluate_keyframe_qc(
    *,
    q: np.ndarray,
    keyframes: Mapping[str, int],
    clubhead_xyz: np.ndarray,
    closure_mm: Mapping[str, float],
    min_foot_z_m: Mapping[str, float],
    contact: BallContact | None,
) -> dict[str, Any]:
    """Automated half of the five-keyframe QC; a reviewer still inspects stills.

    A swing with no contact, or one on another frame than the impact
    keyframe, fails ``ball_contact``.
    """
    idx = [keyframes[k] for k in KEYFRAMES]
    pose_gap = np.linalg.norm(np.diff(q[idx], axis=0), axis=1).tolist()
    club_gap = np.linalg.norm(np.diff(clubhead_xyz[idx], axis=0), axis=1).tolist()
    grip = {k: float(closure_mm[k]) for k in KEYFRAMES}
    feet = {k: float(min_foot_z_m[k]) for k in KEYFRAMES}
    distinct = min(pose_gap) >= MIN_POSE_SEPARATION_RAD
    distinct &= min(club_gap) >= MIN_CLUBHEAD_SEPARATION_M
    worst_grip, lowest_foot = max(grip.values()), min(feet.values())
    strike = contact.check() if contact is not None else {"passed": False}
    strike["passed"] &= contact is not None and contact.frame == keyframes["impact"]
    checks = {
        "ball_contact": strike,
        "distinct_poses": {"passed": distinct, "rad": pose_gap, "m": club_gap},
        "grip_closure": {"passed": worst_grip <= MAX_CLOSURE_MM, "mm": grip},
        "feet_above_ground": {"passed": lowest_foot >= MIN_FOOT_Z_M, "z_m": feet},
    }
    return {"passed": all(c["passed"] for c in checks.values()), "checks": checks}


class UnfittedGolferError(ValueError):
    """Raised when a golfer has no fitted swing profile (no silent fallback)."""


@dataclass(frozen=True)
class LegendSwingReplay:
    """A legend's swing: full qpos series plus per-keyframe model readings."""

    golfer: str
    model_xml: str
    qpos: np.ndarray
    clubhead_xyz: np.ndarray
    keyframes: dict[str, int]
    closure_mm: dict[str, float]
    min_foot_z_m: dict[str, float]
    max_closure_mm_all_frames: float
    stature_scale: float
    trajectory_sha256: str = ""
    dt_s: float = SOURCE_DT_S
    ball_position_m: tuple[float, float, float] | None = None
    contact: BallContact | None = None
    biomechanics: dict[str, Any] = field(default_factory=dict)

    def keyframe_qc(self) -> dict[str, Any]:
        """Automated five-keyframe QC of this replay."""
        return evaluate_keyframe_qc(
            q=self.qpos,
            keyframes=self.keyframes,
            clubhead_xyz=self.clubhead_xyz,
            closure_mm=self.closure_mm,
            min_foot_z_m=self.min_foot_z_m,
            contact=self.contact,
        )
