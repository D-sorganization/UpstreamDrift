"""Engine-neutral helpers and QC for a swing worn by a Necromatcher legend.

A legend's swing is solved from that golfer's swing profile
(``golfer_swing_schema``), whose ``evidence_tier`` and ``sources`` say what backs
it; it is not a motion capture of the golfer. ``SOURCE_SWING`` is the anonymous
C3D_TA_Driver capture (500 Hz, tests/fixtures/club_face), never a legend's own
swing, so no golfer without a profile falls back to it.
"""

from __future__ import annotations

from itertools import pairwise
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np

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


def detect_swing_keyframes(clubhead_xyz: np.ndarray, dt: float) -> dict[str, int]:
    """Five QC keyframes measured from the clubhead path, in swing order.

    Address is the static first frame; impact is peak clubhead speed; top is
    the slowest frame of the raised half of the backswing; early downswing is
    the first frame after the top a quarter of the way down to impact height;
    follow-through is the highest clubhead after impact.
    """
    xyz = np.asarray(clubhead_xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 10:
        raise ValueError(f"clubhead path must be N x 3 with N >= 10, got {xyz.shape}")
    if not dt > 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    speed = np.linalg.norm(np.gradient(xyz, dt, axis=0), axis=1)
    if speed[0] > ADDRESS_MAX_SPEED_MPS:
        raise ValueError(f"address is not static: {speed[0]:.2f} m/s at frame 0")
    z = xyz[:, 2]
    impact = int(np.argmax(speed))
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
) -> dict[str, Any]:
    """Automated half of the five-keyframe QC; a reviewer still inspects stills."""
    idx = [keyframes[k] for k in KEYFRAMES]
    pose_gap = np.linalg.norm(np.diff(q[idx], axis=0), axis=1).tolist()
    club_gap = np.linalg.norm(np.diff(clubhead_xyz[idx], axis=0), axis=1).tolist()
    grip = {k: float(closure_mm[k]) for k in KEYFRAMES}
    feet = {k: float(min_foot_z_m[k]) for k in KEYFRAMES}
    distinct = min(pose_gap) >= MIN_POSE_SEPARATION_RAD
    distinct &= min(club_gap) >= MIN_CLUBHEAD_SEPARATION_M
    worst_grip, lowest_foot = max(grip.values()), min(feet.values())
    checks = {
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
    biomechanics: dict[str, Any] = field(default_factory=dict)

    def keyframe_qc(self) -> dict[str, Any]:
        """Automated five-keyframe QC of this replay."""
        return evaluate_keyframe_qc(
            q=self.qpos,
            keyframes=self.keyframes,
            clubhead_xyz=self.clubhead_xyz,
            closure_mm=self.closure_mm,
            min_foot_z_m=self.min_foot_z_m,
        )
