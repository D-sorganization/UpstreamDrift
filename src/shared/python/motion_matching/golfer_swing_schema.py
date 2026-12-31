"""Schema, loaders, clone detection, and scoring for Necromatcher swings."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Final

import numpy as np

from src.shared.python.motion_matching import legend_swing_replay as lsr

REPO = lsr.REPO
DEFAULT_SWING_CONFIG_DIR: Final = REPO / "src/config/necromatcher_swings"
# Stylized values someone wrote by hand: never calibrated, hybrid or measured.
AUTHORED_ESTIMATE: Final = "authored-estimate"
AUTHORED_ESTIMATE_NOTE: Final = (
    "Authored stylized estimate: swing values are not measured, calibrated or "
    "video-fitted, and the listed sources are background references only."
)
EVIDENCE_TIERS: Final = (
    "video-fitted",
    "biomechanics-calibrated",
    "hybrid",
    AUTHORED_ESTIMATE,
)
UnfittedGolferError = lsr.UnfittedGolferError


class CloneDetectedError(ValueError):
    """Raised when two golfer swings are identical or near-clone trajectories."""


class ProfileIdentityError(ValueError):
    """Raised when ``<slug>.json`` holds another golfer's profile."""


@dataclass(frozen=True)
class GolferSwingProfileV1:
    """Validated per-golfer biomechanics and timing profile (real seconds)."""

    golfer_slug: str
    display_name: str
    wave: int
    era: str
    club_id: str
    evidence_tier: str
    timing_uncertainty_ms: float
    sources: tuple[str, ...]
    unscored_observables: tuple[str, ...]
    address_hold_s: float
    backswing_duration_s: float
    transition_pause_s: float
    downswing_duration_s: float
    follow_through_duration_s: float
    stance_width_shoulder_ratio: float
    stance_open_deg: float
    address_spine_tilt_deg: float
    address_knee_flex_deg: float
    scapula_relax_offset_rad: float
    arm_extension_bias: float
    pelvis_turn_top_deg: float
    thorax_turn_top_deg: float
    lead_heel_lift_top_m: float
    transition_squat_m: float
    pelvis_slide_impact_m: float
    hand_height_top_offset_m: float
    shaft_plane_offset_deg: float
    trail_elbow_flare_top_deg: float
    lead_wrist_flexion_top_deg: float
    downswing_lag_deg: float
    release_rate: float
    finish_pelvis_turn_deg: float
    finish_spine_extension_deg: float
    finish_hand_height_offset_m: float
    tee_height_m: float
    reference_benchmarks: dict[str, dict[str, float]]
    dt_s: float = 0.004

    def __post_init__(self) -> None:
        if not self.golfer_slug.strip() or self.evidence_tier not in EVIDENCE_TIERS:
            raise ValueError(f"invalid slug or evidence_tier: {self.evidence_tier!r}")
        if min(self.dt_s, self.backswing_duration_s, self.downswing_duration_s, self.follow_through_duration_s) <= 0 or min(self.address_hold_s, self.transition_pause_s, self.lead_heel_lift_top_m, self.tee_height_m) < 0 or not (0.7 <= self.stance_width_shoulder_ratio <= 1.8):  # fmt: skip
            raise ValueError(f"invalid numeric field in {self.golfer_slug!r}")


@dataclass(frozen=True)
class SwingProfileSnapshot:
    """A validated profile and the SHA-256 of the exact bytes it was read from."""

    profile: GolferSwingProfileV1
    sha256: str


def load_golfer_swing_profile(slug: str, config_dir: Path | None = None) -> GolferSwingProfileV1:  # fmt: skip
    """The profile of :func:`load_golfer_swing_snapshot`, same contract."""
    return load_golfer_swing_snapshot(slug, config_dir).profile


def load_golfer_swing_snapshot(slug: str, config_dir: Path | None = None) -> SwingProfileSnapshot:  # fmt: skip
    """Read ``<slug>.json`` once and validate it.

    Raises ``UnfittedGolferError`` when the file is absent,
    ``ProfileIdentityError`` when its ``golfer_slug`` is not exactly ``slug``,
    and ``ValueError`` for any other schema fault.
    Postcondition: ``snapshot.profile.golfer_slug == slug``.
    """
    path = (config_dir or DEFAULT_SWING_CONFIG_DIR) / f"{slug}.json"
    if not path.is_file():
        raise UnfittedGolferError(f"no fitted swing profile for {slug!r} at {path}")
    content = path.read_bytes()
    raw = json.loads(content.decode("utf-8"))
    allowed = {f.name for f in fields(GolferSwingProfileV1)}
    if bad := (allowed - set(raw) - {"dt_s"}) | (set(raw) - allowed):
        raise ValueError(f"{slug!r} schema mismatch: {sorted(bad)}")
    if raw["golfer_slug"] != slug:
        raise ProfileIdentityError(f"{path} holds golfer {raw['golfer_slug']!r}, not {slug!r}")  # fmt: skip
    raw["sources"], raw["unscored_observables"] = tuple(raw["sources"]), tuple(raw["unscored_observables"])  # fmt: skip
    return SwingProfileSnapshot(GolferSwingProfileV1(**raw), hashlib.sha256(content).hexdigest())  # fmt: skip


def trajectory_sha256(qpos: np.ndarray) -> str:
    """Deterministic SHA-256 over the rounded float64 trajectory array."""
    arr = np.ascontiguousarray(np.round(np.asarray(qpos, dtype=np.float64), 9))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def phase_resample(series: np.ndarray, keyframes: Mapping[str, int], n_samples: int = 101) -> np.ndarray:  # fmt: skip
    """Piecewise-linear phase alignment across the 5 keyframes (comparison only)."""
    arr, knots = np.asarray(series, dtype=np.float64), np.array([keyframes[k] for k in lsr.KEYFRAMES], dtype=float)  # fmt: skip
    if np.any(np.diff(knots) <= 0):
        raise ValueError(f"keyframes must increase: {knots.tolist()}")
    src = np.interp(np.linspace(0, 1, n_samples), np.linspace(0, 1, len(knots)), knots)
    ax = np.arange(len(arr), dtype=np.float64)
    return np.interp(src, ax, arr) if arr.ndim == 1 else np.column_stack([np.interp(src, ax, arr[:, c]) for c in range(arr.shape[1])])  # fmt: skip


def detect_roster_clones(replays: Sequence[Any], *, min_joint_rms_deg: float = 3.5, max_club_corr: float = 0.992, min_club_rms_m: float = 0.04) -> dict[str, Any]:  # fmt: skip
    """Check all N*(N-1)/2 pairs for SHA-256, joint-angle, or club-path clones."""
    pairs: list[dict[str, Any]] = []
    for i in range(len(replays)):
        for j in range(i + 1, len(replays)):
            ri, rj = replays[i], replays[j]
            pair = (getattr(ri, "golfer", str(i)), getattr(rj, "golfer", str(j)))
            if trajectory_sha256(ri.qpos) == trajectory_sha256(rj.qpos):
                raise CloneDetectedError(f"identical sha256 for pair {pair}")
            qi, qj = phase_resample(ri.qpos, ri.keyframes), phase_resample(rj.qpos, rj.keyframes)  # fmt: skip
            d = min(qi.shape[1], qj.shape[1])
            jrms = float(np.degrees(np.sqrt(np.mean((qi[:, :d] - qj[:, :d]) ** 2))))
            ci, cj = phase_resample(ri.clubhead_xyz, ri.keyframes) / float(ri.stature_scale), phase_resample(rj.clubhead_xyz, rj.keyframes) / float(rj.stature_scale)  # fmt: skip
            fa, fb = ci.ravel() - ci.mean(), cj.ravel() - cj.mean()
            den = float(np.linalg.norm(fa) * np.linalg.norm(fb))
            corr, crms = (1.0 if den == 0.0 else float(np.dot(fa, fb) / den)), float(np.sqrt(np.mean(np.sum((ci - cj) ** 2, axis=1))))  # fmt: skip
            if jrms < min_joint_rms_deg:
                raise CloneDetectedError(f"{pair} joint_rms={jrms:.2f} deg")
            if corr > max_club_corr and crms < min_club_rms_m:
                raise CloneDetectedError(f"{pair} club corr={corr:.4f} rms={crms:.4f}")
            pairs.append({"pair": pair, "joint_rms_deg": jrms, "club_corr": corr, "club_rms_m": crms})  # fmt: skip
    vals = [p["joint_rms_deg"] for p in pairs]
    return {"pair_count": len(pairs), "min_joint_rms_deg": float(min(vals)) if vals else 0.0, "median_joint_rms_deg": float(np.median(vals)) if vals else 0.0, "max_joint_rms_deg": float(max(vals)) if vals else 0.0, "pairs": pairs}  # fmt: skip


def score_vs_generic_baseline(fitted_metrics: Mapping[str, float], baseline_metrics: Mapping[str, float], benchmarks: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:  # fmt: skip
    """Compute uncertainty-normalized RMS error vs baseline and improvement %."""
    keys = [k for k in benchmarks if k in fitted_metrics and k in baseline_metrics]
    if not keys:
        raise ValueError("no overlapping benchmark metrics to score")
    fit_n = float(np.sqrt(np.mean([((fitted_metrics[k] - benchmarks[k]["target"]) / max(benchmarks[k]["uncertainty"], 1e-6)) ** 2 for k in keys])))  # fmt: skip
    base_n = float(np.sqrt(np.mean([((baseline_metrics[k] - benchmarks[k]["target"]) / max(benchmarks[k]["uncertainty"], 1e-6)) ** 2 for k in keys])))  # fmt: skip
    return {"fitted_nrmse": fit_n, "baseline_nrmse": base_n, "improvement_pct": 0.0 if base_n == 0.0 else 100.0 * (base_n - fit_n) / base_n, "metric_count": len(keys)}  # fmt: skip
