"""Per-schema body models for inferred motion-pipeline skeletons (#17483)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .. import contracts as c
from ..ik.base import IKConfig
from ..ik.geometric_backend import GeometricIKSolver, forward_kinematics

_TAU = math.tau
_SPH: tuple[c.Axis, ...] = ("Z", "Y", "X")
_REV: tuple[c.Axis, ...] = ("Z",)
_UNITS = {"meters": 1.0, "millimeters": 0.001}
_UP_MAT: dict[c.UpAxis, tuple[tuple[int, int, int], ...]] = {
    "+Z": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "-Z": ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
    "+Y": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "-Y": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "+X": ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    "-X": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
}
SegmentRow = tuple[str, str | None, float, str, tuple[c.Axis, ...]]


@dataclass(frozen=True)
class BodyModelSpec:
    schema_id: str
    model_version: str
    segments: tuple[SegmentRow, ...]
    min_scale: float = 0.4
    max_scale: float = 2.5

    def required_markers(self) -> frozenset[str]:
        """Return required marker names for this schema."""
        return frozenset(row[3] for row in self.segments)

    def marker_for(self, seg_id: str) -> str:
        """Return the primary marker name attached to ``seg_id``."""
        return next(row[3] for row in self.segments if row[0] == seg_id)


@dataclass(frozen=True)
class InferredRigResult:
    status: Literal["ok", "failed"]
    rig: c.SkeletonRig | None = None
    schema_id: str | None = None
    model_id: str | None = None
    segment_lengths: dict[str, float] = field(default_factory=dict)
    scale_factors: dict[str, float] = field(default_factory=dict)
    fallback_used: bool = False
    fallback_reason: str | None = None
    error_code: str | None = None
    available_models: list[str] = field(
        default_factory=lambda: sorted(BODY_MODEL_REGISTRY)
    )
    missing_markers: list[str] = field(default_factory=list)
    ignored_markers: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TrajectoryFitResult:
    status: Literal["ok", "failed"]
    joint_trajectory: c.JointTrajectory | None = None
    max_marker_error: float = math.inf
    rmse_marker_error: float = math.inf
    error_code: str | None = None


@dataclass(frozen=True)
class RigFitVerification:
    passed: bool
    recomputed_max_error: float = math.inf
    recomputed_rmse_error: float = math.inf
    is_valid_tree: bool = False
    segment_length_drift: float = math.inf
    reasons: tuple[str, ...] = ()


_SWING_SEGS: tuple[SegmentRow, ...] = (
    ("root", None, 0.0, "shoulder_root", _SPH),
    ("upper_arm", "root", 0.55, "elbow_joint", _SPH),
    ("forearm_club", "upper_arm", 1.05, "club_tip", _REV),
)
_PIG_SEGS: tuple[SegmentRow, ...] = (
    ("torso", None, 0.0, "CLAV", _SPH),
    ("right_shoulder", "torso", 0.18, "RUPA", _SPH),
    ("right_elbow", "right_shoulder", 0.30, "RELB", _SPH),
    ("right_wrist", "right_elbow", 0.27, "RWRA", _REV),
)
BODY_MODEL_REGISTRY: dict[str, BodyModelSpec] = {
    "two_segment_swing": BodyModelSpec("two_segment_swing", "1.0.0", _SWING_SEGS),
    "plug_in_gait_arm": BodyModelSpec("plug_in_gait_arm", "1.0.0", _PIG_SEGS),
}


def _req_tols(max_tol: object, rmse_tol: object) -> tuple[float, float]:
    out: list[float] = []
    for val, lbl in ((max_tol, "max_error_tol"), (rmse_tol, "rmse_tol")):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(f"{lbl} must be a finite real number")
        f = float(val)
        if not math.isfinite(f) or f <= 0.0:
            raise ValueError(f"{lbl} must be finite and > 0")
        out.append(f)
    return out[0], out[1]


def _pt(m: c.Marker) -> np.ndarray:
    return np.array([m.x, m.y, m.z], dtype=float)


def _fail(
    code: str, sid: str | None = None, miss: list[str] | None = None
) -> InferredRigResult:
    return InferredRigResult(
        "failed", schema_id=sid, error_code=code, missing_markers=miss or []
    )


def _norm(obs: c.MarkerTrajectory) -> tuple[c.MarkerTrajectory | None, str | None]:
    cal = obs.calibration
    if cal is None:
        return None, "MISSING_CALIBRATION"
    scale = _UNITS.get(cal.unit_system)
    if scale is None:
        return None, "UNSUPPORTED_UNIT_SYSTEM"
    rot = np.asarray(_UP_MAT[cal.world_up_axis], dtype=float)
    frames: list[c.MarkerFrame] = []
    for f in obs.frames:
        mk: dict[str, c.Marker] = {}
        for k, m in f.markers.items():
            if m.occluded:
                continue
            vec = _pt(m)
            if not np.all(np.isfinite(vec)):
                raise ValueError(f"Non-finite coordinate for {k!r}")
            v = rot @ (vec * scale)
            mk[k] = c.Marker(name=k, x=float(v[0]), y=float(v[1]), z=float(v[2]))
        frames.append(
            c.MarkerFrame(timestamp=f.timestamp, markers=mk, frame_index=f.frame_index)
        )
    return c.MarkerTrajectory(id=obs.id, frames=frames, calibration=cal), None


def _star_rig(norm: c.MarkerTrajectory, sid: str | None) -> InferredRigResult:
    m0 = norm.frames[0].markers
    rt = "_star_root" if "root" in m0 else "root"
    lim = [c.JointLimit(lower=-math.pi, upper=math.pi)]
    jnts = {rt: c.JointDef(name=rt, children=list(m0), axes=["Z"], limits=lim)}
    for n, m in m0.items():
        off = [m.x, m.y, m.z]
        jnts[n] = c.JointDef(
            name=n, parent=rt, tpose_offset=off, axes=["Z"], limits=lim
        )
    rig = c.SkeletonRig(id=f"{norm.id}-star", joints=jnts, root_joint=rt, up_axis="+Z")
    why = "unmatched_schema_explicit_opt_in"
    return InferredRigResult(
        "ok",
        rig,
        sid,
        "star_skeleton_fallback",
        fallback_used=True,
        fallback_reason=why,
    )


def build_inferred_rig(
    observations: c.MarkerTrajectory,
    *,
    schema_id: str | None = None,
    allow_star_fallback: bool = False,
) -> InferredRigResult:
    """Build an inferred SkeletonRig from a declared per-schema body model."""
    if not isinstance(observations, c.MarkerTrajectory):
        raise TypeError("observations must be MarkerTrajectory")
    if not isinstance(allow_star_fallback, bool):
        raise TypeError("allow_star_fallback must be bool")
    if schema_id is not None and (
        not isinstance(schema_id, str) or not schema_id.strip()
    ):
        raise TypeError("schema_id must be a non-empty string")
    if len(observations.frames) < 2:
        raise ValueError("observations must contain at least 2 frames")
    norm, err = _norm(observations)
    if err is not None or norm is None:
        return _fail(err or "MISSING_CALIBRATION", schema_id)
    mf = norm.frames
    names = {name for f in mf for name in f.markers}
    hits = [m for m in BODY_MODEL_REGISTRY.values() if m.required_markers() <= names]
    if schema_id is not None:
        spec = BODY_MODEL_REGISTRY.get(schema_id)
    else:
        spec = hits[0] if len(hits) == 1 else None
    if spec is None:
        if allow_star_fallback:
            return _star_rig(norm, schema_id)
        return _fail("UNMATCHED_MARKER_SCHEMA", schema_id)
    miss = sorted(spec.required_markers() - names)
    if miss:
        return _fail("MISSING_REQUIRED_MARKERS", spec.schema_id, miss)
    lengths, scales, jnts, segs = {}, {}, {}, spec.segments
    for s_id, p_id, nom, pm, axes in segs:
        if p_id is None:
            pts = [_pt(f.markers[pm]) for f in mf if pm in f.markers]
            off = [float(x) for x in np.median(pts, axis=0)]
        else:
            par = spec.marker_for(p_id)
            ds = [
                float(np.linalg.norm(_pt(f.markers[pm]) - _pt(f.markers[par])))
                for f in mf
                if pm in f.markers and par in f.markers
            ]
            if not ds:
                return _fail("SEGMENT_NOT_OBSERVED", spec.schema_id)
            ln = float(np.median(ds))
            sf = ln / nom
            if not (spec.min_scale <= sf <= spec.max_scale):
                return _fail("SCALE_OUT_OF_RANGE", spec.schema_id)
            lengths[s_id], scales[s_id], off = ln, sf, [ln, 0.0, 0.0]
        kids = [r[0] for r in segs if r[1] == s_id]
        lims = [c.JointLimit(lower=-_TAU, upper=_TAU) for _ in axes]
        jnts[s_id] = c.JointDef(
            name=s_id,
            parent=p_id,
            children=kids,
            tpose_offset=off,
            axes=list(axes),
            limits=lims,
            semantic_label=pm,
        )
    mid = f"{spec.schema_id}@{spec.model_version}"
    meta = {"schema_id": spec.schema_id, "model_id": mid, "fallback_used": False}
    rig = c.SkeletonRig(
        id=f"{norm.id}-{spec.schema_id}",
        joints=jnts,
        root_joint=segs[0][0],
        up_axis="+Z",
        metadata=meta,
    )
    ign = sorted(names - spec.required_markers())
    return InferredRigResult(
        "ok", rig, spec.schema_id, mid, lengths, scales, ignored_markers=ign
    )


def _fk_errors(
    rig: c.SkeletonRig, jtraj: c.JointTrajectory, norm: c.MarkerTrajectory
) -> tuple[float, float, float]:
    lmap = {j.semantic_label: n for n, j in rig.joints.items() if j.semantic_label}
    max_e, sq, drift = 0.0, [], 0.0
    for jf, mf in zip(jtraj.frames, norm.frames, strict=True):
        fk = forward_kinematics(rig, jf.q)
        for mn, m in mf.markers.items():
            jn = mn if mn in fk else lmap.get(mn)
            if jn is not None:
                e = float(np.linalg.norm(np.asarray(fk[jn]) - _pt(m)))
                max_e = max(max_e, e)
                sq.append(e * e)
        for jn, jd in rig.joints.items():
            if jd.parent is not None:
                exp = math.hypot(*jd.tpose_offset) * rig.scale
                act = float(
                    np.linalg.norm(np.asarray(fk[jn]) - np.asarray(fk[jd.parent]))
                )
                rel = abs(act - exp) / exp if exp > 0 else abs(act - exp)
                drift = max(drift, rel)
    rmse = math.sqrt(sum(sq) / len(sq)) if sq else math.inf
    return (max_e if sq else math.inf), rmse, drift


def fit_marker_trajectory(
    rig_result: InferredRigResult,
    observations: c.MarkerTrajectory,
    *,
    max_error_tol: float = 0.02,
    rmse_tol: float = 0.01,
) -> TrajectoryFitResult:
    """Fit marker observations using an inferred body-model rig."""
    if not isinstance(rig_result, InferredRigResult) or not isinstance(
        observations, c.MarkerTrajectory
    ):
        raise TypeError("expected (InferredRigResult, MarkerTrajectory)")
    tol, rtol = _req_tols(max_error_tol, rmse_tol)
    if rig_result.status != "ok" or rig_result.rig is None:
        return TrajectoryFitResult(
            "failed", error_code=rig_result.error_code or "INVALID_RIG"
        )
    norm, err = _norm(observations)
    if err is not None or norm is None:
        return TrajectoryFitResult("failed", error_code=err)
    joints = rig_result.rig.joints
    tracked = set(joints) | {j.semantic_label for j in joints.values()}
    if any(tracked.isdisjoint(f.markers) for f in norm.frames):
        return TrajectoryFitResult("failed", error_code="FRAME_WITHOUT_MARKERS")
    cfg = IKConfig(max_iterations=250, tolerance=1e-9)
    jtraj = GeometricIKSolver(cfg).solve(norm, rig_result.rig)
    max_e, rmse, _ = _fk_errors(rig_result.rig, jtraj, norm)
    ok = max_e <= tol and rmse <= rtol
    code = None if ok else "TRACKING_TOLERANCE_EXCEEDED"
    return TrajectoryFitResult("ok" if ok else "failed", jtraj, max_e, rmse, code)


def verify_inferred_rig_fit(
    rig_result: InferredRigResult,
    fit_result: TrajectoryFitResult,
    observations: c.MarkerTrajectory,
    *,
    max_error_tol: float = 0.02,
    rmse_tol: float = 0.01,
) -> RigFitVerification:
    """Independently recompute kinematic tree validity and FK marker error."""
    if not isinstance(rig_result, InferredRigResult):
        raise TypeError("rig_result must be InferredRigResult")
    if not isinstance(fit_result, TrajectoryFitResult):
        raise TypeError("fit_result must be TrajectoryFitResult")
    if not isinstance(observations, c.MarkerTrajectory):
        raise TypeError("observations must be MarkerTrajectory")
    tol, rtol = _req_tols(max_error_tol, rmse_tol)
    rig, jtraj = rig_result.rig, fit_result.joint_trajectory
    if rig is None or jtraj is None:
        return RigFitVerification(False, reasons=("missing_rig_or_trajectory",))
    roots = [n for n, j in rig.joints.items() if j.parent is None]
    chains = [rig.get_joint_chain(n) for n in rig.joints]
    acyc = all(len(ch) == len(set(ch)) and ch[0] == rig.root_joint for ch in chains)
    deep = max(len(ch) - 1 for ch in chains) >= 2
    valid = len(roots) == 1 and roots[0] == rig.root_joint and acyc and deep
    reasons = [] if valid else ["invalid_or_flat_star_topology"]
    norm, err = _norm(observations)
    if err is not None or norm is None:
        return RigFitVerification(False, is_valid_tree=valid, reasons=(err or "ERR",))
    if len(jtraj.frames) != len(norm.frames):
        return RigFitVerification(
            False, is_valid_tree=valid, reasons=("frame_count_mismatch",)
        )
    rmax, rrmse, drift = _fk_errors(rig, jtraj, norm)
    if rmax > tol or rrmse > rtol:
        reasons.append("recomputed_error_exceeds_tolerance")
    if drift > 1e-4:
        reasons.append("segment_length_drift_exceeded")
    claimed_vals = (fit_result.max_marker_error, fit_result.rmse_marker_error)
    claimed_ok = all(
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(float(v))
        for v in claimed_vals
    )
    if not claimed_ok:
        reasons.append("forged_error_metrics_detected")
    else:
        for claimed, recomputed in zip(claimed_vals, (rmax, rrmse), strict=True):
            scale = max(
                abs(float(claimed)),
                abs(recomputed) if math.isfinite(recomputed) else 0.0,
            )
            if not math.isfinite(recomputed) or abs(float(claimed) - recomputed) > (
                1e-9 + 1e-6 * scale
            ):
                reasons.append("forged_error_metrics_detected")
                break
    return RigFitVerification(not reasons, rmax, rrmse, valid, drift, tuple(reasons))
