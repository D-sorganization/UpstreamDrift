"""Per-schema body models for inferred skeletons in motion_pipeline (#17483)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .. import contracts as c
from ..ik.base import IKConfig
from ..ik.geometric_backend import GeometricIKSolver, forward_kinematics
from .marker_maps import MARKER_SETS

_UNIT_M = {"m": 1.0, "meters": 1.0, "cm": 0.01, "mm": 0.001, "millimeters": 0.001}
_UP = frozenset({"+Y", "+Z", "+X", "-Y", "-Z", "-X"})
_STAR_ID, _STAR_WHY = "star_skeleton_fallback", "unmatched_schema_explicit_opt_in"
_D3: tuple[c.Axis, ...] = ("Z", "Y", "X")
_D1: tuple[c.Axis, ...] = ("Z",)


def _fin(v: object, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise TypeError(f"{name} must be finite real")
    out = float(v)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


@dataclass(frozen=True)
class BodyModelSpec:
    schema_id: str
    model_version: str
    segments: tuple[tuple[Any, ...], ...]
    marker_attachments: dict[str, tuple[str, bool]]
    scale_policy: tuple[str, float, float] = ("from_segment_distances", 0.4, 2.5)

    @property
    def model_id(self) -> str:
        """Return the versioned model identifier ``schema_id@version``."""
        return f"{self.schema_id}@{self.model_version}"

    @property
    def required_markers(self) -> frozenset[str]:
        """Return the marker names this model requires for a rig build."""
        return frozenset(m for m, (_, r) in self.marker_attachments.items() if r)


@dataclass(frozen=True)
class InferredRigResult:
    status: Literal["ok", "failed"]
    rig: c.SkeletonRig | None = None
    schema_id: str | None = None
    model_id: str | None = None
    model_version: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    available_models: list[str] = field(default_factory=list)
    missing_markers: list[str] = field(default_factory=list)
    ignored_markers: list[str] = field(default_factory=list)
    segment_lengths: dict[str, float] = field(default_factory=dict)
    scale_factors: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class TrajectoryFitResult:
    joint_trajectory: c.JointTrajectory
    observed_markers: c.MarkerTrajectory
    root_translations: list[tuple[float, float, float]]
    max_marker_error: float
    rmse_marker_error: float
    passed: bool


@dataclass(frozen=True)
class VerificationVerdict:
    passed: bool
    reasons: list[str]
    recomputed_max_error: float
    recomputed_rmse_error: float
    max_segment_length_drift: float


def _anat(sid: str, req: tuple[str, ...]) -> BodyModelSpec:
    rp, lp, rk, lk = req[0], req[1], req[-2], req[-1]
    segs = (
        ("pelvis", None, 0.26, (0, 0, 0), (rp, lp), _D3, "free"),
        ("right_thigh", "pelvis", 0.43, (0, -1, 0), (rp, rk), _D3, "s"),
        ("left_thigh", "pelvis", 0.43, (0, -1, 0), (rp, lk), _D3, "s"),
        ("torso", "pelvis", 0.50, (0, 1, 0), None, _D3, "s"),
    )
    m2s = MARKER_SETS[sid].marker_to_segment
    att = {m: (s, m in req) for m, s in m2s.items()}
    return BodyModelSpec(sid, "1.0.0", segs, att)


_SW = (
    ("root_anchor", None, 0.0, (0, 0, 0), None, _D3, "free"),
    (
        "mid_joint",
        "root_anchor",
        0.8,
        (1, 0, 0),
        ("root_anchor", "mid_joint"),
        _D3,
        "s",
    ),
    ("distal_tip", "mid_joint", 0.8, (1, 0, 0), ("mid_joint", "distal_tip"), _D1, "r"),
)
_ANAT_REQ = (
    ("plug-in-gait", ("RASI", "LASI", "RPSI", "LPSI", "RKNE", "LKNE")),
    ("ior", ("R_ASIAS", "L_ASIAS", "R_AISPS", "L_AISPS", "R_KNEE", "L_KNEE")),
    ("theia", ("Pelvis_Right", "Pelvis_Left", "Right_Knee_Prox", "Left_Knee_Prox")),
    ("vicon-full-body", ("R.ASIS", "L.ASIS", "R.PSIS", "L.PSIS", "RKNE", "LKNE")),
    (
        "opencap-laiuhlrich2022",
        ("r.ASIS_study", "L.ASIS_study", "r_knee_study", "L_knee_study"),
    ),
)
_SW_ATT = {s[0]: (s[0], True) for s in _SW}
BODY_MODELS: dict[str, BodyModelSpec] = {
    "two_segment_swing": BodyModelSpec("two_segment_swing", "1.0.0", _SW, _SW_ATT),
    **{sid: _anat(sid, req) for sid, req in _ANAT_REQ},
}


def list_body_models() -> list[str]:
    """Return the sorted schema identifiers of all registered body models."""
    return sorted(BODY_MODELS)


def get_body_model(schema_id: str) -> BodyModelSpec:
    """Return the registered body model for ``schema_id`` or raise ValueError."""
    if not isinstance(schema_id, str) or not schema_id.strip():
        raise ValueError("schema_id must be non-empty str")
    key = schema_id.strip().lower()
    if key not in BODY_MODELS:
        raise ValueError(f"Unknown body model {schema_id!r}")
    return BODY_MODELS[key]


def _fail(code: str, msg: str, av: list[str], **kw: Any) -> InferredRigResult:
    kw.update(error_code=code, error_message=msg, available_models=av)
    return InferredRigResult("failed", **kw)


def _coord(traj: c.MarkerTrajectory) -> tuple[float, c.UpAxis] | None:
    cal = traj.calibration
    u = cal.unit_system if cal else traj.metadata.get("units")
    up = cal.world_up_axis if cal else traj.metadata.get("up_axis")
    if not isinstance(u, str) or not isinstance(up, str):
        return None
    s, up_s = _UNIT_M.get(u.strip().lower()), up.strip()
    return (s, up_s) if (s is not None and up_s in _UP) else None  # type: ignore[return-value]


def _to_m(
    traj: c.MarkerTrajectory,
    s: float,
    sh: list[tuple[float, float, float]] | None = None,
) -> c.MarkerTrajectory:
    out: list[c.MarkerFrame] = []
    for i, f in enumerate(traj.frames):
        sx, sy, sz = sh[i] if sh else (0.0, 0.0, 0.0)
        mk: dict[str, c.Marker] = {}
        for n, m in f.markers.items():
            x = _fin(m.x, "x") * s - sx
            y = _fin(m.y, "y") * s - sy
            z = _fin(m.z, "z") * s - sz
            mk[n] = c.Marker(name=n, x=x, y=y, z=z, occluded=m.occluded)
        out.append(
            c.MarkerFrame(timestamp=f.timestamp, frame_index=f.frame_index, markers=mk)
        )
    return c.MarkerTrajectory(id=traj.id, frames=out, calibration=traj.calibration)


def _med_dist(frames: list[c.MarkerFrame], pair: tuple[str, str]) -> float | None:
    p, d = pair
    ds = [
        math.hypot(ms[d].x - ms[p].x, ms[d].y - ms[p].y, ms[d].z - ms[p].z)
        for ms in (f.markers for f in frames)
        if p in ms and d in ms and not ms[p].occluded and not ms[d].occluded
    ]
    return float(np.median(ds)) if ds else None


def _star_rig(traj: c.MarkerTrajectory, up: c.UpAxis) -> c.SkeletonRig:
    first = traj.frames[0].markers
    root = "_star_root" if "root" in first else "root"
    lim = [c.JointLimit(lower=-math.pi, upper=math.pi)]
    j = {root: c.JointDef(name=root, children=list(first), axes=["Z"], limits=lim)}
    for n, m in first.items():
        off = [m.x, m.y, m.z]
        j[n] = c.JointDef(
            name=n,
            parent=root,
            tpose_offset=off,
            axes=["Z"],
            limits=lim,
            semantic_label=n,
        )
    meta = {"fallback_used": True, "model_id": _STAR_ID, "free_root_count": 0}
    return c.SkeletonRig(
        id=f"{traj.id}-star", joints=j, root_joint=root, up_axis=up, metadata=meta
    )


def _scale_segments(
    model: BodyModelSpec,
    traj: c.MarkerTrajectory,
    av: list[str],
) -> (
    tuple[dict[str, float], dict[str, float], dict[str, list[str]]] | InferredRigResult
):
    lens: dict[str, float] = {}
    sfs: dict[str, float] = {}
    mode, min_s, max_s = model.scale_policy
    kids: dict[str, list[str]] = {s[0]: [] for s in model.segments}
    for seg_id, pid, nom_len, _, pair, _, _ in model.segments:
        if pid is not None:
            kids[pid].append(seg_id)
        if nom_len <= 0.0:
            continue
        meas = _med_dist(traj.frames, pair) if pair else None
        ln = meas if (meas and mode != "fixed") else nom_len
        sf = ln / nom_len
        if not (min_s <= sf <= max_s):
            return _fail(
                "SCALE_OUT_OF_RANGE",
                f"{seg_id}={sf:.3f}",
                av,
                schema_id=model.schema_id,
            )
        lens[seg_id], sfs[seg_id] = ln, sf
    return lens, sfs, kids


def _assemble_rig(
    model: BodyModelSpec,
    traj: c.MarkerTrajectory,
    up: c.UpAxis,
    lens: dict[str, float],
    sfs: dict[str, float],
    kids: dict[str, list[str]],
) -> c.SkeletonRig:
    first = traj.frames[0].markers
    rseg = next(s for s in model.segments if s[1] is None)
    rm = (
        rseg[0]
        if rseg[0] in first
        else (rseg[4][0] if rseg[4] and rseg[4][0] in first else None)
    )
    r0 = [first[rm].x, first[rm].y, first[rm].z] if rm else [0.0, 0.0, 0.0]
    joints: dict[str, c.JointDef] = {}
    for seg_id, pid, nom_len, ndir, pair, axes, _ in model.segments:
        if pid is None:
            off = list(r0)
        else:
            d = np.asarray(ndir, float)
            nrm = float(np.linalg.norm(d))
            u = d / nrm if nrm > 0 else np.array([1.0, 0.0, 0.0])
            off = (u * lens.get(seg_id, nom_len)).tolist()
        lims = [c.JointLimit(lower=-math.pi, upper=math.pi) for _ in axes]
        jkw: dict[str, Any] = {
            "name": seg_id,
            "parent": pid,
            "children": kids[seg_id],
            "tpose_offset": off,
            "axes": list(axes),
            "limits": lims,
            "semantic_label": pair[1] if pair else seg_id,
        }
        joints[seg_id] = c.JointDef(**jkw)
    fc = sum(1 for s in model.segments if s[6] == "free")
    meta = {
        "schema_id": model.schema_id,
        "model_id": model.model_id,
        "fallback_used": False,
        "free_root_count": fc,
        "root_marker": rm,
        "segment_lengths": lens,
        "scale_factors": sfs,
    }
    return c.SkeletonRig(
        id=f"{traj.id}-{model.schema_id}",
        joints=joints,
        root_joint=rseg[0],
        up_axis=up,
        metadata=meta,
    )


def build_inferred_rig(
    observations: c.MarkerTrajectory,
    *,
    schema_id: str | None = None,
    allow_star_fallback: bool = False,
    strict_markers: bool = False,
) -> InferredRigResult:
    """Build a per-schema hierarchical SkeletonRig from marker observations."""
    if not isinstance(observations, c.MarkerTrajectory):
        raise TypeError("observations must be MarkerTrajectory")
    if not isinstance(allow_star_fallback, bool) or not isinstance(
        strict_markers, bool
    ):
        raise TypeError("flags must be bool")
    if schema_id is not None and not isinstance(schema_id, str):
        raise TypeError("schema_id must be str or None")
    if schema_id is not None and not schema_id.strip():
        raise ValueError("schema_id must be non-empty")
    if len(observations.frames) < 2:
        raise ValueError("observations must contain at least 2 frames")

    av = list_body_models()
    cc = _coord(observations)
    if cc is None:
        return _fail("INVALID_COORDINATE_CONTRACT", "Missing units/up_axis", av)
    traj, up = _to_m(observations, cc[0]), cc[1]
    obs = set(traj.frames[0].markers)
    if schema_id is not None:
        model = BODY_MODELS.get(schema_id.strip().lower())
    else:
        hits = [m for m in BODY_MODELS.values() if m.required_markers.issubset(obs)]
        model = hits[0] if len(hits) == 1 else None
    if model is None:
        if allow_star_fallback:
            kw: dict[str, Any] = {
                "rig": _star_rig(traj, up),
                "model_id": _STAR_ID,
                "model_version": "0.0.0",
                "fallback_used": True,
                "fallback_reason": _STAR_WHY,
                "available_models": av,
            }
            return InferredRigResult("ok", **kw)
        return _fail("UNMATCHED_MARKER_SCHEMA", f"No model for {schema_id!r}", av)

    sid = model.schema_id
    miss = sorted(model.required_markers - obs)
    if miss:
        return _fail(
            "MISSING_REQUIRED_MARKERS",
            f"{miss}",
            av,
            schema_id=sid,
            missing_markers=miss,
        )
    ign = sorted(obs - set(model.marker_attachments))
    if strict_markers and ign:
        return _fail(
            "UNMAPPED_EXTRA_MARKERS", f"{ign}", av, schema_id=sid, ignored_markers=ign
        )

    scaled = _scale_segments(model, traj, av)
    if isinstance(scaled, InferredRigResult):
        return scaled
    lens, sfs, kids = scaled
    rig = _assemble_rig(model, traj, up, lens, sfs, kids)
    rkw: dict[str, Any] = {
        "rig": rig,
        "schema_id": sid,
        "model_id": model.model_id,
        "model_version": model.model_version,
        "available_models": av,
        "ignored_markers": ign,
        "segment_lengths": lens,
        "scale_factors": sfs,
    }
    return InferredRigResult("ok", **rkw)


def _eval_errors(
    rig: c.SkeletonRig,
    jt: c.JointTrajectory,
    obs: c.MarkerTrajectory,
    sh: list[tuple[float, float, float]],
) -> tuple[float, float, float]:
    l2j = {j.semantic_label: n for n, j in rig.joints.items() if j.semantic_label}
    nom = {
        n: float(np.linalg.norm(np.asarray(j.tpose_offset, float) * rig.scale))
        for n, j in rig.joints.items()
        if j.parent is not None
    }
    sq, max_e, max_d = [], 0.0, 0.0
    for jf, mf, (sx, sy, sz) in zip(jt.frames, obs.frames, sh, strict=True):
        fk = forward_kinematics(rig, jf.q)
        w = {n: (p[0] + sx, p[1] + sy, p[2] + sz) for n, p in fk.items()}
        for jn, nl in nom.items():
            pn = rig.joints[jn].parent
            assert pn is not None
            pc, pp = w[jn], w[pn]
            seg_len = math.hypot(pc[0] - pp[0], pc[1] - pp[1], pc[2] - pp[2])
            rel_drift = abs(seg_len - nl) / nl if nl > 0 else abs(seg_len - nl)
            max_d = max(max_d, rel_drift)
        for mn, mk in mf.markers.items():
            tgt: str | None = mn if mn in w else l2j.get(mn)
            if tgt is not None:
                px, py, pz = w[tgt]
                e = math.hypot(mk.x - px, mk.y - py, mk.z - pz)
                max_e = max(max_e, e)
                sq.append(e * e)
    return max_e, (math.sqrt(float(np.mean(sq))) if sq else math.inf), max_d


def fit_marker_trajectory(
    rig_result: InferredRigResult,
    observations: c.MarkerTrajectory,
    *,
    max_error_m: float = 0.02,
    rmse_error_m: float = 0.01,
) -> TrajectoryFitResult:
    """Fit rig_result.rig to observations and report tracking errors."""
    if (
        not isinstance(rig_result, InferredRigResult)
        or rig_result.rig is None
        or rig_result.status != "ok"
    ):
        raise ValueError("rig_result must be ok with a rig")
    if not isinstance(observations, c.MarkerTrajectory):
        raise TypeError("observations must be MarkerTrajectory")
    mtol, rtol = _fin(max_error_m, "max_error_m"), _fin(rmse_error_m, "rmse_error_m")
    if mtol <= 0.0 or rtol <= 0.0:
        raise ValueError("tolerances must be positive")
    cc = _coord(observations)
    traj, rig = _to_m(observations, cc[0] if cc else 1.0), rig_result.rig
    free = int(rig.metadata.get("free_root_count", 0)) == 1
    rm, rref = rig.metadata.get("root_marker"), rig.joints[rig.root_joint].tpose_offset
    sh: list[tuple[float, float, float]] = []
    for f in traj.frames:
        ms = f.markers
        if free and isinstance(rm, str) and rm in ms:
            sh.append((ms[rm].x - rref[0], ms[rm].y - rref[1], ms[rm].z - rref[2]))
        else:
            sh.append((0.0, 0.0, 0.0))
    solver = GeometricIKSolver(IKConfig(max_iterations=300, tolerance=1e-10))
    jt = solver.solve(_to_m(traj, 1.0, sh), rig)
    max_e, rmse_e, _ = _eval_errors(rig, jt, traj, sh)
    ok = (not rig_result.fallback_used) and max_e <= mtol and rmse_e <= rtol
    return TrajectoryFitResult(jt, traj, sh, max_e, rmse_e, ok)


def verify_inferred_rig_fit(
    rig_result: InferredRigResult,
    fit: TrajectoryFitResult,
    *,
    max_error_m: float = 0.02,
    rmse_error_m: float = 0.01,
) -> VerificationVerdict:
    """Recompute topology, rigid-length, and tracking verdicts independently."""
    if not isinstance(rig_result, InferredRigResult):
        raise TypeError("rig_result must be InferredRigResult")
    if not isinstance(fit, TrajectoryFitResult):
        raise TypeError("fit must be TrajectoryFitResult")
    mtol, rtol = _fin(max_error_m, "max_error_m"), _fin(rmse_error_m, "rmse_error_m")
    if mtol <= 0.0 or rtol <= 0.0:
        raise ValueError("tolerances must be positive")
    reasons: list[str] = []
    rig = rig_result.rig
    if rig is None:
        return VerificationVerdict(False, ["Missing rig"], math.inf, math.inf, math.inf)
    roots = [n for n, j in rig.joints.items() if j.parent is None]
    if len(roots) != 1 or roots[0] != rig.root_joint:
        reasons.append("Rig lacks single connected root")
    else:
        seen, stack = set(), [rig.root_joint]
        while stack:
            cur = stack.pop()
            if cur in seen:
                reasons.append("Cycle in rig graph")
                break
            seen.add(cur)
            stack.extend(rig.joints[cur].children)
        if len(seen) != len(rig.joints):
            reasons.append("Disconnected joints")
    if int(rig.metadata.get("free_root_count", 0)) > 1:
        reasons.append("Multiple free roots")
    nr = [j for n, j in rig.joints.items() if n != rig.root_joint]
    if len(nr) >= 2 and all(
        j.parent == rig.root_joint and len(j.axes) == 1 for j in nr
    ):
        reasons.append("Forged non-fallback: flat 1-axis star topology")
    if rig_result.fallback_used or rig.metadata.get("fallback_used"):
        reasons.append("Fallback cannot pass verification")
    max_e, rmse_e, drift = _eval_errors(
        rig, fit.joint_trajectory, fit.observed_markers, fit.root_translations
    )
    claimed_ok = (
        isinstance(fit.max_marker_error, (int, float))
        and not isinstance(fit.max_marker_error, bool)
        and isinstance(fit.rmse_marker_error, (int, float))
        and not isinstance(fit.rmse_marker_error, bool)
        and math.isfinite(float(fit.max_marker_error))
        and math.isfinite(float(fit.rmse_marker_error))
    )
    if not claimed_ok:
        reasons.append("Forged metric mismatch")
    else:
        for claimed, recomputed in (
            (float(fit.max_marker_error), max_e),
            (float(fit.rmse_marker_error), rmse_e),
        ):
            scale = max(
                abs(claimed), abs(recomputed) if math.isfinite(recomputed) else 0.0
            )
            if (
                not math.isfinite(recomputed)
                or abs(claimed - recomputed) > 1e-9 + 1e-6 * scale
            ):
                reasons.append("Forged metric mismatch")
                break
    if max_e > mtol or rmse_e > rtol:
        reasons.append(f"Error exceeds tolerance: max={max_e:.4f}")
    if drift > 1e-6:
        reasons.append(f"Segment drift {drift:.2e}")
    return VerificationVerdict(not reasons, reasons, max_e, rmse_e, drift)
