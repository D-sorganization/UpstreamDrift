"""Whole-body golfer limb proportion audit against human anthropometric norms (#15299)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
PROPORTION_NORMS_SCHEMA_VERSION = "human-proportion-norms-v1"
_CFG = Path(__file__).resolve().parents[3] / "config"
DEFAULT_PROPORTION_NORMS_PATH = _CFG / "human_limb_proportion_norms.json"
REQUIRED_BAND_NAMES: tuple[str, ...] = (
    "trunk_to_stature",
    "upper_arm_to_stature",
    "forearm_to_stature",
    "thigh_to_stature",
    "shank_to_stature",
    "arm_span_to_stature",
    "shoulder_spacing_to_stature",
    "head_to_stature",
)
# de Leva (1996) male (thigh+shank+trunk+head)/stature
_STATURE_SUM_FRACTION = 0.981447444


def _pos(value: float, label: str) -> float:
    """Validate that ``value`` is a finite strictly positive float."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or value <= 0.0
    ):
        raise ValueError(f"{label} must be finite and positive, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class ProportionNormBand:
    """Acceptable [min, max] stature-fraction interval and nominal reference."""

    name: str
    min_fraction: float
    nominal_fraction: float
    max_fraction: float

    def __post_init__(self) -> None:
        """Verify finite positive bounds and min <= nominal <= max ordering."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Band name must be a non-empty string")
        lo = _pos(self.min_fraction, "min")
        nom = _pos(self.nominal_fraction, "nom")
        hi = _pos(self.max_fraction, "max")
        if not (lo <= nom <= hi):
            raise ValueError(f"{self.name} bounds not ordered: ({lo}, {nom}, {hi})")


@dataclass(frozen=True)
class HumanProportionNorms:
    """Versioned human proportion norm bands and bilateral asymmetry limit."""

    schema_version: str
    bands: Mapping[str, ProportionNormBand]
    bilateral_asymmetry_max_ratio: float
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Fail closed on schema version, missing bands, or bad asymmetry limit."""
        if self.schema_version != PROPORTION_NORMS_SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version {self.schema_version!r}")
        if any(n not in self.bands for n in REQUIRED_BAND_NAMES):
            raise ValueError("Missing required proportion norm band(s)")
        if _pos(self.bilateral_asymmetry_max_ratio, "asymmetry_max") >= 1.0:
            raise ValueError("bilateral_asymmetry_max_ratio must be < 1.0")


@dataclass(frozen=True)
class MeasuredLimbGeometry:
    """Joint-centre whole-body segment lengths measured in metres at zero pose."""

    trunk_m: float
    upper_arm_left_m: float
    upper_arm_right_m: float
    forearm_left_m: float
    forearm_right_m: float
    thigh_left_m: float
    thigh_right_m: float
    shank_left_m: float
    shank_right_m: float
    shoulder_spacing_m: float
    head_m: float
    stature_m: float
    arm_span_m: float

    def __post_init__(self) -> None:
        """Verify every measured length is finite and strictly positive."""
        for item in fields(self):
            _pos(getattr(self, item.name), item.name)


@dataclass(frozen=True)
class SegmentProportionCheck:
    """Single stature-normalized proportion verification outcome."""

    name: str
    measured_m: float
    stature_fraction: float
    min_fraction: float
    nominal_fraction: float
    max_fraction: float
    passed: bool


@dataclass(frozen=True)
class BilateralAsymmetryCheck:
    """Left-versus-right segment symmetry verification outcome."""

    segment: str
    left_m: float
    right_m: float
    relative_difference: float
    max_allowed_ratio: float
    passed: bool


@dataclass(frozen=True)
class WholeBodyProportionReport:
    """Aggregate report for golfer whole-body proportion and symmetry checks."""

    passed: bool
    stature_m: float
    geometry: MeasuredLimbGeometry
    checks: tuple[SegmentProportionCheck, ...] = field(default_factory=tuple)
    asymmetry_checks: tuple[BilateralAsymmetryCheck, ...] = field(default_factory=tuple)
    out_of_norm_names: tuple[str, ...] = field(default_factory=tuple)
    asymmetry_flags: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a plain dictionary."""
        return {
            "passed": self.passed,
            "stature_m": self.stature_m,
            "out_of_norm_names": list(self.out_of_norm_names),
            "asymmetry_flags": list(self.asymmetry_flags),
            "checks": [asdict(c) for c in self.checks],
            "asymmetry_checks": [asdict(a) for a in self.asymmetry_checks],
        }


def load_human_proportion_norms(path: Path | None = None) -> HumanProportionNorms:
    """Load and validate human anthropometric norm bands from JSON."""
    src = Path(path) if path is not None else DEFAULT_PROPORTION_NORMS_PATH
    raw = json.loads(src.read_text(encoding="utf-8"))
    raw_b = raw.get("segment_stature_bands") if isinstance(raw, Mapping) else None
    if not isinstance(raw_b, Mapping):
        raise ValueError("Norms JSON must define 'segment_stature_bands'")
    bands = {}
    for name, e in raw_b.items():
        if not isinstance(e, Mapping):
            raise ValueError(f"Band {name!r} must be a JSON object")
        bands[str(name)] = ProportionNormBand(
            str(name), e["min_fraction"], e["nominal_fraction"], e["max_fraction"]
        )
    prov = raw.get("provenance")
    pdict = dict(prov) if isinstance(prov, Mapping) else {}
    return HumanProportionNorms(
        str(raw.get("schema_version", "")),
        bands,
        raw.get("bilateral_asymmetry_max_ratio", -1.0),
        pdict,
    )


def _mat4(value: Any, label: str) -> Array:
    """Convert ``value`` to a finite 4x4 homogeneous transform."""
    mat = np.asarray(value, dtype=float)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError(f"{label} must be a finite 4x4 matrix")
    return mat


def _zero_pose_fk(
    document: Mapping[str, Any],
) -> tuple[dict[str, Array], dict[str, Array], dict[str, list[str]]]:
    """Compute world body poses and joint origins at q=0 from ``document``."""
    joints = document.get("joints")
    if not isinstance(joints, list) or not joints:
        raise ValueError("Spec must contain a non-empty 'joints' list")
    poses: dict[str, Array] = {"world": np.eye(4)}
    jpos: dict[str, Array] = {}
    kids: dict[str, list[str]] = {}
    pending = list(joints)
    while pending:
        progressed = False
        for j in list(pending):
            parent, child = str(j["parent"]), str(j["child"])
            if parent in poses:
                base = poses[parent] @ _mat4(j["parent_to_base"], f"{child}.p2b")
                poses[child] = base @ np.linalg.inv(
                    _mat4(j["child_to_follower"], child)
                )
                jpos[child] = base[:3, 3].copy()
                kids.setdefault(parent, []).append(child)
                pending.remove(j)
                progressed = True
        if not progressed:
            raise ValueError("Joint tree is cyclic or not rooted at 'world'")
    return poses, jpos, kids


def _side_pair(
    bnames: list[str], toks: tuple[str, ...], jpos: Mapping[str, Array], label: str
) -> dict[str, str]:
    """Find two matching bilateral bodies and map them to {'l': left, 'r': right}."""
    names = [n for n in bnames if any(t in n.lower() for t in toks)]
    if len(names) != 2:
        raise ValueError(f"Expected 2 {label} bodies, found {len(names)}: {names}")
    r_b, l_b = sorted(names, key=lambda n: float(jpos[n][1]))
    lf = r_b.lower().rsplit("/", 1)[-1]
    if lf.endswith("_l") or "left" in lf or lf.startswith("lupper"):
        r_b, l_b = l_b, r_b
    return {"l": l_b, "r": r_b}


def _neck_and_head(
    bodies: list[Mapping[str, Any]],
    poses: Mapping[str, Array],
    jpos: Mapping[str, Array],
) -> tuple[Array, float]:
    """Resolve world neck joint position and head length (cervicale to vertex)."""
    refs: dict[str, Array] = {}
    for body in bodies:
        bname = str(body["name"])
        if bname not in poses:
            continue
        is_head = bname.lower().rsplit("/", 1)[-1] == "head"
        for s in body.get("solids", []):
            wt = poses[bname] @ _mat4(s["placement"], bname)
            pt = wt[:3, :3] @ np.asarray(s.get("com_m", (0, 0, 0)), float) + wt[:3, 3]
            if is_head and float(np.linalg.norm(pt - jpos[bname])) > 1e-6:
                return jpos[bname], 2.0 * float(np.linalg.norm(pt - jpos[bname]))
            leaf = str(s.get("name", "")).rsplit("/", 1)[-1].lower()
            if leaf in ("neck", "head"):
                refs[leaf] = pt
    if "neck" in refs and "head" in refs:
        return refs["neck"], 2.0 * float(np.linalg.norm(refs["head"] - refs["neck"]))
    raise ValueError("Spec must define a Head body or Neck/Head reference solids")


def measure_spec_limb_lengths(document: Mapping[str, Any]) -> MeasuredLimbGeometry:
    """Measure whole-body segment lengths from a spec document at zero pose."""
    bodies = document.get("bodies")
    if not isinstance(bodies, list) or not bodies:
        raise ValueError("Spec must contain a non-empty 'bodies' list")
    poses, jpos, kids = _zero_pose_fk(document)
    bnames = [str(b["name"]) for b in bodies]
    femurs = _side_pair(bnames, ("femur", "thigh"), jpos, "thigh")
    tibias = _side_pair(bnames, ("tibia", "shank"), jpos, "shank")
    shldr = _side_pair(bnames, ("upperarm", "upper_arm", "humerus"), jpos, "upper_arm")
    ankles = {s: kids[t][0] for s, t in tibias.items() if kids.get(t)}
    elbow = {s: kids[b][0] for s, b in shldr.items() if kids.get(b)}
    if set(ankles) != {"l", "r"} or set(elbow) != {"l", "r"}:
        raise ValueError("Missing distal child joint on shank or upper arm")
    wrist, fore = {}, ("forearm", "lowerforearm", "radius", "ulna")
    for side, cur in elbow.items():
        while any(t in kids[cur][0].lower() for t in fore):
            cur = kids[cur][0]
        wrist[side] = kids[cur][0]
    neck_pos, hd = _neck_and_head(bodies, poses, jpos)

    def d(a: str, b: str) -> float:
        """Euclidean distance between two joint origin positions."""
        return float(np.linalg.norm(jpos[a] - jpos[b]))

    tr = float(np.linalg.norm(neck_pos - 0.5 * (jpos[femurs["l"]] + jpos[femurs["r"]])))
    ual, uar = d(shldr["l"], elbow["l"]), d(shldr["r"], elbow["r"])
    fal, far = d(elbow["l"], wrist["l"]), d(elbow["r"], wrist["r"])
    thl, thr = d(femurs["l"], tibias["l"]), d(femurs["r"], tibias["r"])
    shl, shr = d(tibias["l"], ankles["l"]), d(tibias["r"], ankles["r"])
    shw = d(shldr["l"], shldr["r"])
    subj = document.get("subject")
    raw_st = subj.get("stature_m") if isinstance(subj, Mapping) else None
    est_st = (0.5 * (thl + thr + shl + shr) + tr + hd) / _STATURE_SUM_FRACTION
    st = _pos(raw_st, "subject.stature_m") if raw_st is not None else est_st
    span = shw + ual + fal + uar + far
    return MeasuredLimbGeometry(
        tr, ual, uar, fal, far, thl, thr, shl, shr, shw, hd, st, span
    )


def audit_golfer_proportions(
    geometry_or_spec: MeasuredLimbGeometry | Mapping[str, Any],
    *,
    stature_m: float | None = None,
    norms: HumanProportionNorms | None = None,
) -> WholeBodyProportionReport:
    """Audit golfer limb proportions and bilateral symmetry against human norms."""
    if isinstance(geometry_or_spec, MeasuredLimbGeometry):
        g = geometry_or_spec
    elif isinstance(geometry_or_spec, Mapping):
        g = measure_spec_limb_lengths(geometry_or_spec)
    else:
        raise TypeError("geometry_or_spec must be MeasuredLimbGeometry or Mapping")
    eff = _pos(stature_m, "stature_m") if stature_m is not None else g.stature_m
    active = norms if norms is not None else load_human_proportion_norms()
    ax = ("trunk", "arm_span", "shoulder_spacing", "head")
    seg_m = {f"{s}_to_stature": getattr(g, f"{s}_m") for s in ax}
    asym, max_a = [], active.bilateral_asymmetry_max_ratio
    for seg in ("upper_arm", "forearm", "thigh", "shank"):
        lm, rm = getattr(g, f"{seg}_left_m"), getattr(g, f"{seg}_right_m")
        seg_m[f"{seg}_to_stature"] = 0.5 * (lm + rm)
        rel = abs(lm - rm) / (0.5 * (lm + rm))
        asym.append(BilateralAsymmetryCheck(seg, lm, rm, rel, max_a, rel <= max_a))
    checks = []
    for name in REQUIRED_BAND_NAMES:
        b, val = active.bands[name], seg_m[name]
        f, lo, nom, hi = val / eff, b.min_fraction, b.nominal_fraction, b.max_fraction
        checks.append(SegmentProportionCheck(name, val, f, lo, nom, hi, lo <= f <= hi))
    bad = tuple(c.name for c in checks if not c.passed)
    flags = tuple(a.segment for a in asym if not a.passed)
    c_tup, a_tup = tuple(checks), tuple(asym)
    args = (not bad and not flags, eff, g, c_tup, a_tup, bad, flags)
    return WholeBodyProportionReport(*args)
