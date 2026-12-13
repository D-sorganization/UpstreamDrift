# fmt: off
"""Canonical SimulationOutput GRF/CoP schema (#15776 WP-1).

Single source of truth for raw/filtered 6D wrench, wrench CoP, pressure
centroid, free moment Tz, BoS validity/margin (never clamped), gate/segment
state, filter provenance, and the golfer CoG symbol. Legacy single-frame
(hand_load_nullspace) and series (reporting.swing_report) outputs keep their
contracts and re-export this type. Frame: `z_up_rh`, SI, float64.
"""
from __future__ import annotations
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, TypeAlias, cast
import numpy as np
from src.shared.python.biomechanics.cop_grf_replay_harness import ContactPointRecord, compute_pressure_centroid, compute_wrench_cop, signed_distance_to_polygon_2d
from src.shared.python.biomechanics.ground_reaction import center_of_pressure

__all__ = ["SimulationOutput", "CanonicalSimulationOutput", "GroundPlane", "CogState", "OutputMeta", "compute_free_moment_tz_nm", "compute_golfer_cog_m", "golfer_cog_ground_projection_m"]
Vec3: TypeAlias = tuple[float, float, float]
Vec6: TypeAlias = tuple[float, float, float, float, float, float]
NAN = math.nan

def _num(v: Any, name: str) -> float:
    """Return float(v) for a non-bool finite number, else raise ValueError."""
    if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return float(v)

def _vec(v: Any, name: str, size: int) -> tuple[float, ...]:
    """Validate/freeze a finite vector; reject None and NaN padding."""
    if v is None or isinstance(v, (str, bytes)) or not isinstance(v, (Sequence, np.ndarray)):
        raise ValueError(f"{name} must be a {size}-vector")
    items = tuple(v.tolist() if isinstance(v, np.ndarray) else v)
    if len(items) != size:
        raise ValueError(f"{name} must have length {size}, got {len(items)}")
    return tuple(_num(x, f"{name}[{i}]") for i, x in enumerate(items))

def _opt(v: Any, name: str, size: int) -> tuple[float, ...] | None:
    """Validate an optional vector (None passes through)."""
    return None if v is None else _vec(v, name, size)

def compute_free_moment_tz_nm(wrench_6d: Sequence[float], cop_m: Vec3, origin: Vec3 = (0.0, 0.0, 0.0)) -> float:
    """Tz = Mz - (cx-Ox)*Fy + (cy-Oy)*Fx for a 6D wrench about ``origin``."""
    w, c, o = _vec(wrench_6d, "wrench_6d", 6), _vec(cop_m, "cop_m", 3), _vec(origin, "origin", 3)
    return float(w[5] - (c[0] - o[0]) * w[1] + (c[1] - o[1]) * w[0])

def compute_golfer_cog_m(masses_kg: Sequence[float], positions_m: Sequence[Sequence[float]]) -> Vec3:
    """Mass-weighted golfer CoG (anatomical segments only; club is system_cog_m)."""
    masses = [_num(m, f"masses_kg[{i}]") for i, m in enumerate(masses_kg)]
    if not masses or len(positions_m) != len(masses) or any(m < 0 for m in masses) or math.fsum(masses) <= 0:
        raise ValueError("masses_kg/positions_m must align with positive total mass")
    pts = [_vec(p, "position_m", 3) for p in positions_m]
    return cast(Vec3, tuple(float(math.fsum(m * p[k] for m, p in zip(masses, pts, strict=True)) / math.fsum(masses)) for k in range(3)))

def golfer_cog_ground_projection_m(golfer_cog_m: Vec3, ground_z: float = 0.0) -> Vec3:
    """Project the golfer CoG vertically onto z = ground_z."""
    c = _vec(golfer_cog_m, "golfer_cog_m", 3)
    return (c[0], c[1], _num(ground_z, "ground_z"))

@dataclass(frozen=True)
class GroundPlane:
    """Origin-transported ground plane for wrench/CoP construction; validated by ``build``."""
    origin: Vec3 = (0.0, 0.0, 0.0)
    ground_z: float = 0.0
    min_fz_n: float = 0.0

@dataclass(frozen=True)
class CogState:
    """Golfer/system centre-of-gravity positions (anatomical vs club-inclusive)."""
    golfer_cog_m: Vec3 | None = None
    system_cog_m: Vec3 | None = None

@dataclass(frozen=True)
class OutputMeta:
    """Contact/gate/segment labelling and filter provenance; enforced by ``SimulationOutput``."""
    contact_state: str = "stance"
    cop_segment_id: int = 0
    gate_alpha: float = 1.0
    filter_provenance: Any = "raw"
    frame: str = "z_up_rh"

@dataclass(frozen=True)
class SimulationOutput:
    """Frozen canonical GRF/CoP output for one instant (see module docstring)."""
    time_s: float
    raw_wrench_6d: Vec6 | None
    filtered_wrench_6d: Vec6 | None
    cop_wrench_m: Vec3 | None
    cop_pressure_m: Vec3 | None
    free_moment_tz_nm: float | None
    bos_valid: bool
    bos_margin_m: float
    cop_segment_id: int
    gate_alpha: float
    golfer_cog_m: Vec3 | None
    filter_provenance: Any = "raw"
    frame: str = "z_up_rh"
    contact_state: str = "stance"
    ground_z: float = 0.0
    origin: Vec3 = (0.0, 0.0, 0.0)
    system_cog_m: Vec3 | None = None

    def __post_init__(self) -> None:
        """DbC: finite SI vectors, consistent wrenches, unclamped BoS, gate range."""
        set_ = object.__setattr__
        set_(self, "time_s", _num(self.time_s, "time_s"))
        if not isinstance(self.frame, str) or not self.frame.strip() or self.contact_state not in {"stance", "flight", "double_support", "left_only", "right_only"}:
            raise ValueError(f"bad frame/contact_state {self.frame!r}/{self.contact_state!r}")
        for name, size in (("raw_wrench_6d", 6), ("filtered_wrench_6d", 6), ("cop_wrench_m", 3), ("cop_pressure_m", 3), ("golfer_cog_m", 3), ("system_cog_m", 3)):
            set_(self, name, _opt(getattr(self, name), name, size))
        set_(self, "origin", _vec(self.origin, "origin", 3))
        set_(self, "ground_z", _num(self.ground_z, "ground_z"))
        if self.raw_wrench_6d is None and self.filtered_wrench_6d is None:
            raise ValueError("at least one wrench is required")
        if self.filtered_wrench_6d is None:
            set_(self, "filtered_wrench_6d", self.raw_wrench_6d)
        if self.free_moment_tz_nm is not None:
            set_(self, "free_moment_tz_nm", _num(self.free_moment_tz_nm, "free_moment_tz_nm"))
        if not isinstance(self.bos_valid, bool) or isinstance(self.bos_margin_m, bool) or not isinstance(self.bos_margin_m, (int, float)) or math.isinf(float(self.bos_margin_m)):
            raise ValueError("bos_valid must be bool; bos_margin_m finite or NaN, never inf")
        set_(self, "bos_margin_m", float(self.bos_margin_m))
        if isinstance(self.cop_segment_id, bool) or not isinstance(self.cop_segment_id, int) or self.cop_segment_id < -1:
            raise ValueError("cop_segment_id must be int >= -1")
        alpha = _num(self.gate_alpha, "gate_alpha")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("gate_alpha must be in [0, 1]")
        set_(self, "gate_alpha", alpha)
        if not ((isinstance(self.filter_provenance, str) and self.filter_provenance) or hasattr(self.filter_provenance, "label")):
            raise ValueError("filter_provenance must be a label or FilterProvenance")
        if self.bos_valid and not (math.isfinite(self.bos_margin_m) and self.bos_margin_m >= 0):
            raise ValueError("bos_valid requires finite bos_margin_m >= 0 (no silent clamping)")
        if self.bos_valid and (alpha <= 0 or self.contact_state == "flight"):
            raise ValueError("bos_valid requires open gate and non-flight contact")
        if self.cop_wrench_m is not None and self.free_moment_tz_nm is not None:
            exp_tz = compute_free_moment_tz_nm(cast(Vec6, self.filtered_wrench_6d), self.cop_wrench_m, cast(Vec3, self.origin))
            if abs(exp_tz - self.free_moment_tz_nm) > 1e-9 * max(1.0, abs(exp_tz)):
                raise ValueError("free_moment_tz_nm inconsistent with wrench/CoP/origin")

    @property
    def golfer_cog_ground_proj_m(self) -> Vec3 | None:
        """Golfer CoG on z = ground_z, or None when unavailable."""
        return None if self.golfer_cog_m is None else golfer_cog_ground_projection_m(self.golfer_cog_m, self.ground_z)

    @property
    def provenance_label(self) -> str:
        """Short filter provenance label."""
        return self.filter_provenance if isinstance(self.filter_provenance, str) else str(self.filter_provenance.label)

    @classmethod
    def build(cls, *, time_s: float, contacts: Sequence[ContactPointRecord] = (), raw_wrench_6d: Sequence[float] | None = None, filtered_wrench_6d: Sequence[float] | None = None, foot_hull: Sequence[tuple[float, float]] | None = None, ground: GroundPlane | None = None, cog: CogState | None = None, meta: OutputMeta | None = None) -> SimulationOutput:
        """Build from contacts (origin-transported wrench) or an explicit 6D wrench; CoP is height-aware from the filtered wrench.

        DbC: grouped carriers stay un-validated value objects on purpose --
        ``build`` checks the ground plane here and ``SimulationOutput.
        __post_init__`` enforces the remaining invariants, so each rule lives once.
        """
        g, cg, mt = ground or GroundPlane(), cog or CogState(), meta or OutputMeta()
        org, gz = cast(Vec3, _vec(g.origin, "origin", 3)), _num(g.ground_z, "ground_z")
        if raw_wrench_6d is None and filtered_wrench_6d is None and contacts:
            f, m, _ = compute_wrench_cop(contacts, origin=org, ground_z=gz, min_fz=0.0)
            raw_wrench_6d = (*f, *m)
        raw, filt = _opt(raw_wrench_6d, "raw_wrench_6d", 6), _opt(filtered_wrench_6d, "filtered_wrench_6d", 6) or _opt(raw_wrench_6d, "raw_wrench_6d", 6)
        if filt is None:
            raise ValueError("raw_wrench_6d or contacts are required")
        alpha, inactive = _num(mt.gate_alpha, "gate_alpha"), mt.contact_state == "flight" or _num(mt.gate_alpha, "gate_alpha") <= 0
        cop = None
        if not inactive and filt[2] > _num(g.min_fz_n, "min_fz_n"):
            arr = center_of_pressure(np.asarray(filt[:3], float), np.asarray(filt[3:], float) + np.cross(np.asarray(org), np.asarray(filt[:3])), ground_height_m=gz, min_fz=0.0)
            cop = None if arr is None else (float(arr[0]), float(arr[1]), float(arr[2]))
        if foot_hull is not None and cop is not None and not inactive:
            margin, bos_valid = float(signed_distance_to_polygon_2d((cop[0], cop[1]), list(foot_hull))), None
            bos_valid = margin >= 0
        elif cop is not None and not inactive:
            margin, bos_valid = 0.0, True
        else:
            margin, bos_valid = NAN, False
        return cls(time_s=time_s, raw_wrench_6d=cast("Vec6 | None", raw), filtered_wrench_6d=cast(Vec6, filt), cop_wrench_m=cop, cop_pressure_m=compute_pressure_centroid(contacts, ground_z=gz) if contacts else None, free_moment_tz_nm=None if cop is None else compute_free_moment_tz_nm(filt, cop, org), bos_valid=bos_valid, bos_margin_m=margin, cop_segment_id=mt.cop_segment_id, gate_alpha=alpha, golfer_cog_m=cg.golfer_cog_m, filter_provenance=mt.filter_provenance, frame=mt.frame, contact_state=mt.contact_state, ground_z=gz, origin=org, system_cog_m=cg.system_cog_m)

    def to_dict(self) -> dict[str, Any]:
        """Serialize field values; structured provenance becomes its vars dict."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        if not isinstance(self.filter_provenance, str):
            out["filter_provenance"] = dict(vars(self.filter_provenance))
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SimulationOutput:
        """Rebuild from ``to_dict`` (structured provenance returns as its label)."""
        kw: dict[str, Any] = {}
        for name in ("raw_wrench_6d", "filtered_wrench_6d", "cop_wrench_m", "cop_pressure_m", "golfer_cog_m", "system_cog_m", "origin"):
            kw[name] = tuple(data[name]) if data.get(name) else ((0.0, 0.0, 0.0) if name == "origin" else None)
        prov = data.get("filter_provenance", "raw")
        if isinstance(prov, Mapping):
            prov = "zero_phase_butterworth" if prov.get("applied") else "raw_fallback"
        return cls(time_s=float(data["time_s"]), free_moment_tz_nm=data.get("free_moment_tz_nm"), bos_valid=bool(data["bos_valid"]), bos_margin_m=float(data["bos_margin_m"]), cop_segment_id=int(data["cop_segment_id"]), gate_alpha=float(data["gate_alpha"]), filter_provenance=prov, frame=str(data.get("frame", "z_up_rh")), contact_state=str(data.get("contact_state", "stance")), ground_z=float(data.get("ground_z", 0.0)), **kw)

CanonicalSimulationOutput = SimulationOutput
# fmt: on
