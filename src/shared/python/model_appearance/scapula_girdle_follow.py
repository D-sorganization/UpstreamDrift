"""Scapula-follow and girdle skin-gap/stretch contract (#15279, refs #15150).

Pure NumPy evaluator for the skinned_cc0 shoulder-girdle band. A rig snapshot
(bind vertices, faces, per-bone linear-blend weights, seam pairs and the
scapula joint range) is swept across fractions of the joint range; at every
pose the girdle skin must stay a closed 2-manifold, its seam pairs must not
open beyond ``max_seam_gap_m``, every edge's stretch ratio ``L(q) / L(q0)``
must stay inside the configured band, and the band centroid must follow the
scapula by at least ``min_scapula_follow_ratio``.

The scapula coordinate is modelled as a translation along ``scapula_axis``
(protraction); skinning is linear blend, so a vertex moves by the sum of its
scapula weights times the scapula displacement. Callers pass flat mappings, so
this module never reaches into MuJoCo or the spec builder.

A second guardrail confirms the visual skin never feeds the physics model: the
analytic mass, inertia, frame and joint arrays must match a baseline to
``physics_atol``, the skin must not collide and no visual-mesh mass may be
integrated. All bounds come from
``assets/body_skin_cc0/scapula_follow_settings.json``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .body_skin_mesh import boundary_edges

Array = NDArray[np.float64]

_SCALAR_KEYS = (
    "min_scapula_disp_m",
    "min_scapula_follow_ratio",
    "max_seam_gap_m",
    "min_edge_stretch_ratio",
    "max_edge_stretch_ratio",
    "weight_sum_tol",
    "physics_atol",
)
_ANALYTIC_ARRAY_KEYS = (
    "body_mass",
    "body_inertia",
    "body_ipos",
    "jnt_pos",
    "jnt_axis",
    "jnt_range",
)
_NON_COLLIDING_KEYS = ("skin_contype", "skin_conaffinity")


def _positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return out


@dataclass(frozen=True)
class ScapulaFollowSettings:
    """Validated sweep fractions and bounds; see the module docstring."""

    sweep_alphas: tuple[float, ...]
    scapula_axis: tuple[float, float, float]
    min_scapula_disp_m: float
    min_scapula_follow_ratio: float
    max_seam_gap_m: float
    min_edge_stretch_ratio: float
    max_edge_stretch_ratio: float
    weight_sum_tol: float
    physics_atol: float
    expected_nq: int

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ScapulaFollowSettings:
        """Build settings, raising ``ValueError``/``TypeError`` on any bad value."""
        missing = [k for k in cls.__dataclass_fields__ if k not in raw]
        if missing:
            raise ValueError(f"scapula follow settings missing {missing}")
        scalars = {k: _positive_float(k, raw[k]) for k in _SCALAR_KEYS}
        if scalars["min_scapula_follow_ratio"] > 1.0:
            raise ValueError("min_scapula_follow_ratio must be <= 1.0")
        if not scalars["min_edge_stretch_ratio"] < 1.0:
            raise ValueError("min_edge_stretch_ratio must be < 1.0")
        if not scalars["max_edge_stretch_ratio"] > 1.0:
            raise ValueError("max_edge_stretch_ratio must be > 1.0")
        alphas = tuple(_unit_fraction(a) for a in raw["sweep_alphas"])
        if not alphas:
            raise ValueError("sweep_alphas must not be empty")
        nq = raw["expected_nq"]
        if isinstance(nq, bool) or not isinstance(nq, int) or nq <= 0:
            raise TypeError(f"expected_nq must be a positive int, got {nq!r}")
        return cls(
            sweep_alphas=alphas,
            scapula_axis=_unit_axis(raw["scapula_axis"]),
            expected_nq=nq,
            **scalars,
        )

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready mapping that ``from_dict`` accepts."""
        out = asdict(self)
        out["sweep_alphas"] = list(self.sweep_alphas)
        out["scapula_axis"] = list(self.scapula_axis)
        return out


def _unit_fraction(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"sweep alpha must be a real number, got {value!r}")
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"sweep alpha must lie in [0, 1], got {value!r}")
    return float(value)


def _unit_axis(value: Sequence[Any]) -> tuple[float, float, float]:
    axis = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(axis)) if axis.shape == (3,) else 0.0
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"scapula_axis must be a finite non-zero 3-vector: {value}")
    x, y, z = (axis / norm).tolist()
    return (x, y, z)


def load_scapula_follow_settings(path: Path) -> ScapulaFollowSettings:
    """Read and validate the settings JSON at ``path``."""
    return ScapulaFollowSettings.from_dict(json.loads(path.read_text("utf-8")))


@dataclass(frozen=True)
class GirdlePoseMetrics:
    """Surface and follow metrics of the girdle band at one sweep pose."""

    alpha: float
    scapula_disp_m: float
    follow_ratio: float
    max_seam_gap_m: float
    min_edge_stretch_ratio: float
    max_edge_stretch_ratio: float
    boundary_edges: int
    nonmanifold_edges: int


@dataclass(frozen=True)
class ScapulaFollowReport:
    """One ``GirdlePoseMetrics`` per sweep alpha, plus the worst weight-sum error."""

    pose_metrics: tuple[GirdlePoseMetrics, ...]
    max_weight_sum_err: float


def _unique_edges(faces: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[Any]]:
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return unique, counts


def evaluate_girdle_surface_at_pose(
    bind_verts: Array,
    posed_verts: Array,
    faces: NDArray[np.int64],
    seam_pairs: NDArray[np.int64],
    girdle_ids: NDArray[np.int64],
    scapula_disp_vec: Array,
    alpha: float = 0.0,
) -> GirdlePoseMetrics:
    """Measure topology, seam opening, edge stretch and follow at one pose.

    ``max_seam_gap_m`` is how far any seam pair separated beyond its bind
    distance; ``follow_ratio`` is the girdle centroid's displacement along the
    scapula displacement divided by that displacement (0 when it is still).
    """
    edges, counts = _unique_edges(faces)
    bind_len = np.linalg.norm(bind_verts[edges[:, 0]] - bind_verts[edges[:, 1]], axis=1)
    if np.any(bind_len <= 0.0):
        raise ValueError("faces contain a zero-length edge in the bind pose")
    posed_len = np.linalg.norm(
        posed_verts[edges[:, 0]] - posed_verts[edges[:, 1]], axis=1
    )
    stretch = posed_len / bind_len

    def _seam(verts: Array) -> Array:
        return np.linalg.norm(verts[seam_pairs[:, 0]] - verts[seam_pairs[:, 1]], axis=1)

    gap = (
        np.maximum(_seam(posed_verts) - _seam(bind_verts), 0.0)
        if len(seam_pairs)
        else np.zeros(1)
    )
    disp = float(np.linalg.norm(scapula_disp_vec))
    shift = posed_verts[girdle_ids].mean(axis=0) - bind_verts[girdle_ids].mean(axis=0)
    follow = float(shift @ scapula_disp_vec) / disp**2 if disp > 0.0 else 0.0
    return GirdlePoseMetrics(
        alpha=alpha,
        scapula_disp_m=disp,
        follow_ratio=follow,
        max_seam_gap_m=float(gap.max()),
        min_edge_stretch_ratio=float(stretch.min()),
        max_edge_stretch_ratio=float(stretch.max()),
        boundary_edges=len(boundary_edges(faces)),
        nonmanifold_edges=int(np.count_nonzero(counts > 2)),
    )


def _rig_arrays(
    rig: Mapping[str, Any],
) -> tuple[Array, NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    verts = np.asarray(rig["bind_vertices_m"], dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3 or not np.all(np.isfinite(verts)):
        raise ValueError("bind_vertices_m must be a finite (V, 3) array")
    index_arrays = []
    for key, width in (("faces", 3), ("seam_pairs", 2), ("girdle_vertex_ids", None)):
        arr = np.asarray(rig[key], dtype=np.int64)
        shape_ok = (
            arr.ndim == 1 if width is None else arr.ndim == 2 and arr.shape[1] == width
        )
        if not shape_ok or arr.size == 0 and key != "seam_pairs":
            raise ValueError(f"{key} has invalid shape {arr.shape}")
        if arr.size and (arr.min() < 0 or arr.max() >= len(verts)):
            raise ValueError(f"{key} index out of range for {len(verts)} vertices")
        index_arrays.append(arr)
    faces, seams, girdle = index_arrays
    return verts, faces, seams, girdle


def _rig_weights(
    rig: Mapping[str, Any], n_verts: int, tol: float
) -> tuple[Array, float]:
    """Return the summed scapula weight per vertex and the worst sum error."""
    weights = {
        str(bone): np.asarray(w, dtype=np.float64) for bone, w in rig["weights"].items()
    }
    if any(
        w.shape != (n_verts,) or not np.all(np.isfinite(w)) for w in weights.values()
    ):
        raise ValueError(f"every weight array must be finite with shape ({n_verts},)")
    scapula_bones = [bone for bone in weights if "scapula" in bone]
    if not scapula_bones:
        raise ValueError("weights must include at least one scapula bone")
    stacked = np.vstack(list(weights.values()))
    if np.any(stacked < 0.0):
        raise ValueError("skin weights must not be negative")
    err = float(np.max(np.abs(stacked.sum(axis=0) - 1.0)))
    if err > tol:
        raise ValueError(f"skin weights break partition of unity: error {err:.3g}")
    return np.sum([weights[b] for b in scapula_bones], axis=0), err


def _check_pose(pm: GirdlePoseMetrics, s: ScapulaFollowSettings) -> None:
    failures = []
    if pm.boundary_edges or pm.nonmanifold_edges:
        failures.append(
            f"boundary_edges={pm.boundary_edges}, "
            f"nonmanifold_edges={pm.nonmanifold_edges}"
        )
    if pm.max_seam_gap_m > s.max_seam_gap_m:
        failures.append(f"seam_gap {pm.max_seam_gap_m:.4g} m > {s.max_seam_gap_m}")
    if not (
        s.min_edge_stretch_ratio
        <= pm.min_edge_stretch_ratio
        <= pm.max_edge_stretch_ratio
        <= s.max_edge_stretch_ratio
    ):
        failures.append(
            f"edge stretch [{pm.min_edge_stretch_ratio:.3f}, "
            f"{pm.max_edge_stretch_ratio:.3f}] outside "
            f"[{s.min_edge_stretch_ratio}, {s.max_edge_stretch_ratio}]"
        )
    moved = pm.scapula_disp_m > s.min_scapula_disp_m
    if moved and pm.follow_ratio < s.min_scapula_follow_ratio:
        failures.append(
            f"follow_ratio {pm.follow_ratio:.3f} < {s.min_scapula_follow_ratio}"
        )
    if failures:
        raise ValueError(f"girdle skin at alpha={pm.alpha}: " + "; ".join(failures))


def audit_scapula_follow_sweep(
    rig: Mapping[str, Any], settings: ScapulaFollowSettings
) -> ScapulaFollowReport:
    """Sweep the scapula across ``jnt_range_m`` and enforce every bound.

    Raises ``ValueError`` naming the first failing pose and metric; on success
    returns one metric record per ``settings.sweep_alphas`` entry.
    """
    verts, faces, seams, girdle = _rig_arrays(rig)
    lo, hi = (float(v) for v in rig["jnt_range_m"])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError(f"jnt_range_m must be finite with lo < hi, got {(lo, hi)}")
    scap_w, err = _rig_weights(rig, len(verts), settings.weight_sum_tol)
    axis = np.asarray(settings.scapula_axis, dtype=np.float64)
    metrics = []
    for alpha in settings.sweep_alphas:
        disp_vec = (lo + alpha * (hi - lo)) * axis
        posed = verts + scap_w[:, None] * disp_vec[None, :]
        pm = evaluate_girdle_surface_at_pose(
            verts, posed, faces, seams, girdle, disp_vec, alpha
        )
        _check_pose(pm, settings)
        metrics.append(pm)
    return ScapulaFollowReport(pose_metrics=tuple(metrics), max_weight_sum_err=err)


def verify_analytic_only_mass_guardrail(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    settings: ScapulaFollowSettings,
) -> None:
    """Raise ``ValueError`` if skinning leaked into the analytic physics model."""
    for name, snap in (("baseline", baseline), ("candidate", candidate)):
        if snap.get("nq") != settings.expected_nq:
            raise ValueError(f"{name} nq={snap.get('nq')} != {settings.expected_nq}")
    if candidate.get("visual_mesh_mass_integrated") is not False:
        raise ValueError("visual mesh mass was integrated; physics must stay analytic")
    for key in _NON_COLLIDING_KEYS:
        if candidate.get(key) != 0:
            raise ValueError(
                f"{key} must be 0 for visual skin, got {candidate.get(key)}"
            )
    for key in _ANALYTIC_ARRAY_KEYS:
        if key not in baseline:
            continue
        ref = np.asarray(baseline[key], dtype=np.float64)
        got = np.asarray(candidate.get(key, np.nan), dtype=np.float64)
        if got.shape != ref.shape or not np.allclose(
            got, ref, rtol=0.0, atol=settings.physics_atol
        ):
            raise ValueError(f"{key} drifted from the analytic baseline")
