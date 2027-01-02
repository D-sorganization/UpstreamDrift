"""Scapula-follow and girdle skin-gap/stretch contract (#15279, refs #15150).

Pure-NumPy evaluator for the skinned_cc0 shoulder-girdle band. The scapula is
swept (as a linear-blend translation along ``scapula_axis``) across fractions
of its joint range; every pose must keep the girdle skin a closed 2-manifold,
seam pairs may not open beyond their bind distance by ``max_seam_gap_m``, edge
stretch ``L(q)/L(q0)`` stays inside the band, and the band centroid follows the
scapula by ``min_scapula_follow_ratio`` once at least one sample is strictly
above ``min_scapula_disp_m``. A second guardrail keeps the visual
skin out of the analytic physics model. Callers pass flat mappings (no MuJoCo
or spec-builder reach-through). Bounds:
``assets/body_skin_cc0/scapula_follow_settings.json``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .body_skin_mesh import boundary_edges

Array = NDArray[np.float64]

_REQUIRED_ANALYTIC_ARRAY_KEYS = (
    "body_mass",
    "body_inertia",
    "body_ipos",
    "jnt_range",
)
_OPTIONAL_ANALYTIC_ARRAY_KEYS = (
    "jnt_pos",
    "jnt_axis",
)
_ANALYTIC_ARRAY_KEYS = _REQUIRED_ANALYTIC_ARRAY_KEYS + _OPTIONAL_ANALYTIC_ARRAY_KEYS
_NON_COLLIDING_KEYS = ("skin_contype", "skin_conaffinity")


def _real(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    return float(value)


def _exact_int(name: str, value: Any) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {value!r}")
    return int(value)


def _positive_float(name: str, value: Any) -> float:
    out = _real(name, value)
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
        names = [f.name for f in fields(cls) if f.type == "float"]
        scalars = {k: _positive_float(k, raw[k]) for k in names}
        if scalars["min_scapula_follow_ratio"] > 1.0:
            raise ValueError("min_scapula_follow_ratio must be <= 1.0")
        if not scalars["min_edge_stretch_ratio"] < 1.0:
            raise ValueError("min_edge_stretch_ratio must be < 1.0")
        if not scalars["max_edge_stretch_ratio"] > 1.0:
            raise ValueError("max_edge_stretch_ratio must be > 1.0")
        alphas = tuple(_unit_fraction(a) for a in raw["sweep_alphas"])
        if not alphas:
            raise ValueError("sweep_alphas must not be empty")
        nq = _exact_int("expected_nq", raw["expected_nq"])
        if nq <= 0:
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
    if not 0.0 <= _real("sweep alpha", value) <= 1.0:
        raise ValueError(f"sweep alpha must lie in [0, 1], got {value!r}")
    return float(value)


def _unit_axis(value: Sequence[Any] | Array) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"scapula_axis must be a finite non-zero 3-vector: {value!r}")
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_ or value.shape != (3,):
            raise ValueError(
                f"scapula_axis must be a finite non-zero 3-vector: {value!r}"
            )
        axis = value.astype(np.float64, copy=False)
    else:
        items = list(value)
        if len(items) != 3:
            raise ValueError(
                f"scapula_axis must be a finite non-zero 3-vector: {value!r}"
            )
        axis = np.asarray(
            [_real("scapula_axis", item) for item in items], dtype=np.float64
        )
    norm = float(np.linalg.norm(axis))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"scapula_axis must be a finite non-zero 3-vector: {value!r}")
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


@dataclass(frozen=True)
class _GirdleSurface:
    """Checked topology and bind measurements shared by all poses of a sweep."""

    bind: Array
    edges: NDArray[np.int64]
    bind_len: Array
    seam_pairs: NDArray[np.int64]
    girdle_ids: NDArray[np.int64]
    boundary_count: int
    nonmanifold_count: int


def _indices(
    key: str, values: Any, width: int | None, n_verts: int
) -> NDArray[np.int64]:
    # Preserve mixed Python sequences until booleans have been ruled out.
    arr = np.asarray(values, dtype=None if isinstance(values, np.ndarray) else object)
    shape_ok = (
        arr.ndim == 1 if width is None else arr.ndim == 2 and arr.shape[1] == width
    )
    if not shape_ok or (arr.size == 0 and key != "seam_pairs"):
        raise ValueError(f"{key} has invalid shape {arr.shape}")
    if arr.dtype.kind == "O":
        integers = all(
            isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_))
            for i in arr.flat
        )
    else:
        integers = arr.dtype.kind in "iu"
    if arr.size and not integers:
        raise ValueError(f"{key} must contain integer vertex indices")
    if arr.size and (arr.min() < 0 or arr.max() >= n_verts):
        raise ValueError(f"{key} index out of range for {n_verts} vertices")
    return arr.astype(np.int64, copy=False)


def _bind_surface(
    bind_verts: Array, faces: Any, seam_pairs: Any, girdle_ids: Any
) -> _GirdleSurface:
    bind = np.asarray(bind_verts, dtype=np.float64)
    if (
        bind.ndim != 2
        or bind.shape[1] != 3
        or not len(bind)
        or not np.isfinite(bind).all()
    ):
        raise ValueError("bind_verts must be a non-empty finite (V, 3) array")
    faces = _indices("faces", faces, 3, len(bind))
    seams = _indices("seam_pairs", seam_pairs, 2, len(bind))
    girdle = _indices("girdle_vertex_ids", girdle_ids, None, len(bind))

    # Two copies of one triangle also give every edge incidence two.
    if len(np.unique(np.sort(faces, axis=1), axis=0)) != len(faces):
        raise ValueError("faces contain a duplicate triangle")
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    bind_len = np.linalg.norm(bind[edges[:, 0]] - bind[edges[:, 1]], axis=1)
    if np.any(bind_len <= 0.0):
        raise ValueError("faces contain a zero-length edge in the bind pose")
    return _GirdleSurface(
        bind=bind,
        edges=edges,
        bind_len=bind_len,
        seam_pairs=seams,
        girdle_ids=girdle,
        boundary_count=len(boundary_edges(faces)),
        nonmanifold_count=int(np.count_nonzero(counts > 2)),
    )


def evaluate_girdle_surface_at_pose(
    bind_verts: Array,
    posed_verts: Array,
    faces: NDArray[np.int64],
    seam_pairs: NDArray[np.int64],
    girdle_ids: NDArray[np.int64],
    scapula_disp_vec: Array,
    alpha: float = 0.0,
) -> GirdlePoseMetrics:
    """Topology, seam opening beyond bind distance, edge stretch, and centroid
    follow (projected on the scapula displacement; 0 when it is still).

    Preconditions: ``bind_verts`` and ``posed_verts`` are finite ``(V, 3)``
    arrays of matching shape, ``scapula_disp_vec`` is a finite ``(3,)`` vector,
    and ``alpha`` lies in ``[0, 1]``. Vertex indices must be integers in
    ``[0, V)``. Each triangle must be unique regardless of vertex order.
    """
    surface = _bind_surface(bind_verts, faces, seam_pairs, girdle_ids)
    return _pose_metrics(surface, posed_verts, scapula_disp_vec, alpha)


def _pose_metrics(
    surface: _GirdleSurface, posed_verts: Array, scapula_disp_vec: Array, alpha: float
) -> GirdlePoseMetrics:
    alpha = _unit_fraction(alpha)
    bind, edges = surface.bind, surface.edges
    seam_pairs, girdle_ids = surface.seam_pairs, surface.girdle_ids
    posed = np.asarray(posed_verts, dtype=np.float64)
    disp_vec = np.asarray(scapula_disp_vec, dtype=np.float64)
    if posed.shape != bind.shape:
        raise ValueError(
            f"posed_verts shape {posed.shape} must match bind_verts {bind.shape}"
        )
    if not np.all(np.isfinite(posed)):
        raise ValueError("posed_verts must contain only finite values")
    if disp_vec.shape != (3,) or not np.all(np.isfinite(disp_vec)):
        raise ValueError("scapula_disp_vec must be a finite (3,) vector")
    posed_len = np.linalg.norm(posed[edges[:, 0]] - posed[edges[:, 1]], axis=1)
    stretch = posed_len / surface.bind_len

    def _seam(verts: Array) -> Array:
        return np.linalg.norm(verts[seam_pairs[:, 0]] - verts[seam_pairs[:, 1]], axis=1)

    gap = np.append(np.maximum(_seam(posed) - _seam(bind), 0.0), 0.0)
    disp = float(np.linalg.norm(disp_vec))
    shift = posed[girdle_ids].mean(axis=0) - bind[girdle_ids].mean(axis=0)
    follow = float(shift @ disp_vec) / disp**2 if disp > 0.0 else 0.0
    return GirdlePoseMetrics(
        alpha=alpha,
        scapula_disp_m=disp,
        follow_ratio=follow,
        max_seam_gap_m=float(gap.max()),
        min_edge_stretch_ratio=float(stretch.min()),
        max_edge_stretch_ratio=float(stretch.max()),
        boundary_edges=surface.boundary_count,
        nonmanifold_edges=surface.nonmanifold_count,
    )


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
    if not all(
        math.isfinite(val)
        for val in (
            pm.scapula_disp_m,
            pm.follow_ratio,
            pm.max_seam_gap_m,
            pm.min_edge_stretch_ratio,
            pm.max_edge_stretch_ratio,
        )
    ):
        failures.append("non-finite girdle pose metric")
    if pm.boundary_edges or pm.nonmanifold_edges:
        failures.append(
            f"boundary_edges={pm.boundary_edges}, "
            f"nonmanifold_edges={pm.nonmanifold_edges}"
        )
    if pm.max_seam_gap_m > s.max_seam_gap_m:
        failures.append(f"seam_gap {pm.max_seam_gap_m:.4g} m > {s.max_seam_gap_m}")
    lo, hi = pm.min_edge_stretch_ratio, pm.max_edge_stretch_ratio
    if lo < s.min_edge_stretch_ratio or hi > s.max_edge_stretch_ratio:
        failures.append(f"edge stretch [{lo:.3f}, {hi:.3f}] outside settings band")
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

    The bind surface is checked once. Faces, seam pairs and girdle vertex
    IDs use zero-based integer indices. Reordered copies of a triangle are
    invalid even when every edge occurs twice. Edge incidence alone cannot
    establish the absence of self-intersections.

    At least one sampled displacement must be strictly above
    ``min_scapula_disp_m``. Raises ``ValueError`` naming an unmeasurable
    sweep or the first failing pose and metric; on success returns one
    metric record per ``settings.sweep_alphas`` entry.
    """
    if not isinstance(rig, Mapping):
        raise TypeError(f"rig must be a mapping, got {type(rig).__name__}")
    surface = _bind_surface(
        rig["bind_vertices_m"],
        rig["faces"],
        rig["seam_pairs"],
        rig["girdle_vertex_ids"],
    )
    verts = surface.bind
    raw_range = rig["jnt_range_m"]
    if isinstance(raw_range, (str, bytes)) or len(raw_range) != 2:
        raise ValueError(f"jnt_range_m must hold (lo, hi), got {raw_range!r}")
    lo = _real("jnt_range_m[0]", raw_range[0])
    hi = _real("jnt_range_m[1]", raw_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError(f"jnt_range_m must be finite with lo < hi, got {(lo, hi)}")
    scap_w, err = _rig_weights(rig, len(verts), settings.weight_sum_tol)
    axis = np.asarray(settings.scapula_axis, dtype=np.float64)
    metrics = []
    measurable = False
    for alpha in settings.sweep_alphas:
        disp_vec = (lo + alpha * (hi - lo)) * axis
        posed = verts + scap_w[:, None] * disp_vec[None, :]
        pm = _pose_metrics(surface, posed, disp_vec, alpha)
        _check_pose(pm, settings)
        if pm.scapula_disp_m > settings.min_scapula_disp_m:
            measurable = True
        metrics.append(pm)
    if not measurable:
        raise ValueError(
            "no sampled scapula displacement exceeded "
            f"min_scapula_disp_m={settings.min_scapula_disp_m:g} m"
        )
    return ScapulaFollowReport(pose_metrics=tuple(metrics), max_weight_sum_err=err)


def verify_analytic_only_mass_guardrail(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    settings: ScapulaFollowSettings,
) -> None:
    """Raise ``ValueError``/``TypeError`` if skinning leaked into analytic physics.

    Preconditions: ``baseline`` and ``candidate`` are mappings with integer
    ``nq == settings.expected_nq``, ``candidate`` sets
    ``visual_mesh_mass_integrated is False`` and integer collision flags ``0``,
    ``baseline`` supplies every key in ``_REQUIRED_ANALYTIC_ARRAY_KEYS``, and
    any optional joint key (``jnt_pos``, ``jnt_axis``) appears in both or
    neither. Every checked array must be non-empty, finite, and match within
    ``settings.physics_atol``.
    """
    for name, snap in (("baseline", baseline), ("candidate", candidate)):
        if not isinstance(snap, Mapping):
            raise TypeError(f"{name} must be a mapping, got {type(snap).__name__}")
        nq = _exact_int(f"{name}.nq", snap.get("nq"))
        if nq != settings.expected_nq:
            raise ValueError(f"{name} nq={nq} != {settings.expected_nq}")
    if candidate.get("visual_mesh_mass_integrated") is not False:
        raise ValueError("visual mesh mass was integrated; physics must stay analytic")
    for key in _NON_COLLIDING_KEYS:
        flag = _exact_int(key, candidate.get(key))
        if flag != 0:
            raise ValueError(f"{key} must be 0 for visual skin, got {flag}")
    missing = [key for key in _REQUIRED_ANALYTIC_ARRAY_KEYS if key not in baseline]
    if missing:
        raise ValueError(f"baseline missing required analytic physics keys: {missing}")
    for key in _ANALYTIC_ARRAY_KEYS:
        in_base, in_cand = key in baseline, key in candidate
        if not in_base and not in_cand:
            continue
        if in_base != in_cand:
            raise ValueError(
                f"{key} must be present in both baseline and candidate snapshots"
            )
        ref = np.asarray(baseline[key], dtype=np.float64)
        got = np.asarray(candidate[key], dtype=np.float64)
        if ref.size == 0 or not np.all(np.isfinite(ref)):
            raise ValueError(f"baseline {key} must be a non-empty finite array")
        if got.size == 0 or not np.all(np.isfinite(got)):
            raise ValueError(f"candidate {key} must be a non-empty finite array")
        if got.shape != ref.shape or not np.allclose(
            got, ref, rtol=0.0, atol=settings.physics_atol
        ):
            raise ValueError(f"{key} drifted from the analytic baseline")
