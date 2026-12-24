"""Deterministic multi-view identity fitting on the canonical head (#16719).

NecroMatcher Phase 1 slice 2: several photos of one head become one shared
:class:`~head_identity.HeadIdentity`. Photos arrive with their landmarks
already aligned into the canonical head-length frame by the per-photo pose
stage (the next slice's adapters), so only the linear part remains: one shared
identity delta plus a per-view expression nuisance. The solve is bounded,
deterministic CPU least squares (SciPy ``lsq_linear``, box ``[-1, 1]``: no
extrapolation past one full slider); if combined full columns would still pass
the identity bound, coefficients shrink to it, each view's expression
re-solves, and the misfit survives as a reported ``view_rms`` -- a bad fit
degrades into a residual, not a spiked mesh.

The basis is license-clean and in-repo: masked :mod:`head_morph` control warps
(linear in the controls) with sealed-landmark rows zeroed by
:func:`face_weights`; a transferred MPFB2/MakeHuman basis later drops into the
same record, no GPL/AGPL import, checkpoint or photograph read here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import lsq_linear

from src.shared.python.model_appearance.geometry import Array
from src.shared.python.model_appearance.head_identity import (
    DEFAULT_MAX_SHIFT_HEAD_LENGTHS,
    HeadIdentity,
    IdentityBoundary,
    face_weights,
    landmark_rms,
    largest_safe_scale,
)
from src.shared.python.model_appearance.head_morph import HeadMorph, warp_vertices

# HeadMorph bounds every control to [-0.2, 0.2]: coefficient 1.0 is one full
# artistic slider, so the solve's [-1, 1] box forbids extrapolation past it.
DEFAULT_IDENTITY_CONTROLS = (
    "width", "jaw", "nose", "cheeks", "chin", "brow",
    "nose_width", "nose_bridge", "nose_length", "face_length",
)  # fmt: skip
# A photo shows a smile or a squint, not a face shape, so these move per view.
DEFAULT_EXPRESSION_CONTROLS = ("mouth", "eyes", "eye_opening")
_MORPH_CONTROL_NAMES = frozenset(item.name for item in fields(HeadMorph))


def _matrix(name: str, value: object, shape: tuple[int, ...]) -> Array:
    """A finite float array of exactly ``shape`` (-1 admits any real size)."""
    out = np.asarray(value, dtype=float)
    if out.ndim != len(shape) or any(
        want >= 0 and got != want for want, got in zip(shape, out.shape, strict=True)
    ):
        raise ValueError(f"{name} must have shape {shape}, got {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must be finite")
    return out


def _landmark_index(vertex_count: int, value: object) -> NDArray[np.int64]:
    """Unique in-range vertex indices, one landmark row per photo observation."""
    index = np.asarray(value)
    if (
        index.ndim != 1
        or index.size == 0
        or not np.issubdtype(index.dtype, np.integer)
        or index.min() < 0
        or index.max() >= vertex_count
        or len(np.unique(index)) != len(index)
    ):
        raise ValueError(f"vertex_indices must be unique in-range, got {index.shape}")
    return index.astype(np.int64)


@dataclass(frozen=True)
class FaceBasis:
    """A masked, bounded linear shape basis on chosen canonical landmarks.

    Rows hold, per landmark vertex, the head-length delta one unit of a column
    produces. Preconditions: finite (V, 3) ``bind``; unique in-range non-empty
    ``vertex_indices``; finite (L, 3, K) bases with K >= 1 for identity; sealed
    landmark rows exactly zero; no full column past ``max_shift`` head lengths.

    ``dense_identity`` optionally carries the same identity columns over every
    one of the ``V`` bind vertices, so one fit can move the whole face rather
    than the landmark rows alone; it is the only form a rigged deformation
    survives. Preconditions when present: shape (V, 3, K), finite, rows at
    ``vertex_indices`` bitwise equal to ``identity``, sealed rows exactly zero,
    no column past ``max_shift``.
    """

    bind: Array
    vertex_indices: NDArray[np.int64]
    identity: Array
    expression: Array
    boundary: IdentityBoundary = IdentityBoundary()
    max_shift: float = DEFAULT_MAX_SHIFT_HEAD_LENGTHS
    dense_identity: Array | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_shift) or self.max_shift <= 0.0:
            raise ValueError("max_shift must be positive and finite")
        bind = _matrix("head bind positions", self.bind, (-1, 3))
        object.__setattr__(self, "bind", bind)
        index = _landmark_index(len(bind), self.vertex_indices)
        object.__setattr__(self, "vertex_indices", index)
        bases = {}
        for name in ("identity", "expression"):
            basis = _matrix(f"{name} basis", getattr(self, name), (len(index), 3, -1))
            if not basis.shape[2] and name == "identity":
                raise ValueError("the identity basis needs at least one column")
            bases[name] = basis
        sealed = face_weights(bind, self.boundary)[index] == 0.0
        if np.any(bases["identity"][sealed]) or np.any(bases["expression"][sealed]):
            raise ValueError(
                f"a basis column moves {int(sealed.sum())} sealed landmark vertices"
            )
        for name, basis in bases.items():
            norms = np.linalg.norm(basis, axis=1)
            reach = float(norms.max()) if norms.size else 0.0
            if reach > self.max_shift:
                raise ValueError(
                    f"the {name} basis has a column past the {self.max_shift} "
                    f"head-length bound (worst {reach:.4f})"
                )
            object.__setattr__(self, name, basis)
        if self.dense_identity is not None:
            _set_dense_identity(self, bind)


def _set_dense_identity(basis: FaceBasis, bind: Array) -> None:
    """Validate the whole-mesh identity columns and store them as an array."""
    columns = basis.identity.shape[2]
    want = (len(bind), 3, columns)
    dense = np.asarray(basis.dense_identity, dtype=float)
    if dense.shape != want or not np.isfinite(dense).all():
        raise ValueError(
            f"the dense identity basis must have shape {want} and be finite, "
            f"got {dense.shape}"
        )
    if not np.array_equal(dense[basis.vertex_indices], basis.identity):
        raise ValueError(
            "the dense identity basis disagrees with the landmark rows: row i "
            "of both must carry the same delta"
        )
    sealed = face_weights(bind, basis.boundary) == 0.0
    if np.any(dense[sealed]):
        raise ValueError(
            f"the dense identity basis moves {int(sealed.sum())} sealed vertices; "
            "the hairline, ear and neck mask must zero them"
        )
    reach = float(np.linalg.norm(dense, axis=1).max(initial=0.0))
    if reach > basis.max_shift:
        raise ValueError(
            f"the dense identity basis has a column past the {basis.max_shift} "
            f"head-length bound (worst {reach:.4f})"
        )
    object.__setattr__(basis, "dense_identity", dense)


def _control_columns(
    bind: Array, index: NDArray[np.int64], weights: Array, controls: Sequence[str]
) -> Array:
    """Masked single-control warps stacked as (L, 3, K) basis columns."""
    unknown = [name for name in controls if name not in _MORPH_CONTROL_NAMES]
    if unknown:
        raise ValueError(f"unknown head morph controls: {sorted(unknown)}")
    columns = []
    for name in controls:
        warp = warp_vertices(bind, HeadMorph(**{name: 0.2}))
        columns.append((warp[index] - bind[index]) * weights[:, None])
    return np.stack(columns, axis=-1) if columns else np.zeros((len(index), 3, 0))


def morph_basis(
    bind: object,
    vertex_indices: object,
    boundary: IdentityBoundary = IdentityBoundary(),
    max_shift: float = DEFAULT_MAX_SHIFT_HEAD_LENGTHS,
    identity_controls: Sequence[str] = DEFAULT_IDENTITY_CONTROLS,
    expression_controls: Sequence[str] = DEFAULT_EXPRESSION_CONTROLS,
) -> FaceBasis:
    """Morph sliders transferred to these landmarks as a masked fit basis.

    Columns are full-deflection single-control warps scaled by the boundary
    authority, so the fit sees exactly what :class:`HeadIdentity` may carry.
    The same columns are also carried over every bind vertex as
    ``dense_identity``, so ``fit_face_identity`` moves the whole face.
    The ears control is in neither default list: photos never show cartilage
    squarely there and the mesh seals the region anyway.
    """
    points = _matrix("head bind positions", bind, (-1, 3))
    index = _landmark_index(len(points), vertex_indices)
    weights = face_weights(points, boundary)
    return FaceBasis(
        points, index,
        _control_columns(points, index, weights[index], identity_controls),
        _control_columns(points, index, weights[index], expression_controls),
        boundary, max_shift,
        _control_columns(points, np.arange(len(points)), weights, identity_controls),
    )  # fmt: skip


@dataclass(frozen=True)
class FaceFit:
    """Outcome of one multi-view identity fit.

    ``identity`` carries exactly ``basis.identity @ coefficients`` on landmark
    rows, ``view_rms`` the achieved per-view RMS, ``clamped`` whether the bound
    shrank the shared coefficients.
    """

    identity: HeadIdentity
    coefficients: NDArray[np.float64]
    view_expression: NDArray[np.float64]
    view_rms: NDArray[np.float64]
    clamped: bool
    basis: FaceBasis

    def __post_init__(self) -> None:
        for attr, label, shape in (
            ("coefficients", "fit coefficients", (-1,)),
            ("view_expression", "fit view expression", (-1, -1)),
            ("view_rms", "fit view residuals", (-1,)),
        ):
            object.__setattr__(self, attr, _matrix(label, getattr(self, attr), shape))
        if self.view_expression.shape[0] != self.view_rms.shape[0]:
            raise ValueError("every fitted view needs one residual and one row")


def _view_rows(
    basis: FaceBasis,
    view: Array,
    visible: NDArray[np.bool_],
    slot: int,
    unknowns: int,
) -> tuple[Array, Array]:
    """The stacked 3-row landmark equations one photo contributes."""
    rows = int(visible.sum()) * 3
    columns = basis.identity.shape[2]
    expression = basis.expression.shape[2]
    design = np.zeros((rows, unknowns))
    design[:, :columns] = basis.identity[visible].reshape(rows, columns)
    if expression:
        start = columns + slot * expression
        design[:, start : start + expression] = basis.expression[visible].reshape(
            rows, expression
        )
    target = view[visible] - basis.bind[basis.vertex_indices][visible]
    return design, target.reshape(rows)


def _solve_expression(
    basis: FaceBasis,
    view: Array,
    identity_delta: Array,
    visible: NDArray[np.bool_],
    ridge: float = 0.0,
) -> NDArray[np.float64]:
    """One photo's bounded expression coefficients given a fixed identity."""
    columns = basis.expression.shape[2]
    if not columns:
        return np.zeros(0)
    design = basis.expression[visible].reshape(-1, columns)
    target = (view - basis.bind[basis.vertex_indices] - identity_delta)[visible]
    target = target.reshape(-1)
    if ridge > 0.0:
        design = np.vstack([design, np.sqrt(ridge) * np.eye(columns)])
        target = np.concatenate([target, np.zeros(columns)])
    return lsq_linear(design, target, bounds=(-1.0, 1.0)).x


def _reach(deltas: Array) -> float:
    """The furthest any single vertex moves, in head lengths."""
    return float(np.linalg.norm(deltas, axis=1).max(initial=0.0))


def _safe_shrink(basis: FaceBasis, deltas: Array) -> float:
    """The largest scale in [0, 1] that keeps ``deltas`` inside both bounds.

    One bound is the artistic-slider shift limit, the other the neck plane the
    exported head base is held on; a fit that would cross either degrades into a
    reported residual instead of a spiked or seal-swallowed mesh.
    """
    reach = _reach(deltas)
    bound = basis.max_shift / reach if reach > basis.max_shift else 1.0
    return min(bound, largest_safe_scale(basis.bind, deltas, basis.boundary))


def _identity_deltas(basis: FaceBasis, coefficients: Array) -> Array:
    """Per-vertex bind deltas one coefficient vector produces on the whole mesh.

    The dense basis already spans every vertex; a sparse one leaves the
    non-landmark vertices on their bind position, which is exactly why a sparse
    fit tears under rig load rather than deforming.
    """
    if basis.dense_identity is not None:
        return basis.dense_identity @ coefficients
    deltas = np.zeros_like(basis.bind)
    deltas[basis.vertex_indices] = basis.identity @ coefficients
    return deltas


def fit_face_identity(
    basis: FaceBasis, views: Sequence[object], *, ridge: float = 0.0
) -> FaceFit:
    """Fit one shared identity plus per-view expression to pose-matched photos.

    ``views[v]`` are photo v's (L, 3) canonical-frame landmark positions,
    non-finite rows occluded. Preconditions: at least one view; each with the
    basis landmark count and a visible row; finite non-negative ridge.
    Postconditions: a valid :class:`HeadIdentity`; ``clamped`` True exactly when
    the bound shrank the coefficients; bitwise repeatable for fixed inputs.
    """
    if len(views) == 0:
        raise ValueError("a face fit needs at least one view")
    if not np.isfinite(ridge) or ridge < 0.0:
        raise ValueError("the ridge term must be finite and non-negative")
    shape = (basis.vertex_indices.shape[0], 3)
    prepared = []
    for view in views:
        points = np.asarray(view, dtype=float)
        if points.shape != shape:
            raise ValueError(f"a view must have shape {shape}, got {points.shape}")
        visible = np.isfinite(points).all(axis=1)
        if not visible.any():
            raise ValueError("a view has no visible landmark row to fit")
        prepared.append((points, visible))
    columns = basis.identity.shape[2]
    expression = basis.expression.shape[2]
    unknowns = columns + expression * len(prepared)
    built = [
        _view_rows(basis, points, visible, slot, unknowns)
        for slot, (points, visible) in enumerate(prepared)
    ]
    designs, targets = [d for d, _ in built], [t for _, t in built]
    if ridge > 0.0:
        designs.append(np.sqrt(ridge) * np.eye(unknowns))
        targets.append(np.zeros(unknowns))
    solution = lsq_linear(
        np.vstack(designs), np.concatenate(targets), bounds=(-1.0, 1.0)
    ).x
    coefficients = solution[:columns]
    view_expression = solution[columns:].reshape(len(prepared), expression)
    deltas = _identity_deltas(basis, coefficients)
    shrink = _safe_shrink(basis, deltas)
    clamped = shrink < 1.0
    if clamped:
        bounded = coefficients * shrink
        bounded_deltas = _identity_deltas(basis, bounded)
        while _safe_shrink(basis, bounded_deltas) < 1.0:
            shrink = math.nextafter(shrink, 0.0)
            bounded = coefficients * shrink
            bounded_deltas = _identity_deltas(basis, bounded)
        coefficients = bounded
        deltas = bounded_deltas
        landmark_deltas = deltas[basis.vertex_indices]
        view_expression = np.vstack(
            [
                _solve_expression(basis, p, landmark_deltas, v, ridge)
                for p, v in prepared
            ]
        ).reshape(len(prepared), expression)
    landmark_deltas = deltas[basis.vertex_indices]
    rms = []
    for slot, (points, visible) in enumerate(prepared):
        predicted = basis.bind[basis.vertex_indices] + landmark_deltas
        if expression:
            predicted = predicted + basis.expression @ view_expression[slot]
        residual = points[visible] - predicted[visible]
        rms.append(float(np.sqrt(np.mean(np.sum(residual * residual, axis=1)))))
    return FaceFit(
        HeadIdentity(basis.bind, deltas, basis.boundary, basis.max_shift),
        coefficients,
        view_expression,
        np.asarray(rms),
        clamped,
        basis,
    )


def _same_dense(left: object, right: object) -> bool:
    """Whether two optional dense bases hold the same columns (absent == absent)."""
    if left is None or right is None:
        return left is None and right is None
    return bool(np.array_equal(np.asarray(left), np.asarray(right)))


def _require_fitted(fit: FaceFit, basis: FaceBasis) -> NDArray[np.int64]:
    """Refuse to predict on a basis this fit was not fitted with; return its rows."""
    fitted = fit.basis
    if (
        not np.array_equal(fitted.bind, basis.bind)
        or not np.array_equal(fitted.vertex_indices, basis.vertex_indices)
        or not np.array_equal(fitted.identity, basis.identity)
        or not np.array_equal(fitted.expression, basis.expression)
        or fitted.boundary != basis.boundary
        or fitted.max_shift != basis.max_shift
        or not _same_dense(fitted.dense_identity, basis.dense_identity)
    ):
        raise ValueError("fit was not fitted on this basis")
    return basis.vertex_indices


def predict_view(fit: FaceFit, basis: FaceBasis, view: object) -> Array:
    """Where the fitted face puts one pose-matched view's landmark rows.

    Only the new view's expression re-solves, so a different expression still
    predicts the same face while a different face does not; non-finite rows are
    carried through as NaN so ``landmark_rms`` skips them. That re-solve is
    unregularised even when the fit used a ``ridge``: a held-out view's
    expression is scored on its own terms rather than shrinking toward the
    fitted views' penalty.
    """
    points = np.asarray(view, dtype=float)
    shape = (basis.vertex_indices.shape[0], 3)
    if points.shape != shape:
        raise ValueError(f"a view must have shape {shape}, got {points.shape}")
    index = _require_fitted(fit, basis)
    delta = fit.identity.deltas[index]
    if basis.expression.shape[2]:
        visible = np.isfinite(points).all(axis=1)
        if not visible.any():
            raise ValueError("a scored view needs a visible landmark row")
        delta = delta + basis.expression @ _solve_expression(
            basis, points, delta, visible
        )
    return basis.bind[index] + delta


def score_view(
    fit: FaceFit, basis: FaceBasis, view: object, *, norm: float = 1.0
) -> float:
    """Landmark RMS of one held-out pose-matched view against the fitted face.

    The residual is :func:`predict_view`'s prediction against the observation,
    so the two report the same number rather than two nearby ones.
    """
    return landmark_rms(predict_view(fit, basis, view), view, norm)
