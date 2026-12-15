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
    """

    bind: Array
    vertex_indices: NDArray[np.int64]
    identity: Array
    expression: Array
    boundary: IdentityBoundary = IdentityBoundary()
    max_shift: float = DEFAULT_MAX_SHIFT_HEAD_LENGTHS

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
    The ears control is in neither default list: photos never show cartilage
    squarely there and the mesh seals the region anyway.
    """
    points = _matrix("head bind positions", bind, (-1, 3))
    index = _landmark_index(len(points), vertex_indices)
    weights = face_weights(points, boundary)[index]
    return FaceBasis(
        points, index,
        _control_columns(points, index, weights, identity_controls),  # fmt: skip
        _control_columns(points, index, weights, expression_controls),
        boundary, max_shift,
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
    deltas = basis.identity @ coefficients
    clamped = float(np.linalg.norm(deltas, axis=1).max(initial=0.0)) > basis.max_shift
    if clamped:
        shrink = basis.max_shift / float(np.linalg.norm(deltas, axis=1).max())
        bounded = coefficients * shrink
        bounded_deltas = basis.identity @ bounded
        while float(np.linalg.norm(bounded_deltas, axis=1).max(initial=0.0)) > (
            basis.max_shift
        ):
            shrink = math.nextafter(shrink, 0.0)
            bounded = coefficients * shrink
            bounded_deltas = basis.identity @ bounded
        coefficients = bounded
        deltas = bounded_deltas
        view_expression = np.vstack(
            [_solve_expression(basis, p, deltas, v, ridge) for p, v in prepared]
        ).reshape(len(prepared), expression)
    full = np.zeros_like(basis.bind)
    full[basis.vertex_indices] = deltas
    rms = []
    for slot, (points, visible) in enumerate(prepared):
        predicted = basis.bind[basis.vertex_indices] + deltas
        if expression:
            predicted = predicted + basis.expression @ view_expression[slot]
        residual = points[visible] - predicted[visible]
        rms.append(float(np.sqrt(np.mean(np.sum(residual * residual, axis=1)))))
    return FaceFit(
        HeadIdentity(basis.bind, full, basis.boundary, basis.max_shift),
        coefficients,
        view_expression,
        np.asarray(rms),
        clamped,
        basis,
    )


def score_view(
    fit: FaceFit, basis: FaceBasis, view: object, *, norm: float = 1.0
) -> float:
    """Landmark RMS of one held-out pose-matched view against the fitted face.

    Only the new view's expression re-solves, so a different expression still
    scores the identity while a different face does not; non-finite rows are
    skipped by ``landmark_rms``. That re-solve is unregularised even when the
    fit used a ``ridge``: the held-out view's expression is scored on its own
    terms rather than shrinking toward the fitted views' penalty.
    """
    points = np.asarray(view, dtype=float)
    shape = (basis.vertex_indices.shape[0], 3)
    if points.shape != shape:
        raise ValueError(f"a view must have shape {shape}, got {points.shape}")
    index = basis.vertex_indices
    fitted = fit.basis
    if (
        not np.array_equal(fitted.bind, basis.bind)
        or not np.array_equal(fitted.vertex_indices, basis.vertex_indices)
        or not np.array_equal(fitted.identity, basis.identity)
        or not np.array_equal(fitted.expression, basis.expression)
        or fitted.boundary != basis.boundary
        or fitted.max_shift != basis.max_shift
    ):
        raise ValueError("fit was not fitted on this basis")
    delta = fit.identity.deltas[index]
    if basis.expression.shape[2]:
        visible = np.isfinite(points).all(axis=1)
        if not visible.any():
            raise ValueError("a scored view needs a visible landmark row")
        delta = delta + basis.expression @ _solve_expression(
            basis, points, delta, visible
        )
    return landmark_rms(basis.bind[index] + delta, points, norm)
