"""Multi-view identity fit: masking, bounds, recovery, occlusion, clamping,
determinism, held-out QC (#16719). No mocks: pinned head asset, real morph
warps, seeded pose-aligned landmark observations.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance.head_identity import (
    DEFAULT_MAX_SHIFT_HEAD_LENGTHS,
    IdentityBoundary,
    face_weights,
)
from src.shared.python.model_appearance.head_mesh import load_head_asset
from src.shared.python.model_appearance.face_fit import (
    DEFAULT_EXPRESSION_CONTROLS,
    DEFAULT_IDENTITY_CONTROLS,
    FaceBasis,
    fit_face_identity,
    morph_basis,
    score_view,
)

pytestmark = pytest.mark.unit

BOX = IdentityBoundary()
N_VIEWS = 6


@pytest.fixture(scope="module")
def bind() -> np.ndarray:
    """Skin vertices of the pinned CC0 canonical head, the Phase 1 fit mesh."""
    return load_head_asset().skin.vertices


@pytest.fixture(scope="module")
def core(bind) -> np.ndarray:
    """Full-authority landmarks, brow ridge in, hairline ramp out, so every
    default identity control stays observable on at least one landmark."""
    idx = np.flatnonzero(face_weights(bind, BOX) == 1.0)
    idx = idx[(bind[idx][:, 0] > 0.15) & (bind[idx][:, 2] < 0.58)]
    return idx[:: max(1, len(idx) // 48)][:48]


def _mixed(bind: np.ndarray, core: np.ndarray) -> np.ndarray:
    weights = face_weights(bind, BOX)
    falloff = np.flatnonzero((weights > 0.0) & (weights < 1.0))[:8]
    return np.concatenate([core, falloff, [np.flatnonzero(weights == 0.0)[0]]])


def _seeded(basis: FaceBasis) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(16719)
    return (
        rng.uniform(-0.5, 0.5, basis.identity.shape[2]),
        rng.uniform(-0.5, 0.5, (N_VIEWS, basis.expression.shape[2])),
    )


def _views(basis: FaceBasis, c: np.ndarray, s: np.ndarray) -> list[np.ndarray]:
    base = basis.bind[basis.vertex_indices]
    return [base + basis.identity @ c + basis.expression @ s[v] for v in range(N_VIEWS)]


def test_morph_basis_masks_bounds_and_equals_control_warps(bind, core) -> None:
    from src.shared.python.model_appearance.head_morph import HeadMorph, warp_vertices

    assert set(DEFAULT_IDENTITY_CONTROLS).isdisjoint(DEFAULT_EXPRESSION_CONTROLS)
    assert "ears" not in DEFAULT_IDENTITY_CONTROLS
    idx = _mixed(bind, core)
    basis = morph_basis(bind, idx)
    weights = face_weights(bind[idx], BOX)
    assert np.any(weights == 1.0) and np.any(weights < 1.0)
    assert basis.identity.shape == (len(idx), 3, len(DEFAULT_IDENTITY_CONTROLS))
    assert basis.expression.shape == (len(idx), 3, len(DEFAULT_EXPRESSION_CONTROLS))
    assert np.all(basis.identity[weights == 0.0] == 0.0)
    assert np.all(basis.expression[weights == 0.0] == 0.0)
    reach = np.linalg.norm(basis.identity, axis=1).max(axis=0)
    assert np.all(reach <= DEFAULT_MAX_SHIFT_HEAD_LENGTHS)
    name = DEFAULT_IDENTITY_CONTROLS[0]
    warp = (warp_vertices(bind, HeadMorph(**{name: 0.2})) - bind)[idx]
    assert np.allclose(basis.identity[:, :, 0], warp * weights[:, None], atol=1e-12)


def test_basis_rejects_unusable_index_maps(bind) -> None:
    with pytest.raises(ValueError, match="vertex_indices"):
        morph_basis(bind, np.array([len(bind) + 5, 0]))
    with pytest.raises(ValueError, match="vertex_indices"):
        morph_basis(bind, np.array([7, 7, 3]))


def test_basis_rejects_sealed_moves_and_unbounded_columns(bind, core) -> None:
    idx = _mixed(bind, core)
    sealed = face_weights(bind[idx], BOX) == 0.0
    bad = np.zeros((len(idx), 3, 1))
    bad[sealed, 0, 0] = 0.01
    with pytest.raises(ValueError, match="sealed"):
        FaceBasis(bind, idx, bad, np.zeros((len(idx), 3, 0)))
    with pytest.raises(ValueError, match="sealed"):
        FaceBasis(bind, idx, np.zeros((len(idx), 3, 1)), bad)
    blown = morph_basis(bind, core).identity.copy()
    blown[:, :, 0] *= 3.0
    with pytest.raises(ValueError, match="bound"):
        FaceBasis(bind, core, blown, np.zeros((len(core), 3, 0)))


def test_fit_recovers_shared_identity_and_is_deterministic(bind, core) -> None:
    basis = morph_basis(bind, core)
    c, s = _seeded(basis)
    views = _views(basis, c, s)
    fit = fit_face_identity(basis, views, ridge=0.0)
    again = fit_face_identity(basis, views, ridge=0.0)
    assert np.array_equal(fit.coefficients, again.coefficients)
    assert np.array_equal(fit.identity.deltas, again.identity.deltas)
    assert np.array_equal(fit.view_rms, again.view_rms)
    assert not fit.clamped
    assert np.allclose(fit.coefficients, c, rtol=1e-4, atol=1e-5)
    assert np.allclose(fit.view_expression, s, rtol=1e-4, atol=1e-5)
    assert float(fit.view_rms.max()) < 1e-6
    assert np.allclose(
        fit.identity.deltas[basis.vertex_indices], basis.identity @ c, atol=1e-8
    )
    sealed = face_weights(bind, BOX) == 0.0
    assert np.all(fit.identity.deltas[sealed] == 0.0)


def test_fit_ignores_occluded_rows(bind, core) -> None:
    basis = morph_basis(bind, core)
    c, s = _seeded(basis)
    views = _views(basis, c, s)
    views[0][:12] = np.nan
    views[1][5:9, 2] = np.nan
    fit = fit_face_identity(basis, views, ridge=0.0)
    assert np.allclose(fit.coefficients, c, rtol=1e-4, atol=1e-5)
    assert float(fit.view_rms[0]) < 1e-6


def test_fit_clamps_to_the_bound_and_reports_residual(bind, core) -> None:
    column = np.tile([0.05, 0.0, 0.0], (len(core), 1))
    basis = FaceBasis(
        bind, core, np.stack([column, column], axis=-1), np.zeros((len(core), 3, 0))
    )
    views = [bind[core] + np.tile([0.12, 0.0, 0.0], (len(core), 1))]
    fit = fit_face_identity(basis, views, ridge=0.0)
    assert fit.clamped
    assert float(np.linalg.norm(fit.identity.deltas, axis=1).max()) == pytest.approx(
        DEFAULT_MAX_SHIFT_HEAD_LENGTHS, rel=1e-9
    )
    assert float(fit.view_rms[0]) > 0.01
    assert fit.view_expression.shape == (len(views), 0)


def test_fit_clamp_never_rounds_past_the_bound(bind, core) -> None:
    vector = np.array([0.04, 0.03, 0.02])
    column = np.tile(vector, (len(core), 1))
    basis = FaceBasis(
        bind, core, np.stack([column, column], axis=-1), np.zeros((len(core), 3, 0))
    )
    views = [bind[core] + np.tile(2.5 * vector, (len(core), 1))]
    fit = fit_face_identity(basis, views, ridge=0.0)
    assert fit.clamped
    reach = float(np.linalg.norm(fit.identity.deltas, axis=1).max(initial=0.0))
    assert reach <= DEFAULT_MAX_SHIFT_HEAD_LENGTHS
    assert reach == pytest.approx(DEFAULT_MAX_SHIFT_HEAD_LENGTHS, rel=1e-12)


def test_fit_clamp_on_morph_basis_never_exceeds_bound(bind, core) -> None:
    basis = morph_basis(bind, core)
    clamped = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        c = rng.uniform(-3.0, 3.0, basis.identity.shape[2])
        view = bind[core] + basis.identity @ c
        fit = fit_face_identity(basis, [view, view, view], ridge=0.0)
        reach = float(np.linalg.norm(fit.identity.deltas, axis=1).max(initial=0.0))
        assert reach <= DEFAULT_MAX_SHIFT_HEAD_LENGTHS
        clamped += int(fit.clamped)
    assert clamped > 0


def test_basis_rejects_non_positive_or_non_finite_max_shift(bind, core) -> None:
    for bad_shift in (0.0, -0.01, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="max_shift"):
            FaceBasis(
                bind,
                core,
                np.zeros((len(core), 3, 1)),
                np.zeros((len(core), 3, 0)),
                max_shift=bad_shift,
            )


def test_fit_clamps_and_resolves_expression_columns(bind, core) -> None:
    column = np.tile([0.05, 0.0, 0.0], (len(core), 1))
    expression = np.tile([0.0, 0.02, 0.0], (len(core), 1))[:, :, None]
    basis = FaceBasis(bind, core, np.stack([column, column], axis=-1), expression)
    target = bind[core] + np.tile([0.12, 0.02, 0.0], (len(core), 1))
    fit = fit_face_identity(basis, [target], ridge=0.0)
    assert fit.clamped
    assert fit.view_expression.shape == (1, 1)
    assert float(fit.view_expression[0, 0]) == pytest.approx(1.0)
    assert float(fit.view_rms[0]) == pytest.approx(0.04, rel=1e-6)


def test_fit_rejects_malformed_observations(bind, core) -> None:
    basis = morph_basis(bind, core)
    good = bind[core]
    with pytest.raises(ValueError, match="at least one"):
        fit_face_identity(basis, [])
    with pytest.raises(ValueError, match="shape"):
        fit_face_identity(basis, [good[:, :2]])
    with pytest.raises(ValueError, match="visible"):
        fit_face_identity(basis, [np.full_like(good, np.nan)])
    with pytest.raises(ValueError, match="ridge"):
        fit_face_identity(basis, [good], ridge=-1e-3)


def test_held_out_view_scores_the_fitted_identity(bind, core) -> None:
    basis = morph_basis(bind, core)
    c, s = _seeded(basis)
    fit = fit_face_identity(basis, _views(basis, c, s), ridge=0.0)
    held_out = bind[core] + basis.identity @ c
    held_out += basis.expression @ np.full(basis.expression.shape[2], 0.3)
    assert score_view(fit, basis, held_out) == pytest.approx(0.0, abs=1e-6)
    rival = bind[core] + basis.identity @ (c + 0.9)
    assert score_view(fit, basis, rival) > 0.02
    with pytest.raises(ValueError, match="shape"):
        score_view(fit, basis, bind[core][:4])
    rival_basis = morph_basis(bind, np.roll(core, 1))
    with pytest.raises(ValueError, match="not fitted"):
        score_view(fit, rival_basis, bind[np.roll(core, 1)])


def test_fit_moves_the_whole_face_not_only_the_landmarks(bind, core) -> None:
    basis = morph_basis(bind, core)
    c, s = _seeded(basis)
    deltas = fit_face_identity(basis, _views(basis, c, s)).identity.deltas
    moved = np.any(deltas != 0.0, axis=1)
    weights = face_weights(bind, BOX)
    others = np.setdiff1d(np.flatnonzero(weights == 1.0), core)
    assert moved[others].mean() > 0.99
    assert not moved[weights == 0.0].any()
    every = morph_basis(bind, np.arange(len(bind)))
    assert np.allclose(deltas, every.identity @ c, atol=1e-6)


def test_dense_fit_shrinks_to_the_bound_and_off_the_neck_seal(bind, core) -> None:
    weights = face_weights(bind, BOX)
    for push, scale in (([0.0, 0.0, -0.06], 1.0), ([0.05, 0.0, 0.0], 0.5)):
        # Landmarks move ``scale`` as far as the rest, so only a check over
        # every vertex sees the bound (second case) or the seal (first case).
        dense = np.outer(weights, push)[:, :, None].repeat(2, axis=2)
        dense[core] *= scale
        basis = FaceBasis(
            bind, core, dense[core], np.zeros((len(core), 3, 0)), dense_identity=dense
        )
        fit = fit_face_identity(basis, [bind[core] + dense[core].sum(axis=2)])
        assert fit.clamped
        assert 0.0 < fit.coefficients.max() < 1.0
        reach = np.linalg.norm(fit.identity.deltas, axis=1).max()
        assert reach <= DEFAULT_MAX_SHIFT_HEAD_LENGTHS


def test_dense_basis_must_cover_the_mesh_and_agree_with_its_landmarks(
    bind, core
) -> None:
    good = morph_basis(bind, core)
    off = good.dense_identity.copy()
    off[core[0], 0, 0] += 1e-3
    leaking = good.dense_identity.copy()
    leaking[np.flatnonzero(face_weights(bind, BOX) == 0.0)[0], 0, 0] = 1e-3
    for dense, message in (
        (good.dense_identity[:-1], "shape"),
        (off, "landmark rows"),
        (leaking, "sealed"),
    ):
        with pytest.raises(ValueError, match=message):
            FaceBasis(bind, core, good.identity, good.expression, dense_identity=dense)
