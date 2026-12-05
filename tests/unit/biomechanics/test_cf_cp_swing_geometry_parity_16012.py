"""WP-2 swing geometry must not fork WP-1's kappa (#16029 review, finding 4).

The exact-head review measured ``_compute_swing_observables`` disagreeing with
``cf_cp_cohort.compute_release_observables`` on the *same fixture* (kappa rel
9.9e-3, hub rate 9.7e-3) because WP-2 used ``_EPS = 1e-9``, default
``edge_order=1`` gradients, and an interior-sample mask while WP-1 uses
``HUB_SPEED_FLOOR_MPS = 1e-8``, ``edge_order=2`` and a full-array mean with
stationary samples zero-filled. That made "the" kappa_h two numbers in one
wave. WP-1 (#16028) is unmerged, so #16029 cannot import it; this pins the
canonical arithmetic as the oracle until a post-merge follow-up dedupes to a
shared module.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from src.shared.python.biomechanics.cf_cp_uncertainty_ledger import (
    _compute_swing_observables,
)

pytestmark = pytest.mark.unit

#: Mirrors ``cf_cp_cohort.HUB_SPEED_FLOOR_MPS`` at branch head 4bcd8cfa39.
_WP1_EPS = 1e-8


def _wp1_means(
    times_s: npt.NDArray[np.float64],
    hub_pos_m: npt.NDArray[np.float64],
    head_pos_m: npt.NDArray[np.float64],
) -> tuple[float, float, float, float]:
    """Verbatim transcription of WP-1's compute_release_observables (#16028).

    Returns (mean kappa_h, mean psi_hub, mean shaft_rate, mean hub_rate) under
    the canonical conventions: edge_order=2 gradients, stationary samples
    zero-filled, mean over the full array.
    """
    t, hub, head = (
        np.asarray(a, dtype=float) for a in (times_s, hub_pos_m, head_pos_m)
    )
    shaft = head - hub
    s_hat = shaft / np.linalg.norm(shaft, axis=1, keepdims=True)
    shaft_rate = np.linalg.norm(np.gradient(s_hat, t, axis=0, edge_order=2), axis=1)
    v_h = np.gradient(hub - hub[0:1], t, axis=0, edge_order=2)
    a_h = np.gradient(v_h, t, axis=0, edge_order=2)
    speed = np.linalg.norm(v_h, axis=1)
    cross_norm = np.linalg.norm(np.cross(v_h, a_h), axis=1)
    moving = speed > _WP1_EPS
    safe_v = np.where(moving, speed, 1.0)
    kappa = np.where(moving, cross_norm / (safe_v**3), 0.0)
    hub_rate = np.where(moving, cross_norm / (safe_v**2), 0.0)
    v_hat = np.where(moving[:, None], v_h / safe_v[:, None], 0.0)
    dot = np.clip(np.sum(v_hat * s_hat, axis=1), -1.0, 1.0)
    psi = np.where(moving, np.arccos(dot), 0.0)
    return (
        float(np.mean(kappa)),
        float(np.mean(psi)),
        float(np.mean(shaft_rate)),
        float(np.mean(hub_rate)),
    )


def _arc(n: int = 81) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniform planar arc: hub radius 0.5, shaft radial to 1.5."""
    t = np.linspace(0.0, 0.8, n)
    c, s, z = np.cos(4.0 * t), np.sin(4.0 * t), np.zeros_like(t)
    return (
        t,
        np.column_stack([0.5 * c, 0.5 * s, z]),
        np.column_stack([1.5 * c, 1.5 * s, z]),
    )


def _slow_start() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hub stands still for the first third, then accelerates along x.

    The fixture the old fork handled worst: near-zero speeds and the masked
    endpoints changed the mean measurably instead of contributing canonical
    zeros.
    """
    t = np.linspace(0.0, 1.0, 61)
    x = np.where(t < 1.0 / 3.0, 0.0, (t - 1.0 / 3.0) ** 2)
    hub = np.column_stack([0.4 + 0.1 * x, np.zeros_like(t), np.zeros_like(t)])
    head = hub + np.array([0.9, 0.0, 0.0])
    return t, hub, head


def _curved_return() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lissajous hub with a swinging shaft — mixed signs, no analytic zero."""
    t = np.linspace(0.0, 2.0, 97)
    hub = np.column_stack(
        [0.5 * np.sin(2.2 * t), 0.35 * np.sin(3.1 * t + 0.4), 0.1 * t]
    )
    head = hub + np.column_stack(
        [0.8 * np.cos(1.7 * t), 0.8 * np.sin(1.7 * t), 0.2 * np.cos(0.9 * t)]
    )
    return t, hub, head


@pytest.mark.parametrize(
    "fixture",
    [lambda: _arc(81), lambda: _arc(203), _slow_start, _curved_return],
    ids=["arc81", "arc203", "slow-start", "curved"],
)
def test_swing_observables_agree_with_wp1_canonical(fixture) -> None:
    """One kappa in this wave: WP-2 must equal WP-1's arithmetic exactly."""
    t, hub, head = fixture()
    got = _compute_swing_observables(t, hub, head)
    assert got is not None
    want = _wp1_means(t, hub, head)
    for name, g, w in zip(
        ("kappa_h", "psi_hub", "shaft_rate", "hub_rate"), got, want, strict=True
    ):
        assert g == pytest.approx(w, rel=1e-12), f"{name}: {g!r} != {w!r}"


def test_old_fork_would_have_failed_this_parity() -> None:
    """The superseded arithmetic provably disagreed, so the pin earns its keep."""
    t, hub, head = _curved_return()

    def _old_means() -> tuple[float, float, float, float]:
        vel = np.gradient(hub, t, axis=0)
        acc = np.gradient(vel, t, axis=0)
        speed = np.linalg.norm(vel, axis=1)
        shaft = head - hub
        shaft_len = np.linalg.norm(shaft, axis=1)
        valid = (speed > 1e-9) & (shaft_len > 1e-9)
        interior = np.zeros_like(valid)
        interior[1:-1] = True
        valid &= interior
        shaft_dir = shaft[valid] / shaft_len[valid, None]
        dot = np.linalg.norm(np.gradient(shaft_dir, t[valid], axis=0), axis=1)
        cross = np.linalg.norm(np.cross(vel[valid], acc[valid]), axis=1)
        sp = speed[valid]
        kappa = float(np.mean(cross / sp**3))
        hub_rate = float(np.mean(cross / sp**2))
        shaft_rate = float(np.mean(dot))
        v_hat = vel[valid] / sp[:, None]
        cos_psi = np.clip(np.sum(v_hat * shaft_dir, axis=1), -1.0, 1.0)
        psi = float(np.mean(np.arccos(cos_psi)))
        return kappa, psi, shaft_rate, hub_rate

    old, canonical = _old_means(), _wp1_means(t, hub, head)
    assert old != pytest.approx(canonical, rel=1e-3)


def test_degenerate_draws_stay_rejected_not_silently_zeroed() -> None:
    """All-stationary or collapsed-shaft input still returns None (dropped draw)."""
    t = np.linspace(0.0, 1.0, 11)
    still = np.tile([0.3, 0.1, 0.0], (t.size, 1))
    assert (
        _compute_swing_observables(t, still, still + np.array([0.9, 0.0, 0.0])) is None
    )
    shaftless = np.column_stack([np.cos(t), np.sin(t), t])
    assert _compute_swing_observables(t, shaftless, shaftless.copy()) is None
