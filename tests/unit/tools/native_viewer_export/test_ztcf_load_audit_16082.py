"""The strict ZTCF/ZVCF feed audits every drawn frame and fails closed (#16082).

Wires the #16094 load audit (independent KKT superposition solve and the
least-cancellation hand-load audit) into the #16057 strict Pinocchio feed.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.biomechanics.load_audit import LeastCancellationAuditResult
from src.shared.python.hand_load_nullspace.solver import HandLoadProblem
from src.shared.python.simulation_backends.hand_force_split import part_states
from src.tools.native_viewer_export import ztcf_load_audit as audit
from src.tools.native_viewer_export.nullspace_ztcf_3d_feed import (
    build_nullspace_ztcf_3d_overlay_feed,
)
from tests.unit.tools.native_viewer_export.test_nullspace_ztcf_3d_feed_16057 import (
    STYLE,
    _fake_split_provider,
    _fake_swing,
    _install_fake_pinocchio,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

M = np.array([[2.0, 0.3, 0.0], [0.3, 1.5, 0.2], [0.0, 0.2, 0.8]])
Q, V, TAU = (
    np.array([0.1, 0.2, 0.3]),
    np.array([1.0, -0.5, 0.25]),
    np.array([3.0, -1.0, 2.0]),
)


def _provider(scale: float = 1.0) -> SimpleNamespace:
    """A 3-dof system with one closure row, velocity terms, gravity and drift."""
    return SimpleNamespace(
        mass_matrix=lambda q: M,
        bias_forces=lambda q, v: scale * (np.array([0.5, 9.0, 1.0]) + 0.1 * v),
        closure_jacobian=lambda q: np.array([[1.0, -1.0, 0.5]]),
        closure_drift=lambda q, v: scale * np.array([0.2 * float(v @ v)]),
    )


def test_the_providers_own_split_passes_both_superposition_and_report() -> None:
    p = _provider()
    result = audit.audit_split(p, Q, V, TAU, part_states(p, Q, V, TAU), index=3)
    assert result.passed and result.reported_discrepancy < 1e-12


def test_gravity_counted_in_the_control_part_fails_closed_naming_the_frame() -> None:
    p = _provider()
    states = list(part_states(p, Q, V, TAU))
    name, rates, a, lam, grav = states[1]  # ZVCF solved with the bias kept
    bias_solve = part_states(p, Q, np.zeros(3), np.zeros(3))[0]
    states[1] = (name, rates, a + bias_solve[2], lam + bias_solve[3], grav)
    with pytest.raises(audit.LoadAuditError, match="frame 7"):
        audit.audit_split(p, Q, V, TAU, tuple(states), index=7)


def test_tolerance_is_relative_to_the_frames_own_load() -> None:
    """A large-load frame passes on rounding and fails on a real 1e-5 error."""
    p, tau = _provider(1e5), 1e5 * TAU
    states = part_states(p, Q, V, tau)
    assert audit.load_scale(p, Q, V, tau) >= 1e5
    name, rates, a, lam, grav = states[1]
    rounded = (states[0], (name, rates, a * (1 + 1e-13), lam, grav))
    assert audit.audit_split(p, Q, V, tau, rounded, index=0).passed
    wrong = (states[0], (name, rates, a * (1 + 1e-5), lam, grav))
    with pytest.raises(audit.LoadAuditError, match="KKT"):
        audit.audit_split(p, Q, V, tau, wrong, index=0)


def test_a_failed_least_cancellation_audit_fails_closed(monkeypatch) -> None:
    problem = HandLoadProblem(
        (0.0, 0.0, 1.0), (0.0, 0.1, 1.0), (10.0, 0.0, 0.0), (0.0, 0.0, 1.0),
        objective="min_cancellation", load_kind="ztcf",
    )  # fmt: skip
    assert audit.audit_hand_loads(problem, index=2).passed
    bad = LeastCancellationAuditResult(False, True, 1.0, 0.0, 0.0, 0.0, None)
    monkeypatch.setattr(audit, "audit_least_cancellation_loads", lambda *_: bad)
    with pytest.raises(audit.LoadAuditError, match="frame 2.*least-cancellation"):
        audit.audit_hand_loads(problem, index=2)


def test_feed_refuses_to_draw_a_frame_whose_split_does_not_audit(monkeypatch) -> None:
    """A provider whose terms change between calls cannot be certified."""
    _install_fake_pinocchio(monkeypatch, with_rnea=True)
    good = _fake_split_provider()
    calls = iter(range(10_000))
    drifting = SimpleNamespace(
        **{**vars(good.provider), "bias_forces": lambda q, v: np.array([0.0, 10.0 + next(calls), 0.0])}
    )  # fmt: skip
    feed = build_nullspace_ztcf_3d_overlay_feed(
        _fake_swing(), STYLE, provider=good._replace(provider=drifting)
    )
    with pytest.raises(audit.LoadAuditError, match="frame 1"):
        feed.extra_arrows(1)
    clean = build_nullspace_ztcf_3d_overlay_feed(_fake_swing(), STYLE, provider=good)
    assert clean.extra_arrows(1)  # the certified split is drawn
