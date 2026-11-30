"""Fail-closed load audit of every frame the strict ZTCF/ZVCF feed draws (#16082).

Wires the independent #16094 audit
(:mod:`src.shared.python.biomechanics.load_audit`) into the #16057 strict
Pinocchio feed: before a frame's arrows are built, the feed's own split is
checked against an independent constrained (KKT) solve, and each
least-cancellation hand-load allocation is re-audited. A frame that does not
certify raises :class:`LoadAuditError`; nothing is drawn from it and no
approximation (norm share or otherwise) stands in for it.

Tolerance. The KKT audit is linear in its load, so the system is divided
through by the frame's own load scale ``s = max(1, |tau|, |h|, |Jdot v|)``
(infinity norms) and audited unchanged at its default ``1e-7``. On the driver
bundle, the provider's ZVCF acceleration differs from the independent solve by
up to 7.3e-7 at ``|a|`` near 2.2e3 (relative 3e-10, KKT backward error 1e-12,
``J_c`` full rank), which an absolute ``1e-7`` would reject on rounding alone;
a real error (gravity counted twice, a wrong reaction) is O(1) relative.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from src.shared.python.biomechanics.load_audit import (
    ConstrainedDynamicsSystem,
    LeastCancellationAuditResult,
    ZtcfZvcfAuditResult,
    audit_least_cancellation_loads,
    audit_ztcf_zvcf_constrained,
)
from src.shared.python.hand_load_nullspace.solver import HandLoadProblem

__all__ = ["LoadAuditError", "audit_hand_loads", "audit_split", "load_scale"]


class LoadAuditError(ValueError):
    """A frame's ZTCF/ZVCF loads did not certify; the frame must not be drawn."""


def load_scale(provider: Any, q: Any, v: Any, tau: Any) -> float:
    """The frame's load scale ``max(1, |tau|, |h|, |Jdot v|)`` (infinity norms)."""
    terms = (tau, provider.bias_forces(q, v), provider.closure_drift(q, v))
    return max(1.0, *(float(np.max(np.abs(np.asarray(t, float)))) for t in terms))


def audit_split(
    provider: Any,
    q: Any,
    v: Any,
    tau: Any,
    states: Sequence[tuple[str, Any, Any, Any, bool]],
    *,
    index: int,
) -> ZtcfZvcfAuditResult:
    """Certify ``states`` (``part_states`` output: ZTCF then ZVCF) at one frame.

    Raises :class:`LoadAuditError` naming ``index`` when superposition, the
    KKT residuals or the reported accelerations and reactions miss the audit
    tolerance on the load-normalised system. Returns the passing result.
    """
    if len(states) != 2:
        raise ValueError("states must hold the ZTCF and the ZVCF part")
    q, v = np.asarray(q, float), np.asarray(v, float)
    s = load_scale(provider, q, v, tau)
    h = np.asarray(provider.bias_forces(q, v), float)
    g = np.asarray(provider.bias_forces(q, np.zeros_like(v)), float)
    system = ConstrainedDynamicsSystem(
        mass_matrix=provider.mass_matrix(q),
        coriolis_v=(h - g) / s,
        gravity_g=g / s,
        tau=np.asarray(tau, float) / s,
        jacobian_c=provider.closure_jacobian(q),
        j_dot_v=np.asarray(provider.closure_drift(q, v), float) / s,
    )
    (_, _, a_z, l_z, _), (_, _, a_v, l_v, _) = states
    a_z, a_v, l_z, l_v = (np.asarray(x, float) / s for x in (a_z, a_v, l_z, l_v))
    result = audit_ztcf_zvcf_constrained(system, a_z, a_v, l_z, l_v)
    if not result.passed:
        raise LoadAuditError(
            f"frame {index}: ZTCF/ZVCF split fails the independent KKT audit "
            f"(load scale {s:.3g}): {result}"
        )
    return result


def audit_hand_loads(
    problem: HandLoadProblem, *, index: int
) -> LeastCancellationAuditResult:
    """Certify one least-cancellation hand-load problem, or raise naming ``index``."""
    result = audit_least_cancellation_loads(problem)
    if not result.passed:
        raise LoadAuditError(
            f"frame {index}: {problem.load_kind} least-cancellation hand loads "
            f"fail the audit: {result}"
        )
    return result
