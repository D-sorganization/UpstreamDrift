"""The one WP-2 report shape the WP-4 qualification fixtures hand the gate."""

from __future__ import annotations

from src.shared.python.biomechanics.cf_cp_uncertainty_ledger import (
    ObservableUncertaintySummary,
    PropagatedUncertaintyReport,
)


def report_for_kappa_h(
    kappa: ObservableUncertaintySummary,
) -> PropagatedUncertaintyReport:
    """Return a report whose ``kappa_h`` is ``kappa``.

    The other three observables share that draw count and a coefficient of
    variation that is also inside the recorded ceiling, so arithmetic alone
    cannot tell them from ``kappa_h``.
    """
    draws = kappa.n_valid_draws
    return PropagatedUncertaintyReport(
        kappa_h=kappa,
        psi_hub=ObservableUncertaintySummary(4.0, 0.40, 3.2, 4.8, draws),
        shaft_rate=ObservableUncertaintySummary(2.0, 0.20, 1.6, 2.4, draws),
        hub_rate=ObservableUncertaintySummary(3.0, 0.30, 2.4, 3.6, draws),
    )
