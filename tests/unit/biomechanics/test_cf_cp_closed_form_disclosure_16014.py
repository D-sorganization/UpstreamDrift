"""A closed-form sweep must say so in its payload, not only in prose (#16014).

The exact-head review at ``c6f63b0510`` left WP-4 with one acceptance item that
needs no WP-2 module and no capture data. Its finding 3 measured that all nine
"sweep samples" derive from a single ``eff_r`` per phase, that the phase table
and the two physical constants carry no citation, and that one asserted
identity cannot fail. It then offered a choice:

    Either compute the sweep from something independent of the closed-form
    ``eff_r`` chain, **or say in the fragment that it is a closed-form
    sensitivity illustration; cite the source of the phase table and the two
    physical constants.**

The first half is genuinely blocked — an empirical anchor needs WP-1 geometry
and measured radii, and inventing one is the fudge this wave exists to prevent.
The second half was still unmet at ``7b6cbdad0b``: the change fragment names the
open items but never states that the sweep is a closed-form sensitivity
illustration, and nothing in the module says where
``_DEFAULT_PHASE_CONDITIONS``, ``contraction_ratio`` or ``release_lag_gain_deg``
came from.

That matters because the payload is what anyone downstream actually reads.
``provenance_tag="model_scenario"`` already refuses to call the numbers
observational, which is why the review accepted the tagging — but a tag says
*not measured*, not *why not*, so a reader cannot tell a closed-form illustration
from a simulation fed by a capture it simply forgot to mention. A claim that
lives only in a fragment is a claim no consumer of the JSON ever sees.

So the disclosure moves into the exported payload, and one test keeps it honest
by refusing to let the wording outrun the code: if a measured-input loader is
ever added to this module, the "no empirical input" statement becomes false and
must fail.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from src.shared.python.biomechanics.cf_cp_perturbation import (
    MODEL_SCENARIO_PROVENANCE,
    H2PerturbationSweepReport,
    QualificationBounds,
    QualificationInput,
    evaluate_wp2_qualification_gate,
    export_model_scenario_dict,
    run_gated_h2_radius_lock_sweep,
)
from tests.unit.biomechanics.cf_cp_report import report_for_kappa_h
from src.shared.python.biomechanics.cf_cp_uncertainty_ledger import (
    ObservableUncertaintySummary,
)

#: The gate refuses a ``kappa_cv`` whose WP-2 producer does not resolve, and
#: #16029 is unmerged here, so the qualified path runs with that producer
#: stood in (``conftest.kappa_producer_on_branch``).
pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("kappa_producer_on_branch")]

_MODULE_PATH = (
    pathlib.Path(__file__).resolve().parents[3]
    / "src"
    / "shared"
    / "python"
    / "biomechanics"
    / "cf_cp_perturbation.py"
)
#: Call forms that would feed a measured input into the sweep and therefore make
#: a "no empirical input" disclosure false. Only calls are scanned, never the
#: word: the module's own comments discuss measurements while reading none.
_MEASURED_INPUT_TOKENS = (
    "np.load(",
    "read_csv(",
    "loadtxt(",
    "genfromtxt(",
    "h5py.",
    "scipy.io.",
    "json.load(",
    "open(",
)
#: The WP-2 ``kappa_h`` record the 0.10 ratio recomputes from (std / mean),
#: because the gate no longer credits a ratio typed beside the producer name.
_KAPPA_H = ObservableUncertaintySummary(1.0, 0.10, 0.8, 1.2, 50)
_QUALIFYING = QualificationInput(
    2.0,
    0.05,
    0.10,
    120.0,
    "resolved",
    "cf_cp_uncertainty_ledger",
    kappa_h_summary=report_for_kappa_h(_KAPPA_H),
)


def _qualified_export() -> dict[str, object]:
    return export_model_scenario_dict(run_gated_h2_radius_lock_sweep(_QUALIFYING))


def _blocked_export() -> dict[str, object]:
    blocked = evaluate_wp2_qualification_gate(
        QualificationInput(
            999.0, 0.9, 5.0, 0.5, "closure_violation", "cf_cp_uncertainty_ledger"
        ),
        QualificationBounds(),
    )
    report = H2PerturbationSweepReport(MODEL_SCENARIO_PROVENANCE, blocked, ())
    return export_model_scenario_dict(report)


def test_export_names_the_sweep_a_closed_form_illustration() -> None:
    """A reader of the payload alone learns the rows are derived, not swept."""
    derivation = _qualified_export()["sweep_derivation"]
    assert isinstance(derivation, str)
    assert "closed-form" in derivation
    assert "eff_r" in derivation


def test_export_states_the_phase_table_has_no_empirical_source() -> None:
    """The unsourced constants are named instead of left for a reader to guess."""
    provenance = _qualified_export()["phase_condition_provenance"]
    assert isinstance(provenance, str)
    assert "_DEFAULT_PHASE_CONDITIONS" in provenance
    assert "contraction_ratio" in provenance
    assert "release_lag_gain_deg" in provenance
    assert "no empirical" in provenance


def test_a_blocked_export_discloses_the_same_derivation() -> None:
    """The derivation is a property of the module, not of the rows it emitted.

    A blocked report carries no samples, so gating the disclosure on them would
    hide it in exactly the payload a caller is most likely to quote.
    """
    blocked = _blocked_export()
    assert blocked["sweep_executed"] is False
    assert blocked["samples"] == []
    assert blocked["sweep_derivation"] == _qualified_export()["sweep_derivation"]


def test_disclosure_is_public_and_not_a_placeholder() -> None:
    """Both statements are importable and specific enough to be falsifiable."""
    from src.shared.python.biomechanics import cf_cp_perturbation as module

    for name in ("SWEEP_DERIVATION", "PHASE_CONDITION_PROVENANCE"):
        assert name in module.__all__
        text = getattr(module, name)
        assert isinstance(text, str) and len(text) > 60
        assert text not in {"", MODEL_SCENARIO_PROVENANCE, "unknown", "not specified"}


def test_disclosure_does_not_overclaim_an_empirical_input() -> None:
    """Keep the wording honest: no loader may enter this module silently.

    The review's own check was that ``np.load``/``csv``/``capture`` are absent.
    Asserting it here means a future measured anchor can be wired in, but only
    together with the disclosure that currently denies one exists.
    """
    source = _MODULE_PATH.read_text(encoding="utf-8")
    present = [tok for tok in _MEASURED_INPUT_TOKENS if tok in source]
    assert not present, f"measured-input loader in a module claiming none: {present}"


def test_disclosure_survives_strict_serialisation() -> None:
    """The accepted boundary: adding keys must not break ``allow_nan=False``."""
    payload = _qualified_export()
    dumped = json.dumps(payload, allow_nan=False)
    assert "closed-form" in dumped
    assert payload["observational_claim"] is False
    assert payload["provenance_tag"] == MODEL_SCENARIO_PROVENANCE
    assert len(payload["samples"]) == 9
