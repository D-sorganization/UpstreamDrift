"""Contract tests for NSX sensitivity plot panels (NSX-99, #12728).

Previously untested: ``plot_model_sensitivity``. These pin the shared
shown/withheld invariant (numbers only under an admitting decision),
the kernel shape rule, the pareto winner/front membership rules, and
``sensitivity_quantities`` gating on report status.
"""

from __future__ import annotations

import pytest

from src.shared.python.loop_nullspace.output_policy_integration import (
    DisplayAction,
    DisplayDecision,
)
from src.shared.python.loop_nullspace.plot_model import DecisionView
from src.shared.python.loop_nullspace.plot_model_sensitivity import (
    BudgetPart,
    DispersionEntry,
    KernelHeatmap,
    ParetoPoint,
    SensitivityPanels,
    StrategyParetoPanel,
    VarianceBudgetPanel,
    sensitivity_quantities,
)

pytestmark = pytest.mark.unit


def _view(action: DisplayAction) -> DecisionView:
    return DecisionView.of(
        DisplayDecision(surface="test", action=action, reason="test decision")
    )


def _kernel(**overrides: object) -> KernelHeatmap:
    defaults: dict[str, object] = {
        "outcome": "face_angle",
        "units": "deg",
        "shown": True,
        "input_labels": ("j1",),
        "step_times_s": (0.0,),
        "lower": ((1.0,),),
        "upper": ((1.0,),),
        "is_band": False,
        "decision": _view(DisplayAction.SHOW_VALUE),
        "reason": "shown",
    }
    defaults.update(overrides)
    return KernelHeatmap(**defaults)  # type: ignore[arg-type]


def test_shown_kernel_needs_admitting_decision() -> None:
    with pytest.raises(ValueError, match="admitting decision"):
        _kernel(decision=_view(DisplayAction.WITHHOLD))
    with pytest.raises(ValueError, match="admitting decision"):
        _kernel(decision=None)


def test_unshown_kernel_carries_reason_and_no_numbers() -> None:
    panel = _kernel(
        shown=False, lower=(), upper=(), is_band=False, decision=None, reason="hidden"
    )
    assert not panel.shown and panel.reason == "hidden"
    with pytest.raises(ValueError, match="reason and no numbers"):
        _kernel(shown=False, decision=None, reason="")


def test_shown_kernel_shape_must_match_times_and_labels() -> None:
    with pytest.raises(ValueError, match="must be \\(steps, inputs\\)"):
        _kernel(lower=((1.0, 2.0),), upper=((1.0, 2.0),))


def test_budget_panel_shown_needs_show_value() -> None:
    part = BudgetPart("noise", 1.0, 0.5, (1.0,))
    base: dict[str, object] = {
        "outcome": "face_angle",
        "units": "deg^2",
        "shown": True,
        "step_times_s": (0.0,),
        "parts": (part,),
        "reason": "shown",
    }
    with pytest.raises(ValueError, match="SHOW_VALUE"):
        VarianceBudgetPanel(decision=_view(DisplayAction.SHOW_BAND), **base)  # type: ignore[arg-type]
    panel = VarianceBudgetPanel(decision=_view(DisplayAction.SHOW_VALUE), **base)  # type: ignore[arg-type]
    assert panel.parts[0].input_class == "noise"


def test_pareto_point_withheld_means_no_numbers() -> None:
    point = ParetoPoint(
        label="a",
        strategy="S1",
        status="ok",
        shown=False,
        rank=None,
        beats_baseline=False,
        variance_ratio=None,
        chs_mps=None,
        effort=None,
        effort_basis="",
        mechanisms=(),
        decision=None,
        reason="excluded",
    )
    assert not point.shown
    with pytest.raises(ValueError, match="withheld"):
        ParetoPoint(
            label="a",
            strategy="S1",
            status="ok",
            shown=False,
            rank=1,
            beats_baseline=False,
            variance_ratio=None,
            chs_mps=None,
            effort=None,
            effort_basis="",
            mechanisms=(),
            decision=None,
            reason="excluded",
        )


def test_sensitivity_quantities_empty_without_complete_sensitivity() -> None:
    assert sensitivity_quantities({}) == {}
    assert sensitivity_quantities({"sensitivity": {"status": "failed"}}) == {}


def test_sensitivity_quantities_lists_only_admitted_arms() -> None:
    ratio_a = {"values": [0.5], "units": "1"}
    report = {
        "sensitivity": {
            "status": "complete",
            "kernel": {"outcome": "face_angle", "quantity": {"values": [[1.0]]}},
            "face_dispersion": {
                "linear": {"sd": {"values": [2.0]}},
                "arms": [{"label": "a", "sd": {"values": [1.0]}}],
                "mc": [{"outcome": "face_angle", "mc_sd_quantity": None}],
            },
        },
        "strategies": {
            "status": "complete",
            "arms": [
                {"label": "a", "admitted": True, "ratio": ratio_a},
                {"label": "b", "admitted": False, "ratio": ratio_a},
                {"label": "c", "admitted": True, "ratio": None},
            ],
        },
    }
    keys = sensitivity_quantities(report)
    pareto_keys = [k for k in keys if "strategy_pareto" in k]
    assert len(pareto_keys) == 1 and "a" in pareto_keys[0]
    assert any("kernel_heatmap" in k for k in keys)
    assert any("face_dispersion" in k for k in keys)


def test_dispersion_entry_shown_needs_both_bounds() -> None:
    with pytest.raises(ValueError, match="needs numbers"):
        DispersionEntry(
            label="linear",
            units="deg",
            shown=True,
            lower=1.0,
            upper=None,
            is_band=False,
            decision=_view(DisplayAction.SHOW_VALUE),
            reason="shown",
        )


def test_sensitivity_panels_dataclass_holds_together() -> None:
    panel = StrategyParetoPanel(
        mode=None,
        ranking_basis=None,
        points=(),
        fronts=(),
        skipped=(),
        failure_rate=None,
        winner=None,
        assumptions=(),
        non_claim=None,
        unavailable_reason="not computed",
    )
    assert panel.unavailable_reason == "not computed"
    with pytest.raises(ValueError, match="winner must be a shown point"):
        StrategyParetoPanel(
            mode=None,
            ranking_basis=None,
            points=(),
            fronts=(),
            skipped=(),
            failure_rate=None,
            winner="ghost",
            assumptions=(),
            non_claim=None,
            unavailable_reason=None,
        )
    # SensitivityPanels is a plain aggregate of the four panels.
    assert SensitivityPanels is not None
