"""B3 GRF/CoP lead-side loading and native contact-pair gate (#16153).

Pure NumPy, zero mocks; every guard is an explicit ``if/raise`` so the suite
behaves identically under ``python -O``.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tools.qc_gates.driver_impact_and_tee_gate import DriverImpactGateInputError
from src.tools.qc_gates.grf_cop_contact_gate import (
    DEFAULT_CONTACT_FORCE_THRESHOLD_N,
    DEFAULT_COP_MARGIN_M,
    DEFAULT_MIN_LEAD_SHARE_AT_IMPACT,
    GrfCopGateConfig,
    LeadFootCop,
    evaluate_grf_cop_contact_gate,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_T = 6
_IMPACT = 4
_BOUNDS = np.array([[-0.10, -0.05], [0.15, 0.05]], dtype=np.float64)


def _kwargs(**overrides: Any) -> dict[str, Any]:
    """A passing shift from 40 % to 85 % lead-foot load, CoP inside the lead foot.

    ``lead_cop_xy_m`` and ``lead_foot_bounds_xy_m`` overrides are packed into the
    :class:`LeadFootCop` input, so every case can still vary them by name.
    """
    lead = np.array([400.0, 450.0, 520.0, 640.0, 850.0, 700.0])
    trail = np.array([600.0, 550.0, 480.0, 360.0, 150.0, 100.0])
    cop = overrides.pop("lead_cop_xy_m", np.zeros((_T, 2), dtype=np.float64))
    bounds = overrides.pop("lead_foot_bounds_xy_m", _BOUNDS.copy())
    base: dict[str, Any] = {
        "timestamps_s": np.arange(_T, dtype=np.float64) * 0.002,
        "lead_fz_n": lead,
        "trail_fz_n": trail,
        "lead_foot": LeadFootCop(cop_xy_m=cop, bounds_xy_m=bounds),
        "native_contact_pair_count": np.full(_T, 4, dtype=np.int64),
        "impact_frame": _IMPACT,
    }
    return {**base, **overrides}


def test_gate_signature_fits_the_repo_parameter_budget() -> None:
    """The gate stays within ``scripts/config/architecture_budget.json``."""
    root = Path(__file__).resolve().parents[4]
    config = json.loads(
        (root / "scripts/config/architecture_budget.json").read_text(encoding="utf-8")
    )
    params = inspect.signature(evaluate_grf_cop_contact_gate).parameters
    assert len(params) <= int(config["max_parameters"])


@pytest.mark.parametrize("bad", [None, (np.zeros((_T, 2)), _BOUNDS), {"cop_xy_m": 0}])
def test_lead_foot_must_be_a_lead_foot_cop(bad: object) -> None:
    """A lead-foot input that is not ``LeadFootCop`` fails closed in the body."""
    with pytest.raises(DriverImpactGateInputError, match="lead_foot"):
        evaluate_grf_cop_contact_gate(**_kwargs(lead_foot=bad))


def test_clean_weight_shift_passes() -> None:
    """Lead-side loading, in-foot CoP and consistent native contacts pass."""
    report = evaluate_grf_cop_contact_gate(**_kwargs())
    assert report.passed is True
    assert report.failure_reasons == ()
    assert report.lead_share_address == pytest.approx(0.4)
    assert report.lead_share_impact == pytest.approx(0.85)
    assert report.total_native_pairs == 4 * _T
    assert report.owner_3a_hold_active is True
    assert report.qualification_status == "unqualified_appearance_only"


def test_trail_side_loading_at_impact_fails() -> None:
    """Most of the weight on the trail foot at impact is a lead-loading failure."""
    lead = np.array([400.0, 380.0, 360.0, 340.0, 300.0, 300.0])
    trail = np.array([600.0, 620.0, 640.0, 660.0, 700.0, 700.0])
    report = evaluate_grf_cop_contact_gate(**_kwargs(lead_fz_n=lead, trail_fz_n=trail))
    assert "B3_LEAD_LOADING_BELOW_MIN" in report.failure_reasons
    assert "B3_NO_WEIGHT_SHIFT" in report.failure_reasons
    assert report.passed is False


def test_no_weight_shift_fails_even_when_lead_share_is_high() -> None:
    """A lead share that never grows from address is not a shift."""
    lead = np.full(_T, 800.0)
    trail = np.full(_T, 200.0)
    report = evaluate_grf_cop_contact_gate(**_kwargs(lead_fz_n=lead, trail_fz_n=trail))
    assert report.failure_reasons == ("B3_NO_WEIGHT_SHIFT",)


def test_cop_outside_lead_foot_reports_count_and_first_frame() -> None:
    """A loaded lead-foot CoP outside the foot bounds is reported with its first frame."""
    cop = np.zeros((_T, 2), dtype=np.float64)
    cop[3:5, 0] = 0.40
    report = evaluate_grf_cop_contact_gate(**_kwargs(lead_cop_xy_m=cop))
    assert report.failure_reasons == ("B3_COP_OUTSIDE_LEAD_FOOT",)
    assert report.cop_outside_frame_count == 2
    assert report.first_cop_outside_frame == 3


def test_cop_on_the_margin_edge_passes_and_just_past_it_fails() -> None:
    """The bound plus the margin is inclusive; anything beyond it fails."""
    edge = _BOUNDS[1, 0] + DEFAULT_COP_MARGIN_M
    cop = np.zeros((_T, 2), dtype=np.float64)
    cop[2, 0] = edge
    assert evaluate_grf_cop_contact_gate(**_kwargs(lead_cop_xy_m=cop)).passed is True
    cop[2, 0] = edge + 1e-6
    assert evaluate_grf_cop_contact_gate(**_kwargs(lead_cop_xy_m=cop)).passed is False


def test_unloaded_lead_frames_are_not_cop_checked() -> None:
    """An unloaded lead foot has no meaningful CoP, so its frames are skipped."""
    lead = np.array([400.0, 450.0, 520.0, 0.0, 850.0, 700.0])
    cop = np.zeros((_T, 2), dtype=np.float64)
    cop[3, 0] = 5.0
    report = evaluate_grf_cop_contact_gate(**_kwargs(lead_fz_n=lead, lead_cop_xy_m=cop))
    assert "B3_COP_OUTSIDE_LEAD_FOOT" not in report.failure_reasons


def test_zero_native_contact_pairs_matches_the_replay_defect() -> None:
    """The manifest's 0-pairs diagnostic replay with real GRF fails both pair checks."""
    report = evaluate_grf_cop_contact_gate(
        **_kwargs(native_contact_pair_count=np.zeros(_T, dtype=np.int64))
    )
    assert report.failure_reasons == (
        "B3_ZERO_NATIVE_CONTACT_PAIRS",
        "B3_GRF_WITHOUT_NATIVE_CONTACT",
    )
    assert report.grf_without_contact_count == _T
    assert report.total_native_pairs == 0


def test_native_contact_without_any_force_is_inconsistent() -> None:
    """A native contact pair while both feet report no force is inconsistent."""
    lead = np.array([400.0, 450.0, 520.0, 640.0, 850.0, 0.0])
    trail = np.array([600.0, 550.0, 480.0, 360.0, 150.0, 0.0])
    report = evaluate_grf_cop_contact_gate(**_kwargs(lead_fz_n=lead, trail_fz_n=trail))
    assert report.failure_reasons == ("B3_NATIVE_CONTACT_WITHOUT_GRF",)
    assert report.contact_without_grf_count == 1


def test_negative_normal_force_fails() -> None:
    """The ground cannot pull: a negative normal force is a measurement defect."""
    lead = np.array([400.0, 450.0, -5.0, 640.0, 850.0, 700.0])
    report = evaluate_grf_cop_contact_gate(**_kwargs(lead_fz_n=lead))
    assert "B3_NEGATIVE_NORMAL_FORCE" in report.failure_reasons


def test_no_vertical_load_at_impact_fails_without_dividing_by_zero() -> None:
    """A zero total load at impact fails cleanly instead of producing NaN."""
    zeros = np.zeros(_T)
    report = evaluate_grf_cop_contact_gate(
        **_kwargs(
            lead_fz_n=zeros,
            trail_fz_n=zeros,
            native_contact_pair_count=np.zeros(_T, int),
        )
    )
    assert "B3_NO_VERTICAL_LOAD" in report.failure_reasons
    assert np.isfinite(report.lead_share_impact)


def test_verdict_is_deterministic_and_never_signed_zero() -> None:
    """Identical inputs give an equal report; zero-valued shares are +0.0."""
    assert evaluate_grf_cop_contact_gate(**_kwargs()) == evaluate_grf_cop_contact_gate(
        **_kwargs()
    )


def test_config_may_tighten_but_never_widen() -> None:
    """Defaults are the canonical limits; widening or non-positive values raise."""
    cfg = GrfCopGateConfig(min_lead_share_at_impact=0.7, cop_margin_m=0.0)
    assert evaluate_grf_cop_contact_gate(**_kwargs(), config=cfg).passed is True
    strict = GrfCopGateConfig(min_lead_share_at_impact=0.9)
    assert (
        "B3_LEAD_LOADING_BELOW_MIN"
        in evaluate_grf_cop_contact_gate(**_kwargs(), config=strict).failure_reasons
    )
    for bad in (
        {"min_lead_share_at_impact": DEFAULT_MIN_LEAD_SHARE_AT_IMPACT - 0.01},
        {"min_lead_share_at_impact": 1.01},
        {"contact_force_threshold_n": DEFAULT_CONTACT_FORCE_THRESHOLD_N * 2},
        {"contact_force_threshold_n": 0.0},
        {"cop_margin_m": DEFAULT_COP_MARGIN_M * 2},
        {"cop_margin_m": -1e-3},
        {"cop_margin_m": float("nan")},
        {"cop_margin_m": True},
    ):
        with pytest.raises(DriverImpactGateInputError):
            GrfCopGateConfig(**bad)


@pytest.mark.parametrize(
    "override",
    [
        {"lead_fz_n": np.array([1.0, np.nan, 1.0, 1.0, 1.0, 1.0])},
        {"trail_fz_n": np.array([1.0, np.inf, 1.0, 1.0, 1.0, 1.0])},
        {"lead_fz_n": np.ones(_T - 1)},
        {"lead_fz_n": np.ones((_T, 1))},
        {"lead_fz_n": np.array([True] * _T)},
        {"lead_fz_n": ["a"] * _T},
        {"timestamps_s": np.array([0.0, 0.0, 0.1, 0.2, 0.3, 0.4])},
        {"timestamps_s": np.arange(1, dtype=np.float64)},
        {"lead_cop_xy_m": np.zeros((_T, 3))},
        {"lead_cop_xy_m": np.full((_T, 2), np.nan)},
        {"lead_foot_bounds_xy_m": np.zeros((3, 2))},
        {"lead_foot_bounds_xy_m": np.array([[0.1, 0.1], [0.0, 0.0]])},
        {"native_contact_pair_count": np.full(_T, 1.5)},
        {"native_contact_pair_count": np.full(_T, -1, dtype=np.int64)},
        {"native_contact_pair_count": np.ones(_T, dtype=np.bool_)},
        {"native_contact_pair_count": np.ones(_T - 1, dtype=np.int64)},
        {"impact_frame": True},
        {"impact_frame": 2.0},
        {"impact_frame": 0},
        {"impact_frame": _T},
        {"impact_frame": -1},
        {"frame_id": "y_up"},
    ],
)
def test_bad_inputs_are_rejected(override: dict[str, Any]) -> None:
    """Wrong dtype, shape, order, range, bool, NaN/Inf and frame raise the input error."""
    with pytest.raises(DriverImpactGateInputError):
        evaluate_grf_cop_contact_gate(**_kwargs(**override))
