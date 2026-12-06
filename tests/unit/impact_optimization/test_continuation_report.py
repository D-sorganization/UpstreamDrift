"""Markdown report of a speed-continuation run (SHOW-C3c slice 3, #14559)."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from src.shared.python.contracts import ContractViolationError
from src.shared.python.impact_optimization.continuation_report import (
    BLOCKED,
    render_continuation_report,
)
from src.shared.python.impact_optimization.kinematic_binding import KinematicBinding
from src.shared.python.impact_optimization.speed_continuation import (
    ContinuationPoint,
    ContinuationResult,
)

pytestmark = pytest.mark.unit


def _point(
    speed: float, achieved: float, feasible: bool, torque: tuple[str, ...] = ()
) -> ContinuationPoint:
    sol = SimpleNamespace(
        achieved_speed_mph=achieved,
        binding_joints=torque,
        face_to_path_deg=-0.25,
        face_error_deg=0.30,
        path_error_deg=0.55,
        aoa_error_deg=-0.10,
        deviation=1.5,
    )
    return ContinuationPoint(speed, sol, feasible)  # type: ignore[arg-type]


def _result() -> ContinuationResult:
    pts = (
        _point(120.0, 120.0, True, ("LeftShoulderZ",)),
        _point(125.0, 121.4, False),
    )
    return ContinuationResult(pts, 120.0)


ROM = KinematicBinding("SpineInputZ", "ROM", 50.2, 50.0, 1.004)
VEL = KinematicBinding("NeckInputZ", "velocity", 410.0, 400.0, 1.025)


def _render(**kw: object) -> str:
    return render_continuation_report(
        _result(),
        [[], [ROM, VEL]],
        {"SpineInputZ": "prior-derived split; probable miscalibration"},
        **kw,  # type: ignore[arg-type]
    )


def test_one_row_per_rung_with_speed_achieved_and_face_to_path() -> None:
    text = _render()
    assert "| 120 | 120.0 |" in text
    assert "| 125 | 121.4 |" in text
    assert "-0.25" in text


def test_feasible_rung_is_not_labelled_blocked() -> None:
    row = next(r for r in _render().splitlines() if r.startswith("| 120 "))
    assert "blocked" not in row
    assert "LeftShoulderZ" in row


def test_blocked_rung_names_the_subset_and_each_binding_with_kind() -> None:
    near = KinematicBinding("SpineInputZ", "ROM", 49.5, 50.0, 0.99)
    row = next(
        r
        for r in render_continuation_report(
            ContinuationResult((_point(125.0, 121.4, False),), 0.0), [[near]], {}
        ).splitlines()
        if r.startswith("| 125 ")
    )
    assert "blocked (within the controlled subset)" in row
    assert "SpineInputZ ROM 49.5 / 50.0 deg" in row


def test_over_limit_rung_in_the_render_is_rejected_with_each_binding_kind() -> None:
    row = next(r for r in _render().splitlines() if r.startswith("| 125 "))
    assert "rejected: exceeds" in row and "blocked" not in row
    assert "SpineInputZ ROM 50.2 / 50.0 deg (100.4%)" in row
    assert "NeckInputZ velocity 410.0 / 400.0 deg/s (102.5%)" in row


def test_limit_provenance_is_attached_to_the_bound_joint_only() -> None:
    text = _render()
    assert text.count("prior-derived split; probable miscalibration") == 1
    assert "SpineInputZ" in text.split("Limit provenance")[1]


def test_held_joints_and_fidelity_note_are_reported() -> None:
    text = _render(held_joints=["LeftWristZ"], fidelity_note="full-fidelity: ok")
    assert "Held joints: LeftWristZ" in text
    assert "full-fidelity: ok" in text


def test_defaults_state_nothing_held_and_no_fidelity_claim() -> None:
    text = _render()
    assert "Held joints: none" in text
    assert "Fidelity" not in text


def test_rung_count_mismatch_fails_closed() -> None:
    with pytest.raises(ContractViolationError):
        render_continuation_report(_result(), [[]], {})


def test_demoted_kinematic_breach_is_rejected_not_blocked() -> None:
    """Through ``enforce_kinematic_limits`` the rung is infeasible AND named."""
    result = ContinuationResult((_point(125.0, 125.0, True),), 125.0)
    demoted = ContinuationResult(
        (dataclasses.replace(result.points[0], feasible=False),), 0.0
    )
    text = render_continuation_report(demoted, [[ROM]], {})
    row = next(r for r in text.splitlines() if r.startswith("| 125 "))
    assert "| ok |" not in row and "blocked" not in row
    assert "rejected: exceeds SpineInputZ ROM limit" in row
    assert "probable miscalibration (D29)" in row


def test_feasible_rung_at_or_below_every_limit_is_ok() -> None:
    near = KinematicBinding("SpineInputZ", "ROM", 49.5, 50.0, 0.99)
    result = ContinuationResult((_point(125.0, 125.0, True),), 125.0)
    row = render_continuation_report(result, [[near]], {}).splitlines()[2]
    assert row.endswith("| ok |")


def test_utilisation_just_over_one_never_prints_as_100_percent() -> None:
    assert "(100%)" not in _render()


def test_each_row_carries_face_path_aoa_error_and_deviation() -> None:
    row = next(r for r in _render().splitlines() if r.startswith("| 120 "))
    for text in ("+0.30", "+0.55", "-0.10", "1.50"):
        assert text in row
    assert "Face err deg" in _render().splitlines()[0]
    assert "Weighted sq. deviation (cost)" in _render().splitlines()[0]


def test_unobservable_errors_print_as_n_a_not_nan() -> None:
    pt = _point(120.0, 120.0, True)
    object.__setattr__(pt.solution, "face_error_deg", float("nan"))
    result = ContinuationResult((pt,), 120.0)
    row = render_continuation_report(result, [[]], {}).splitlines()[2]
    assert "nan" not in row.lower()
    assert "n/a" in row


def test_soft_rom_breach_prints_assumption_limited_not_miscalibration() -> None:
    """D35/D32: a breach of an assumed limit is never a finding about the athlete."""
    row = next(
        r
        for r in render_continuation_report(
            _result(),
            [[], [ROM]],
            {},
            assumed_limits=frozenset({("SpineInputZ", "ROM")}),
        ).splitlines()
        if "rejected" in r
    )
    assert "assumption-limited (D32)" in row
    assert "miscalibration" not in row


def test_a_cited_breach_beside_an_assumed_one_still_reads_miscalibration() -> None:
    row = next(
        r
        for r in render_continuation_report(
            _result(),
            [[], [ROM, VEL]],
            {},
            assumed_limits=frozenset({("SpineInputZ", "ROM")}),
        ).splitlines()
        if "rejected" in r
    )
    assert "probable miscalibration (D29)" in row


def test_no_assumed_limits_by_default_keeps_the_old_wording() -> None:
    assert "probable miscalibration (D29)" in _render()


ASSUMED_VEL = frozenset({("NeckInputZ", "velocity")})
NEAR_VEL = KinematicBinding("NeckInputZ", "velocity", 395.0, 400.0, 0.9875)


def _ok_row(hits: list[KinematicBinding], **kw: object) -> str:
    result = ContinuationResult((_point(125.0, 125.0, True),), 125.0)
    text = render_continuation_report(result, [hits], {}, **kw)  # type: ignore[arg-type]
    return next(r for r in text.splitlines() if r.startswith("| 125 "))


def test_ok_rung_binding_on_an_assumed_limit_is_flagged_on_the_row() -> None:
    """#14561: a rung must never read plain ``ok`` while it binds on a prior."""
    row = _ok_row([NEAR_VEL], assumed_limits=ASSUMED_VEL)
    assert "NeckInputZ velocity 395.0 / 400.0 deg/s (98.8%) [assumed]" in row
    assert row.endswith("| ok; binds on assumed NeckInputZ velocity limit (D32) |")


def test_blocked_rung_binding_on_an_assumed_limit_is_flagged() -> None:
    result = ContinuationResult((_point(125.0, 121.0, False),), 0.0)
    text = render_continuation_report(
        result, [[NEAR_VEL]], {}, assumed_limits=ASSUMED_VEL
    )
    row = next(r for r in text.splitlines() if r.startswith("| 125 "))
    assert f"{BLOCKED}; binds on assumed NeckInputZ velocity limit (D32)" in row


def test_cited_near_binding_keeps_plain_ok_and_no_marker() -> None:
    row = _ok_row([NEAR_VEL])
    assert "[assumed]" not in row
    assert row.endswith("| ok |")


def test_unchecked_rom_joints_are_disclosed_under_the_table() -> None:
    text = _render(unchecked_rom=["LFInput", "RFInput"])
    assert "ROM unchecked (no declared range, can never bind): LFInput, RFInput" in text


def test_no_unchecked_rom_line_by_default() -> None:
    assert "ROM unchecked" not in _render()


def test_duplicate_unchecked_rom_joint_fails_closed() -> None:
    with pytest.raises(ContractViolationError):
        _render(unchecked_rom=["LFInput", "LFInput"])


def test_report_names_each_warm_started_rung() -> None:
    """A seeded rung names the accepted speed it started from (#14561)."""
    cold = _point(100.0, 100.0, True)
    blocked = ContinuationPoint(105.0, cold.solution, False, 100.0)
    reached = ContinuationPoint(110.0, cold.solution, True, 100.0)
    text = render_continuation_report(
        ContinuationResult((cold, blocked, reached), 100.0),
        [[], [], []],
        {},
    )
    assert (
        "Warm start: 105 mph seeded from 100 mph; 110 mph seeded from 100 mph" in text
    )


def test_report_omits_the_warm_start_line_when_every_rung_is_cold() -> None:
    assert "Warm start:" not in _render()
