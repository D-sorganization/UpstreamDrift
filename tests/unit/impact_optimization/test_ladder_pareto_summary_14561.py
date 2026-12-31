"""SHOW-C5 (#14561): the ladder verdict carries the speed / deviation front.

The strict Pareto kernel existed but no run used it, the runner never listed the
ROM slots that cannot bind, and restricting the envelope to the controlled joints
dropped the per-side assumed ROM labels, so a breach of an uncited bound read as
a probable miscalibration of a cited one.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.contracts import PreconditionError
from src.shared.python.impact_optimization import (
    full_body_ladder,
    full_body_ladder_run as cli,
    ladder_verification,
)
from src.shared.python.impact_optimization.kinematic_binding import KinematicBinding
from src.shared.python.impact_optimization.full_body_ladder import LadderRun
from src.shared.python.impact_optimization.full_body_ladder_run import _report_text
from src.shared.python.impact_optimization.full_body_rollout import envelope_subset
from src.shared.python.impact_optimization.ladder_verification import (
    FullFidelityCheck,
    summarise_ladder,
)
from src.shared.python.impact_optimization.physiological_envelope import (
    PhysiologicalEnvelope,
)
from src.shared.python.impact_optimization.speed_continuation import (
    ContinuationPoint,
    ContinuationResult,
)
from src.shared.python.loop_nullspace.capacity import CapacitySubject, capacity_for

pytestmark = pytest.mark.unit

JOINTS = ("LEInput", "LFInput")


def _run(*rungs: tuple[float, float, float, bool]) -> tuple[LadderRun, tuple[Any, ...]]:
    """Ladder from ``(target mph, replay mph, deviation from fit, replay ok)``."""
    points, checks = [], []
    for target, replay, deviation, ok in rungs:
        sol = SimpleNamespace(
            achieved_speed_mph=target,
            binding_joints=(),
            face_to_path_deg=0.0,
            face_error_deg=0.0,
            path_error_deg=0.0,
            aoa_error_deg=0.0,
            deviation=0.0,
            deviation_from_fit=deviation,
            outcome=SimpleNamespace(torque_nm=np.zeros((2, len(JOINTS)))),
        )
        points.append(ContinuationPoint(target, sol, True))  # type: ignore[arg-type]
        checks.append(FullFidelityCheck(target, target, replay, 0.0, 0.0, 0.0, ok))
    impact = SimpleNamespace(speed_mph=110.0, face_deg=0.0, path_deg=0.0, aoa_deg=0.0)
    run = LadderRun(
        impact,  # type: ignore[arg-type]
        ContinuationResult(tuple(points), points[-1].speed_target_mph),
        ((),) * len(points),
        JOINTS,
        (),
    )
    return run, tuple(checks)


def _env(**slots: Any) -> PhysiologicalEnvelope:
    return PhysiologicalEnvelope(
        names=JOINTS,
        tau_max_negative_nm=np.full(2, 50.0),
        tau_max_positive_nm=np.full(2, 50.0),
        rom_deg=np.array([(-90.0, 90.0), (-90.0, 90.0)]),
        vel_max_deg_s=np.full(2, 1.0e6),
        assumed_torque_slots=(),
        assumed_velocity_slots=(),
        **slots,
    )


def test_summary_front_holds_only_undominated_accepted_rungs() -> None:
    """110 is dominated by 115; 125 failed its replay and cannot set the front."""
    run, checks = _run(
        (105.0, 105.1, 0.10, True),
        (110.0, 110.2, 0.30, True),
        (115.0, 115.3, 0.20, True),
        (125.0, 122.0, 0.05, False),
    )
    front = summarise_ladder(run, checks, {})["pareto_front"]
    assert [r["target_mph"] for r in front["rungs"]] == [105.0, 115.0]
    assert [r["full_mph"] for r in front["rungs"]] == [105.1, 115.3]
    assert [r["deviation_from_fit"] for r in front["rungs"]] == [0.10, 0.20]
    assert (front["dominated"], front["not_accepted"]) == (1, 1)
    assert front["max_feasible_mph"] == 115.3


def test_a_diverged_replay_leaves_an_empty_front_not_a_crash() -> None:
    """A non-finite rejected rung is counted; nothing accepted reads as null."""
    run, checks = _run((105.0, float("nan"), 0.1, False))
    summary = summarise_ladder(run, checks, {})
    assert summary["rungs"][0]["full_mph"] is None
    assert "nan" not in summary["claim_top_rung"].lower()
    json.dumps(summary, allow_nan=False)
    front = summary["pareto_front"]
    assert front["rungs"] == [] and front["max_feasible_mph"] is None
    assert front["not_accepted"] == 1
    assert json.loads(json.dumps(front)) == front


def test_envelope_subset_keeps_the_assumed_rom_sides() -> None:
    """An assumed (uncited) ROM side stays assumed on the controlled subset."""
    env = _env(assumed_rom_sides=(("LEInput", "lower"), ("LFInput", "upper")))
    sub = envelope_subset(env, ("LFInput",))
    assert sub.assumed_rom_sides == (("LFInput", "upper"),)
    assert sub.assumed_limits() == {("LFInput", "ROM:upper")}


def test_run_report_lists_controlled_joints_without_a_rom() -> None:
    """The runner passes the unbounded ROM slots, so the report names them."""
    subject = CapacitySubject(mass_kg=78.0, stature_m=1.71)
    cap = capacity_for(JOINTS, subject)
    env = dataclasses.replace(
        _env(unbounded_rom_slots=("LFInput",)),
        rom_deg=np.array([(-90.0, 90.0), (-np.inf, np.inf)]),
        tau_max_negative_nm=cap.tau_max_negative_nm,
        tau_max_positive_nm=cap.tau_max_positive_nm,
    )
    run, checks = _run((125.0, 125.0, 0.1, True))
    text = _report_text(
        run, env, JOINTS, subject, {}, summarise_ladder(run, checks, {})
    )
    assert "ROM unchecked (no declared range, can never bind): LFInput" in text


def _reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run: LadderRun,
    checks: tuple[Any, ...],
) -> tuple[dict[str, Any], str]:
    """Exercise the production CLI writers using only synthetic solver outputs."""
    from src.shared.python.motion_matching.same_input import plant

    subject = CapacitySubject(mass_kg=78.0, stature_m=1.71)
    cap = capacity_for(JOINTS, subject)
    env = dataclasses.replace(
        _env(),
        tau_max_negative_nm=cap.tau_max_negative_nm,
        tau_max_positive_nm=cap.tau_max_positive_nm,
    )
    scene = cli._SceneInputs(b"{}", {}, None, JOINTS, None, None, {"bundle_sample": 1})
    monkeypatch.setattr(cli, "_scene_inputs", lambda *_: scene)
    monkeypatch.setattr(cli, "CONTROLLED_JOINTS", frozenset(JOINTS))
    monkeypatch.setattr(cli, "_window", lambda *_: None)
    monkeypatch.setattr(plant, "VectorPlant", lambda *_: None)
    monkeypatch.setattr(PhysiologicalEnvelope, "from_spec", lambda *_: env)
    monkeypatch.setattr(full_body_ladder, "run_full_body_ladder", lambda *a, **kw: run)
    monkeypatch.setattr(
        ladder_verification, "verify_at_full_fidelity", lambda *_: checks
    )
    assert cli.main(["--out", str(tmp_path)]) == 0
    return json.loads((tmp_path / "summary.json").read_text()), (
        tmp_path / "report.md"
    ).read_text()


@pytest.mark.parametrize("accepted", [True, False])
def test_cli_report_and_json_agree_on_the_verified_speed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accepted: bool
) -> None:
    run, checks = _run(
        (115.0, 115.3, 0.2, True), (125.0, 124.7 if accepted else 121.0, 0.35, accepted)
    )
    checks = (
        checks[0],
        dataclasses.replace(
            checks[1], face_error_deg=0.15, path_error_deg=-0.35, aoa_error_deg=0.42
        ),
    )
    summary, text = _reports(tmp_path, monkeypatch, run, checks)
    assert summary["claim_top_rung"] in text
    assert (
        f"Max Feasible Replay Speed | {summary['pareto_front']['max_feasible_mph']:.1f} mph"
        in text
    )
    assert "| +0.15 | -0.35 | +0.42 |" in text
    assert ("| Accepted |" if accepted else "| Rejected |") in text
    assert "125 mph target reached" not in text
    assert "Search Diagnostics" in text


def test_replay_only_rom_breach_is_named_with_no_accepted_speed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, checks = _run((125.0, 125.0, 0.2, True))
    hit = KinematicBinding("LEInput", "ROM", 99.0, 90.0, 1.1, "upper")
    replay = dataclasses.replace(
        checks[0],
        kinematic=(hit,),
        assumed_limits=frozenset({("LEInput", "ROM:upper")}),
    )
    summary, text = _reports(tmp_path, monkeypatch, run, (replay,))
    assert summary["reached_full_mph"] is None
    assert "Max Feasible Replay Speed | No Accepted Rung" in text
    assert "LEInput ROM" in text and "assumption-limited" in text
    assert "125 mph target reached" not in text


def test_replay_checks_must_belong_to_the_search_rung() -> None:
    run, checks = _run((115.0, 115.1, 0.2, True), (125.0, 121.0, 0.35, False))
    with pytest.raises(PreconditionError, match="rung"):
        summarise_ladder(run, checks[::-1], {})
    wrong = dataclasses.replace(checks[0], search_speed_mph=112.0)
    with pytest.raises(PreconditionError, match="rung"):
        summarise_ladder(run, (wrong, checks[1]), {})


@pytest.mark.parametrize("bad", [True, 0.0, -1.0, float("nan"), float("inf"), 10**400])
def test_invalid_replay_speed_cannot_be_marked_accepted(bad: Any) -> None:
    run, checks = _run((125.0, bad, 0.1, True))
    with pytest.raises(PreconditionError, match="speed"):
        summarise_ladder(run, checks, {})


def test_missing_checks_and_non_boolean_verdict_are_refused() -> None:
    run, checks = _run((125.0, 125.0, 0.1, True))
    with pytest.raises(PreconditionError, match="rung"):
        summarise_ladder(run, (), {})
    with pytest.raises(PreconditionError, match="tolerances"):
        summarise_ladder(
            run, (dataclasses.replace(checks[0], tolerances_met="false"),), {}
        )


def test_report_rejects_search_success_on_a_slower_synthetic_plant() -> None:
    from tests.unit.impact_optimization.test_ladder_verification import _env as envelope
    from tests.unit.impact_optimization.test_ladder_verification import _run as search
    from tests.unit.impact_optimization.test_ladder_verification import _window

    run = search()
    replay = ladder_verification.verify_at_full_fidelity(
        run, _window(scale=0.9), envelope()
    )
    summary = summarise_ladder(run, replay, {})
    report = ladder_verification.render_replay_report(summary)
    assert all(row["search_feasible"] for row in summary["rungs"])
    assert report.count("| Rejected |") == len(replay)
    assert "110 mph NOT reached" in report
    assert "Max Feasible Replay Speed | No Accepted Rung" in report


def test_report_uses_the_same_boundary_as_the_kinematic_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.shared.python.impact_optimization.kinematic_binding import over_limit

    run, checks = _run((125.0, 125.0, 0.2, True))
    edge = float(np.nextafter(1.0, 2.0))
    hit = KinematicBinding("LEInput", "ROM", 90.0 * edge, 90.0, edge, "upper")
    assert not over_limit((hit,))
    search = dataclasses.replace(run, kinematic_by_rung=((hit,),))
    replay = dataclasses.replace(checks[0], kinematic=(hit,))
    summary, text = _reports(tmp_path, monkeypatch, search, (replay,))
    assert summary["rungs"][0]["accepted"]
    assert "LEInput ROM" in text
    assert "rejected: exceeds" not in text
