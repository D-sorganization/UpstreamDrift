"""The family adapter on the real MuJoCo flexible chain (#17860).

The body motion is synthetic. A short hand-made swing and coarse sampling keep
the runs brief. They check the adapter, not that a golfer could make the swing.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.swing_comparison import flexible_solver
from src.shared.python.swing_comparison.delivery import DeliveryFailure, ImpactTrim
from src.shared.python.swing_comparison.flexible_baseline import (
    FlexibleBaseline,
    shaft_model_id,
)
from src.shared.python.swing_comparison.swing_family import (
    SwingFamilySpec,
    SwingLibraryRecord,
)
from src.shared.python.swing_comparison.variation import ValidityStatus

pytest.importorskip("mujoco")
pytestmark = [pytest.mark.unit, pytest.mark.requires_mujoco]
SPECS = Path(__file__).resolve().parents[2] / "fixtures/club_face"


def document(club: str) -> dict:
    return json.loads((SPECS / f"spec_{club}.json").read_bytes())


@pytest.fixture(scope="module")
def baseline() -> FlexibleBaseline:
    """A slow synthetic driver swing from 0.8 s on, resampled for speed."""
    from src.shared.python.swing_comparison.synthetic_baseline import (
        synthetic_baseline,
    )

    return synthetic_baseline("driver", document("driver"))


@pytest.fixture(scope="module")
def solver(baseline: FlexibleBaseline) -> flexible_solver.FlexibleSwingSolver:
    return flexible_solver.FlexibleSwingSolver(baseline)


def request(baseline: FlexibleBaseline, **axes: object) -> SwingLibraryRecord:
    return SwingLibraryRecord.model_validate(
        {
            "schema_version": "1.0",
            "record_id": "case",
            "requested_params": {"club": baseline.club} | axes,
            "achieved_params": None,
            "shaft_model_id": baseline.shaft_model_id,
            "operator_pipeline_version": "1.0",
            "unretimed_ref_id": baseline.baseline_id,
            "achieved_retiming_alpha": None,
            "limiting_constraint": None,
            "provenance_hash": "0" * 64,
            "execution_status": "not_run",
            "validity_badge": "unverified",
            "retiming_mode": "uniform",
        }
    )


def test_a_rigid_shaft_never_becomes_a_baseline(baseline: FlexibleBaseline) -> None:
    rigid = json.dumps(document("driver")).encode()
    with pytest.raises(ValueError, match="rigid"):
        replace(baseline, spec_bytes=rigid)
    with pytest.raises(ValueError, match="carries a driver"):
        replace(baseline, club="7iron")
    assert shaft_model_id(baseline.spec_bytes).startswith("chain-driver-")


def test_shaft_id_changes_with_stiffness(baseline: FlexibleBaseline) -> None:
    from src.shared.python.motion_matching.execution.spec_builder import (
        with_shaft_model,
    )

    softer = with_shaft_model(
        document("driver"), "driver", "chain", {"stiffness_scale": 0.9}
    )
    assert shaft_model_id(json.dumps(softer).encode()) != baseline.shaft_model_id


def test_archive_round_trip_keeps_the_identity(
    baseline: FlexibleBaseline, tmp_path: Path
) -> None:
    path = tmp_path / "swing.npz"
    baseline.save(path)
    assert FlexibleBaseline.load(path).content_sha256() == baseline.content_sha256()
    assert baseline.preview().source == "fixture"


def test_step_and_reference_come_from_the_flexible_model(
    solver: flexible_solver.FlexibleSwingSolver, baseline: FlexibleBaseline
) -> None:
    fastest = solver.max_frequency_hz(baseline.body_q[[0, baseline.impact]])
    assert 100 < fastest < 1000
    assert solver.step_s < 1 / (30 * fastest)
    ref = solver.reference
    side, up = ref.axes
    np.testing.assert_allclose(
        np.array([side, up, ref.direction]) @ np.array([side, up, ref.direction]).T,
        np.eye(3),
        atol=1e-12,
    )


def test_trim_moves_the_face_as_asked_and_keeps_the_grip_closed(
    solver: flexible_solver.FlexibleSwingSolver, baseline: FlexibleBaseline
) -> None:
    hit, top = baseline.impact, baseline.top
    window = slice(hit - 1, hit + 2)
    moved = solver.trimmed(baseline.body_q, ImpactTrim(x_mm=5, y_mm=-3, face_deg=2))
    np.testing.assert_array_equal(moved[: top + 1], baseline.body_q[: top + 1])
    before, after = (
        solver._frames(q[window], ("Clubhead",)) for q in (baseline.body_q, moved)
    )
    side, up = solver.reference.axes
    turn = after[0][1, 0] @ before[0][1, 0].T
    assert np.degrees(np.arctan2(turn[1, 0], turn[0, 0])) == pytest.approx(2, abs=1e-3)
    assert np.linalg.norm(moved[hit] - baseline.body_q[hit]) < 0.5
    closed = solver.project(moved[window])
    np.testing.assert_allclose(closed, moved[window], atol=1e-9)


@pytest.mark.parametrize("scale", [1.12, 0.88])
def test_arc_is_calibrated_on_the_model(
    solver: flexible_solver.FlexibleSwingSolver,
    baseline: FlexibleBaseline,
    scale: float,
) -> None:
    path, result = solver.body_path(
        SwingFamilySpec(club="driver", arc_length_scale=scale)
    )
    assert result.achieved_params.arc_length_scale == pytest.approx(scale, rel=1e-6)
    np.testing.assert_array_equal(path[0], baseline.body_q[0])
    np.testing.assert_array_equal(
        path[baseline.impact :], baseline.body_q[baseline.impact :]
    )
    # Only the trunk turns, so the feet stay planted and the grip stays closed.
    rest = [k for k, n in enumerate(solver.chain.body_names) if n != "TorsoInput"]
    np.testing.assert_array_equal(path[:, rest], baseline.body_q[:, rest])


def test_trail_arm_follows_a_large_trim_without_changing_branch(
    solver: flexible_solver.FlexibleSwingSolver, baseline: FlexibleBaseline
) -> None:
    """Closing each sample alone jumped 4 deg in 1 ms and needed 27 kN of support."""
    path, _ = solver.body_path(SwingFamilySpec(club="driver", arc_length_scale=1.12))
    moved = solver.trimmed(path, ImpactTrim(x_mm=-34.0, y_mm=-29.0, face_deg=-2.6))
    change = np.diff(moved - path, axis=0)
    assert np.degrees(np.abs(change).max()) < 1.5


def test_unconnected_operators_fail_instead_of_being_ignored(
    solver: flexible_solver.FlexibleSwingSolver, baseline: FlexibleBaseline
) -> None:
    case = solver.solve(request(baseline, plane_tilt_deg=6.0))
    assert case.record.execution_status == "solver_failed"
    assert "plane_tilt_deg" in str(case.record.limiting_constraint)
    assert case.bundle is None


def test_requests_for_another_shaft_or_baseline_are_refused(
    solver: flexible_solver.FlexibleSwingSolver, baseline: FlexibleBaseline
) -> None:
    row = request(baseline)
    for change in ({"shaft_model_id": "other"}, {"unretimed_ref_id": "other"}):
        with pytest.raises(ValueError, match="another"):
            solver.solve(row.model_copy(update=change))


def test_failed_delivery_reports_its_reason_and_no_swing(
    solver: flexible_solver.FlexibleSwingSolver,
    baseline: FlexibleBaseline,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missed(*_: object) -> None:
        raise DeliveryFailure("Target speed outside tempo bracket")

    monkeypatch.setattr(solver, "deliver", missed)
    case = solver.solve(request(baseline, target_chs_mph=135.0))
    assert case.record.execution_status == "solver_failed"
    assert case.record.achieved_params is None
    assert "outside tempo bracket" in str(case.record.limiting_constraint)
    assert case.diagnostics["failure"] == case.record.limiting_constraint


@pytest.mark.slow
def test_baseline_solves_with_flexible_states_loads_and_named_limits(
    solver: flexible_solver.FlexibleSwingSolver, baseline: FlexibleBaseline
) -> None:
    case = solver.solve(request(baseline))
    row, run = case.record, case.bundle
    assert row.execution_status == "completed" and run is not None
    assert row.validity_badge != "verified"
    assert row.achieved_retiming_alpha == 1.0
    assert run.source == "fixture"
    assert run.validity is ValidityStatus.MODEL_DEPENDENT
    bends = np.array([s.shaft_q for s in run.samples])
    assert np.abs(bends).max() > 0.01
    assert case.diagnostics["halving"]["failures"] == ()
    # The hand-made swing is not balanced, and the record must say so.
    assert "root_balance" in str(row.limiting_constraint)
    assert row.achieved_params is not None
    assert row.achieved_params.max_force_residual_n == pytest.approx(
        case.diagnostics["root_residual_force_n"]
    )
