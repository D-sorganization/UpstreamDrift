"""Synthetic closed-loop and held-out validation contracts (#17999)."""

import ast
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
from pydantic import TypeAdapter

from src.shared.python.club_data.assemble import AssembledClub, assemble
from src.shared.python.club_fitting import club_response
from src.shared.python.club_fitting.club_build import ClubBuild, synthetic_build
from src.shared.python.club_fitting.club_response import (
    AdaptiveDelivery,
    Delivery,
    Drive,
    Trajectory,
    assess_changes,
)
from src.shared.python.club_fitting.replay_sweep import ShaftFitRecord, adaptive_record

pytestmark = pytest.mark.unit
FIXTURE = Path(__file__).parents[2] / "fixtures/club_fitting/held_out_iron7.json"
OBSERVED = TypeAdapter(dict[str, Trajectory]).validate_json(FIXTURE.read_bytes())


def iron(delta: float = 0.0, part: str = "head") -> AssembledClub:
    raw = synthetic_build("iron7").model_dump()
    raw["delivery_model"] = "adaptive"
    raw[part]["mass_kg"] += delta
    return assemble(ClubBuild.model_validate(raw))


BASE = iron(), OBSERVED["baseline"]
CHANGES = (
    (iron(-0.025), OBSERVED["light_head"]),
    (iron(0.025), OBSERVED["heavy_head"]),
    (iron(0.025, "grip"), OBSERVED["heavy_grip"]),
)


def test_held_out_club_changes_track_independent_absolute_angle_solution() -> None:
    model = AdaptiveDelivery()
    result = assess_changes(model, BASE, CHANGES)
    assert result.passed and result.worst_relative_error < 0.001
    for club, expected in (BASE, *CHANGES):
        trace = model.predict(club).trajectory
        assert trace.tempo_s == pytest.approx(expected.tempo_s, abs=1e-7)
        assert trace.release_s == pytest.approx(expected.release_s, abs=1e-7)
        assert trace.impact_speed_mps == pytest.approx(
            expected.impact_speed_mps, abs=1e-5
        )
        assert trace.arm_rad == pytest.approx(expected.arm_rad, abs=1e-6)
        assert trace.wrist_rad == pytest.approx(expected.wrist_rad, abs=1e-6)


def test_no_change_and_mispaired_trajectories_fail() -> None:
    model = AdaptiveDelivery()
    frozen = model.predict(BASE[0])

    class Unchanged:
        delivery_model: Literal["adaptive"] = "adaptive"

        def predict(self, club: AssembledClub) -> Delivery:
            return frozen

    assert not assess_changes(Unchanged(), BASE, CHANGES).passed
    first, second, third = CHANGES
    wrong = first[1].model_copy(update={"arm_rad": second[1].arm_rad})
    assert not assess_changes(model, BASE, [(first[0], wrong), second, third]).passed


def test_disjoint_physical_builds_and_observable_changes_required() -> None:
    model = AdaptiveDelivery()
    alias = replace(CHANGES[0][0], build_id="renamed")
    with pytest.raises(ValueError, match="held-out"):
        assess_changes(model, BASE, CHANGES, calibration=[alias])
    for invalid in [CHANGES[:1], (*CHANGES, BASE), (*CHANGES, CHANGES[0])]:
        with pytest.raises(ValueError, match="held-out"):
            assess_changes(model, BASE, invalid)
    with pytest.raises(ValueError, match="signal"):
        assess_changes(model, BASE, [(CHANGES[0][0], BASE[1]), CHANGES[1]])


def test_taper_only_reduces_driving_torque() -> None:
    drive = Drive(stall_nm=10, free_rad_s=20, lower_rad=-2, upper_rad=1)
    assert drive.limit(15, 10) == 5
    assert drive.limit(-15, -10) == -5
    assert drive.limit(-15, 20) == -10
    assert drive.limit(15, 21) == 0
    assert drive.limit(2, 5) == 2
    with pytest.raises(ValueError):
        Drive(stall_nm=-1, free_rad_s=20, lower_rad=-2, upper_rad=1)
    with pytest.raises(ValueError, match="ROM"):
        Drive(stall_nm=10, free_rad_s=20, lower_rad=1, upper_rad=1)


def test_out_of_envelope_is_rejected_even_between_release_and_start() -> None:
    narrow = Drive(stall_nm=23, free_rad_s=30, lower_rad=-1.29, upper_rad=1)
    model = AdaptiveDelivery(wrist=narrow)
    model.predict(CHANGES[0][0])
    with pytest.raises(ValueError, match="ROM"):
        model.predict(BASE[0])


@pytest.mark.parametrize("inertia", [0.01, float("inf"), True])
def test_invalid_inertial_inputs_fail_closed(inertia: float) -> None:
    with pytest.raises(ValueError):
        AdaptiveDelivery().predict(replace(BASE[0], moi_butt_kg_m2=inertia))


def test_adaptive_v2_record_preserves_provenance_and_limits() -> None:
    model = AdaptiveDelivery()
    row = adaptive_record(model, BASE[0])
    assert row == adaptive_record(model, replace(BASE[0], build_id="other"))
    assert row == ShaftFitRecord.from_dict(row.model_dump())
    assert row.delivery_model == "adaptive" and row.strike is None
    assert row.peak_torque_nm == row.torque_limit_nm == 100
    assert row.torque_feasible and row.rom_feasible
    assert row.metrics["source"] == "synthetic"
    assert row.metrics["release_s"] == pytest.approx(BASE[1].release_s)
    assert row.input_hash
    assert row.input_hash != adaptive_record(model, CHANGES[0][0]).input_hash
    arm = Drive(stall_nm=95, free_rad_s=18, lower_rad=-2.3, upper_rad=1.4)
    altered = adaptive_record(AdaptiveDelivery(arm=arm), BASE[0])
    assert row.input_hash != altered.input_hash


def test_response_imports_only_assembly_and_constants_from_project() -> None:
    tree = ast.parse(Path(club_response.__file__).read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0
            modules.add(node.module or "")
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
    assert {m for m in modules if m.startswith("src.")} == {
        "src.shared.python.club_data.assemble",
        "src.shared.python.core.physics_constants",
    }
    assert not any(m.startswith(("PyQt", "PySide")) for m in modules)
