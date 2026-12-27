"""Replay the archived driver's grip separately from today's geometry (#17703)."""

from __future__ import annotations

import json

import pytest

from scripts import grip_closure_report as report
from scripts.set_spec_grip_rotation import read_totals

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_driver_replays_only_the_recorded_wrist_configuration():
    path = report.SPECS / "full_body_spec_anthro_driver.json"
    original = path.read_bytes()
    current = json.loads(original)
    fitted = report.replay_spec("driver", "fixture")
    assert fitted["subject"]["grip_rotation_deg"] == read_totals(
        report.SPECS / "evidence/grip_roll/neutral_grip_a2.json"
    )
    assert fitted["coordinate_order"] == current["coordinate_order"]
    assert fitted["closure"] == current["closure"]
    changed = [
        old["child"]
        for old, new in zip(current["joints"], fitted["joints"], strict=True)
        if old != new
    ]
    assert len(changed) == 1 and "RHandStandoff" in changed[0]
    assert report.replay_spec("driver", "current") == current
    assert path.read_bytes() == original


def test_no_historical_driver_adjustment_for_iron():
    assert report.replay_spec("iron7", "fixture") == report.replay_spec(
        "iron7", "current"
    )


@pytest.mark.parametrize("club,grip", [("driver", "guess"), ("unknown", "fixture")])
def test_unknown_basis_is_never_silently_assumed(club, grip):
    with pytest.raises(ValueError):
        report.replay_spec(club, grip)


def test_fixture_requires_matching_provenance(monkeypatch, tmp_path):
    document = json.loads((report.FIXTURES / "provenance.json").read_bytes())
    document["clubs"]["driver"]["fixture_sha256"] = "0" * 64
    for name in ("address_poses.json", "swing_q_driver.npz"):
        (tmp_path / name).write_bytes((report.FIXTURES / name).read_bytes())
    (tmp_path / "provenance.json").write_text(json.dumps(document))
    monkeypatch.setattr(report, "FIXTURES", tmp_path)
    with pytest.raises(ValueError, match="provenance"):
        report.swing_closure_report("driver")


def test_cli_reports_both_bases_and_retains_engine_unavailability(tmp_path):
    outputs = []
    for basis in ("fixture", "current"):
        path = tmp_path / f"{basis}.json"
        assert report.main(["--output", str(path), "--grip", basis]) == 0
        outputs.append(json.loads(path.read_bytes()))
    fixture, current = outputs
    assert set(fixture) == set(report.CLUBS)
    assert current["driver"]["pinocchio"]["residual_kind"] == "weld_log_linear"
    assert current["driver"]["mujoco"]["residual_kind"] == "frame_distance"
    assert current["driver"]["opensim"]["residual_kind"] == "frame_distance"
    for engine, row in fixture["driver"].items():
        other = current["driver"][engine]
        assert row["grip_basis"] == "fixture-a2"
        assert other["grip_basis"] == "current"
        assert row["spec_sha256"] != other["spec_sha256"]
        assert row["fixture_sha256"] == other["fixture_sha256"]
        if not row["available"]:
            assert row["max_m"] is None and row["reason"]
        else:
            assert row["frames"] == other["frames"] == 908
    assert (
        fixture["iron7"]["mujoco"]["spec_sha256"]
        == current["iron7"]["mujoco"]["spec_sha256"]
    )
