"""Replay the archived driver's grip separately from today's geometry (#17703)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from scripts import grip_closure_report as report
from scripts.set_spec_grip_rotation import read_totals
from src.shared.python.grip_contact.swing_input import load_coordinate_swing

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


def test_replay_grip_is_the_one_recorded_beside_the_fixture():
    """The fixture's own model, not only the receipt, names the wrist totals."""
    path = report.FIXTURES / "spec_driver.json"
    provenance = json.loads((report.FIXTURES / "provenance.json").read_bytes())
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == (provenance["clubs"]["driver"]["spec_sha256"])
    )
    recorded = json.loads(path.read_bytes())["subject"]["grip_rotation_deg"]
    replayed = report.replay_spec("driver", "fixture")["subject"]["grip_rotation_deg"]
    assert replayed == recorded


def test_replay_matches_the_unmigrated_swing_on_its_own_model():
    """The mirrored-arm swing on the replay grip equals the original solve.

    ``swing_q_driver_native.npz`` predates the right-arm migration (#14746) and
    belongs to ``spec_driver.json``. Both pairs must give the same residual at
    every frame, so the replay grip is the solved one and not merely a close one.
    """
    pytest.importorskip("mujoco")
    recorded = json.loads((report.FIXTURES / "spec_driver.json").read_bytes())
    residuals = []
    for spec, name in (
        (recorded, "swing_q_driver_native.npz"),
        (report.replay_spec("driver", "fixture"), "swing_q_driver.npz"),
    ):
        swing = load_coordinate_swing(
            report.FIXTURES / name,
            report.FIXTURES / "address_poses.json",
            "driver",
            spec["coordinate_order"],
        )
        residual = report._plant_series("mujoco", spec, swing.q).residual_m
        assert residual is not None and residual.size == 908
        residuals.append(residual)
    np.testing.assert_allclose(residuals[1], residuals[0], rtol=0.0, atol=1e-9)
