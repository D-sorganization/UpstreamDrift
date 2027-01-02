"""``--address-only`` dispatch and the address report writer (#11737)."""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.motion_matching.pipeline import cli

pytestmark = pytest.mark.unit


def test_parser_accepts_address_only() -> None:
    args = cli.build_parser().parse_args(["--address-only"])
    assert args.address_only is True
    assert cli.build_parser().parse_args([]).address_only is False


@pytest.mark.parametrize("flag", [True, False])
def test_main_dispatches_on_address_only(
    monkeypatch: pytest.MonkeyPatch, flag: bool
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(cli, "run_address_stage", lambda a: calls.append("address"))
    monkeypatch.setattr(cli, "run_pipeline", lambda a: calls.append("full"))
    argv = ["cli", "--address-only"] if flag else ["cli"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert calls == (["address"] if flag else ["full"])


def test_run_address_stage_writes_report_with_hip_coordinates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    names = ("pelvis_tx", "hip_rotation_l", "hip_adduction_l", "knee_angle_l")
    cal_res = SimpleNamespace(
        address_report={"foot_progression": {"left": {"error_deg": 0.4}}},
        kin=SimpleNamespace(coordinate_order=names),
        address2=SimpleNamespace(q=np.radians([0.0, -12.0, 5.0, 30.0])),
    )
    monkeypatch.setattr(
        cli, "calibrate_run", lambda a: SimpleNamespace(cal_res=cal_res)
    )
    report = cli.run_address_stage(Namespace(out=tmp_path))
    assert report["hip_coordinates_deg"] == pytest.approx(
        {"hip_rotation_l": -12.0, "hip_adduction_l": 5.0}
    )
    assert report["address_coordinates_deg"] == pytest.approx(
        {"hip_rotation_l": -12.0, "hip_adduction_l": 5.0, "knee_angle_l": 30.0}
    )
    assert report["address_translations_m"] == pytest.approx({"pelvis_tx": 0.0})
    written = json.loads((tmp_path / "address_report.json").read_text())
    assert written["address_coordinates_deg"]["knee_angle_l"] == pytest.approx(30.0)
    assert written["foot_progression"]["left"]["error_deg"] == 0.4


def test_calibrated_run_is_a_plain_record() -> None:
    run = cli.CalibratedRun(None, None, {}, (), None)  # type: ignore[arg-type]
    assert run.base_spec == {}


def test_canonical_address_enables_foot_progression_by_default() -> None:
    """R3 (#12683): the canonical commands pass no ``--foot-progression``, so
    the parser default is what turns the trail foot out at address."""
    from src.shared.python.motion_matching.pipeline.address_feet import (
        CANONICAL_FOOT_PROGRESSION,
        MODES,
    )

    canonical = ["--address-only", "--static-seeds", "--fix-club-markers"]
    args = cli.build_parser().parse_args(canonical)
    assert args.foot_progression == CANONICAL_FOOT_PROGRESSION == "style"
    action = next(
        a for a in cli.build_parser()._actions if a.dest == "foot_progression"
    )
    assert action.choices is not None
    assert tuple(action.choices) == MODES


def test_address_wrist_check_reports_both_sides_without_clipping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bounds = cli.wrist_bounds()
    names = tuple(bounds)
    q = np.zeros(len(names))
    q[names.index("RWInputX")] = bounds["RWInputX"][1] + np.radians(1.0)
    cal = SimpleNamespace(
        address_report={},
        kin=SimpleNamespace(coordinate_order=names),
        address2=SimpleNamespace(q=q),
    )
    monkeypatch.setattr(cli, "calibrate_run", lambda a: SimpleNamespace(cal_res=cal))
    cli.run_address_stage(Namespace(out=tmp_path))
    check = json.loads((tmp_path / "address_report.json").read_text())["wrist_check"]
    assert set(check) == set(names)
    assert check["LWInputY"]["within_bounds"]
    assert not check["RWInputX"]["within_bounds"]
    assert check["RWInputX"]["angle_deg"] == pytest.approx(
        check["RWInputX"]["limits_deg"][1] + 1.0
    )
