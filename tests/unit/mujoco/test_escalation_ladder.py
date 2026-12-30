"""WP4 scorecard contracts. No dynamics or physical acceptance implied."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python import escalation_ladder as ladder


pytestmark = pytest.mark.unit


def sample(index: int = 0) -> ladder.RungOutcome:
    return ladder.RungOutcome(
        rung_id=ladder.RUNG_ORDER[index],
        tracking_rms_rad=0.01,
        energy_drift_j=1.0,
        contact_residual_n=3.0,
        root_assist_n=0.0,
        elapsed_cpu_s=1.0,
        tau_ff_rms_nm=10.0,
        tau_fb_rms_nm=0.0,
    )


def test_separate_torque_channels_and_limits() -> None:
    ff = np.array([[3.0, -3.0], [3.0, -3.0]])
    fb = np.array([[1.0, -1.0], [1.0, -1.0]])
    metrics = ladder.torque_metrics(ff, fb)
    assert metrics == (3.0, 1.0)
    gates = ladder.PassGates(max_feedback_ratio=(0.0, 0.25, 0.5))
    for i in range(3):
        out = replace(sample(i), tau_ff_rms_nm=metrics[0], tau_fb_rms_nm=metrics[1])
        assert out.feedback_ratio == pytest.approx(1 / 3)
        assert ladder.evaluate_pass_gates(out, gates) is (i == 2)
    assert not ladder.evaluate_pass_gates(replace(out, tau_ff_rms_nm=0.0), gates)


def test_no_surrogate_or_header_only_acceptance(tmp_path: Path) -> None:
    assert not hasattr(ladder, "_sim_rung")
    path = tmp_path / "bad.c3d"
    path.write_bytes(b"\x02P" + bytes(510))
    with pytest.raises(ladder.CorruptC3DInputError):
        ladder.validate_c3d_file(path)


@pytest.mark.parametrize("bad", [True, np.bool_(False), np.nan, np.inf, -1, 10**400])
def test_invalid_numbers(bad: float) -> None:
    with pytest.raises(ladder.LadderValidationError):
        ladder.PassGates(max_energy_drift_j=bad)
    with pytest.raises(ladder.LadderValidationError):
        replace(sample(), tau_fb_rms_nm=bad)


def test_receipt_recomputes_order_budgets_and_verdict() -> None:
    first = replace(sample(), tracking_rms_rad=1.0)
    second = replace(sample(1), elapsed_cpu_s=121.0)
    third = sample(2)
    receipt = ladder.score_ladder((first, second, third))
    assert receipt.winning_rung == third.rung_id
    assert ladder.verify_receipt(receipt)
    for forged in (
        replace(receipt, schema_version="old"),
        replace(receipt, rung_history=(second, third)),
        replace(receipt, rung_history=(sample(), second, third)),
        replace(
            receipt, rung_history=(first, second, replace(third, root_assist_n=1.0))
        ),
        replace(
            receipt, rung_history=(first, second, replace(third, tau_fb_rms_nm=50.0))
        ),
    ):
        with pytest.raises(ladder.LadderValidationError):
            ladder.verify_receipt(forged)
    failure = ladder.score_ladder((first, second, replace(third, energy_drift_j=10.0)))
    assert failure.final_status == "FAIL"
    assert failure.winning_rung is None
    assert ladder.verify_receipt(failure)


@pytest.mark.parametrize("bad_channel", ["none", "points", "analogs", "truncated"])
def test_read_real_frames(tmp_path: Path, bad_channel: str) -> None:
    ezc3d = pytest.importorskip("ezc3d")
    data = ezc3d.c3d()
    for group, rate in (("POINT", 100.0), ("ANALOG", 200.0)):
        data["parameters"][group]["RATE"]["value"] = [rate]
        data["parameters"][group]["LABELS"]["value"] = ["channel"]
    data["parameters"]["POINT"]["UNITS"]["value"] = ["mm"]
    data["data"]["points"] = np.ones((3, 1, 200))
    data["data"]["analogs"] = np.ones((1, 1, 400))
    if bad_channel in ("points", "analogs"):
        data["data"][bad_channel][0, 0, 10] = np.nan
    path = tmp_path / "sample.c3d"
    data.write(str(path))
    if bad_channel == "truncated":
        path.write_bytes(path.read_bytes()[:-1024])
    if bad_channel == "none":
        assert ladder.validate_c3d_file(path) == path
    else:
        with pytest.raises(ladder.CorruptC3DInputError):
            ladder.validate_c3d_file(path)
