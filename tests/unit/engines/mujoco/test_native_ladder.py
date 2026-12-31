"""Full-body WP4 measurements on the synthetic four-support address."""

from typing import Any

import numpy as np
import pytest
from src.engines.physics_engines.mujoco.python import native_ladder as ladder
from src.engines.physics_engines.mujoco.python.escalation_ladder import (
    RUNG_ORDER,
    LadderReceipt,
    LadderValidationError,
    PassGates,
    verify_receipt,
)
from src.engines.physics_engines.mujoco.python.flex_control import FlexControl
from src.shared.python.grip_contact import default_bushing

from .test_flex_contact import address as address

mj = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit


@pytest.fixture
def inputs(address: tuple[bytes, np.ndarray]) -> dict[str, Any]:
    raw, pose = address
    names = FlexControl(raw, limit_nm=70).native_coordinate_order
    return {
        "model_bytes": raw,
        "reference": {
            n: np.full(6, v)
            for n, v in zip(reversed(names), reversed(pose), strict=True)
        },
        "impact_index": 2,
        "limit_nm": 70,
        "bushing": default_bushing().scaled(0.01),
    }


def test_diagnostic_stops_at_first_pass(inputs: dict[str, Any]) -> None:
    inputs["limit_nm"] = np.uint8(70)
    result = ladder.run_native_ladder(**inputs)
    assert isinstance(result, LadderReceipt)
    assert verify_receipt(result) and result.winning_rung == RUNG_ORDER[0]
    (stage,) = result.rung_history
    assert stage.tau_fb_rms_nm == stage.root_assist_n == 0
    assert 0 < stage.tau_ff_rms_nm <= 70
    assert 0 < stage.contact_residual_n < 25
    assert 0 < stage.energy_drift_j < 2.5


def test_failed_tracking_refines_only_actuated_joints(
    inputs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    short = {name: values[:3] for name, values in inputs["reference"].items()}
    prefix = inputs.copy()
    prefix["reference"] = short
    baseline = ladder.run_native_ladder(**prefix)
    threshold = baseline.rung_history[0].tracking_rms_rad * 1.3
    monkeypatch.setattr(ladder, "_WINDOW", 2)
    native_step = mj.mj_step
    commands = []

    def step(m: Any, d: Any) -> None:
        assert m.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST
        assert m.nv == 49 and m.nu == 35
        assert not d.qfrc_applied.any()
        commands.append(d.ctrl.copy())
        native_step(m, d)
        assert np.max(np.abs(d.actuator_force)) <= 70

    monkeypatch.setattr(mj, "mj_step", step)
    gates = PassGates(max_tracking_rms_rad=threshold)
    result = ladder.run_native_ladder(**inputs, gates=gates)
    assert isinstance(result, LadderReceipt)
    assert result.final_status == "FAIL" and verify_receipt(
        result, expected_gates=gates
    )
    first, pd, cem = result.rung_history
    assert first.root_assist_n == pd.root_assist_n == cem.root_assist_n == 0
    assert first.tau_fb_rms_nm == 0 < pd.tau_fb_rms_nm
    assert cem.tau_fb_rms_nm > 0
    # The passing prefix is identical in all feedback replays.
    assert len({tuple(ctrl) for ctrl in commands[5::5]}) == 1
    assert len({tuple(ctrl) for ctrl in commands[7::5]}) > 3


@pytest.mark.parametrize("bad", [True, -1, 6, float("inf"), 10**400])
def test_impact_must_be_a_frame(inputs: dict[str, Any], bad: Any) -> None:
    inputs["impact_index"] = bad
    with pytest.raises(LadderValidationError):
        ladder.run_native_ladder(**inputs)


@pytest.mark.parametrize("bad", [True, np.nan, np.inf, 10**400, None])
def test_invalid_channels(inputs: dict[str, Any], bad: Any) -> None:
    ref = inputs["reference"]
    ref["TranslationInputX"] = np.full(6, bad) if bad is not None else ref
    with pytest.raises(LadderValidationError):
        ladder.run_native_ladder(**inputs)


@pytest.mark.parametrize("rung", [1, 2])
def test_timeout_preserves_only_completed_history(
    inputs: dict[str, Any], monkeypatch: pytest.MonkeyPatch, rung: int
) -> None:
    count = 0
    original = mj.mj_step

    def advance(m: Any, d: Any) -> None:
        nonlocal count
        original(m, d)
        count += 1

    monkeypatch.setattr(mj, "mj_step", advance)
    monkeypatch.setattr(
        ladder, "process_time", lambda: 601.0 if count > rung * 5 else 0.0
    )
    result = ladder.run_native_ladder(**inputs, gates=PassGates(max_tracking_rms_rad=0))
    assert isinstance(result, ladder.BudgetFailure)
    assert result.final_status == "FAIL" and result.timed_out_rung == RUNG_ORDER[rung]
    assert len(result.rung_history) == rung and count == rung * 5 + 1


def test_spatial_pelvis_force_is_forbidden(
    inputs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = mj.mj_step

    def assist(m: Any, d: Any) -> None:
        d.xfrc_applied[m.joint("TranslationInputX").bodyid[0], 0] = 1
        original(m, d)

    monkeypatch.setattr(mj, "mj_step", assist)
    with pytest.raises(LadderValidationError, match="assistance"):
        ladder.run_native_ladder(**inputs)
