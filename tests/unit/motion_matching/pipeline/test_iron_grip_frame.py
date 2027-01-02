"""Selected iron frame contracts and replay receipt checks (#13757)."""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.execution.hand_anatomy_zero import (
    zero_wrists_on_hand_anatomy,
)
from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
    apply_skinned_hand_wrists,
    wrist_joints_in_club_m,
)
from src.shared.python.motion_matching.pipeline.address_club import seated_iron_spec
from src.shared.python.motion_matching.pipeline.lane import wrist_bounds
from src.shared.python.motion_matching.pipeline.receipt_provenance import (
    ProvenanceChainInputs,
    validate_receipt_provenance_chain,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[4] / "docs/development/full_body_models"
BASE = ROOT / "full_body_spec_anthro_iron7.json"


def _check_frame(model: dict[str, Any]) -> None:
    wrists = wrist_joints_in_club_m(model)
    targets = wrist_joints_in_club_m(apply_skinned_hand_wrists(model))
    for side in wrists:
        np.testing.assert_allclose(wrists[side], targets[side], rtol=0, atol=1e-12)
    assert zero_wrists_on_hand_anatomy(model)["joints"] == model["joints"]


def test_hand_bases_at_distal_forearms() -> None:
    source = json.loads(BASE.read_text(encoding="utf-8"))
    model = seated_iron_spec(source)
    _check_frame(model)
    assert (
        model["subject"]["grip_rotation_deg"] == source["subject"]["grip_rotation_deg"]
    )
    config = model["subject"]["grip_config"]
    assert (
        config["lead"]
        == config["trail"]
        == {"alpha_deg": 15, "psi_deg": 40, "gamma_deg": 0}
    )
    assert seated_iron_spec(model) == model
    assert source == json.loads(BASE.read_text(encoding="utf-8"))


def test_capture_fitted_iron_keeps_its_frame() -> None:
    model = json.loads(BASE.read_text(encoding="utf-8"))
    model["subject"]["grip_rotation_deg"]["R"][0] += 10
    assert seated_iron_spec(model) is model


@pytest.mark.parametrize("stage", ["calibrated", "replay"])
def test_address_wrist_bounds(stage: str) -> None:
    """Check a completed local run without publishing capture coordinates."""
    folder = os.environ.get("UD_IRON_GRIP_RUN")
    if not folder:
        pytest.skip("set UD_IRON_GRIP_RUN to the completed iron pipeline output")
    run = Path(folder)
    receipt = json.loads((run / "receipt.json").read_text(encoding="utf-8"))
    scaled = run / "full_body_spec_hipcal_scaled.json"
    validate_receipt_provenance_chain(
        ProvenanceChainInputs(
            receipt=receipt,
            base_spec_path=BASE,
            final_spec_path=scaled,
            hipcal_spec_path=run / "full_body_spec_hipcal.json",
        )
    )
    _check_frame(json.loads(scaled.read_text(encoding="utf-8")))
    assert receipt["address"]["wrist_within_bounds"][stage] == dict.fromkeys(
        wrist_bounds(), True
    )


def test_wrist_stop_redistributes_weld_correction() -> None:
    """A saturated wrist must not discard the free arm's closure correction."""
    from src.shared.python.motion_matching.full_body_ik import (
        SolvePoseOptions,
        _run_lm_loop,
    )

    jac = np.array([[10.0, 10.0], [1.0, 0.0]])
    target = np.array([-1.0, -0.2])
    q, _, _ = _run_lm_loop(
        lambda x: (jac @ x - target, jac),
        np.zeros(2),
        np.ones(2, dtype=bool),
        np.array([0.0, -1.0]),
        np.ones(2),
        SolvePoseOptions(iterations=3, redistribute_bounds=True),
    )
    assert q[0] == 0.0
    assert abs(q.sum() + 0.1) < 1e-5


def test_iron_run_tracking_and_closure() -> None:
    folder = os.environ.get("UD_IRON_GRIP_RUN")
    if not folder:
        pytest.skip("set UD_IRON_GRIP_RUN to the completed iron pipeline output")
    receipt = json.loads((Path(folder) / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["ik"]["closure_error_max_m"] <= 0.005
    assert receipt["ik"]["reference"]["closure_error_max_m"] <= 0.005
    assert receipt["dynamics"]["marker_rms_m"] <= 0.095
    assert receipt["dynamics"]["controller"]["omega_rad_s"] == 20.0
    for correction in (receipt["dynamics"]["zmp_filter"] or {}).get("passes", []):
        assert correction["closure_error_max_m"] <= 0.005


def test_seated_iron_solver_scope() -> None:
    from src.shared.python.motion_matching.pipeline.dynamics import (
        TrackerGains,
        _replay_gains,
    )
    from src.shared.python.motion_matching.pipeline.lane import (
        Lane,
        trajectory_weld_options,
    )

    lane = Lane.__new__(Lane)
    assert trajectory_weld_options(lane) == {}
    assert _replay_gains(lane, "kkt") == TrackerGains()
    lane.seated_iron = True
    assert trajectory_weld_options(lane)["redistribute_bounds"]
    assert _replay_gains(lane, "kkt").omega_rad_s == 20.0
    assert _replay_gains(lane, "mj-inverse") == TrackerGains()
