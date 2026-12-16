"""Kinetic-match HUD provenance and the headless Model Explorer controller (#15685).

K4: every kinetic-match HUD states its replay mode and shaft source, and
discloses the ADR-0054 grip null space. K6: the Model Explorer reaches the
kinetic match through one headless controller over the shared capability.
No mocks: the controller's run path is checked through the real capability
contract, its view model through a real-shaped response.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_matching import kinetic_match
from src.shared.python.motion_matching.kinetic_hud_provenance import (
    BILATERAL_NOTE,
    REPLAY_MODES,
    SHAFT_SOURCES,
    SINGLE_ANCHOR_NOTE,
    KineticForceSplit,
    KineticHudContractError,
    build_kinetic_hud_provenance,
    verify_ztcf_zvcf_hud_closure,
)
from src.sim_run.kinetic_match_capability import RESPONSE_FIELDS
from src.tools.model_explorer.kinetic_match_controller import (
    KineticMatchExplorerController,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

REPO_ROOT = Path(__file__).resolve().parents[3]
_SPLIT_FIELDS = ("ztcf_force_n", "zvcf_force_n", "total_force_n", "scale_m_per_n")


def _hud(**overrides: object):
    kwargs: dict[str, object] = {
        "replay_mode": "feedback_tracked_dynamics",
        "shaft_source": "response",
        "bilateral_grip": True,
        "regularisation_grip": np.float64(1.0),
        "peak_root_residual_n": np.float64(18.4),
        "peak_grip_force_n": np.float64(640.0),
        "ztcf_force_n": np.array([12.0, -35.0, 95.0]),
        "zvcf_force_n": np.array([48.0, -110.0, 214.0]),
        "total_force_n": np.array([60.0, -145.0, 309.0]),
    }
    kwargs.update(overrides)
    split = {name: kwargs.pop(name) for name in _SPLIT_FIELDS if name in kwargs}
    kwargs["force_split"] = KineticForceSplit(**split)  # type: ignore[arg-type]
    return build_kinetic_hud_provenance(**kwargs)  # type: ignore[arg-type]


def test_hud_stamps_replay_mode_shaft_source_and_adr0054_note() -> None:
    hud = _hud()
    assert hud.always_visible is True
    assert hud.replay_mode == "feedback_tracked_dynamics"
    assert "ADR-0054" in hud.null_space_note
    assert "6-DoF" in hud.null_space_note
    assert hud.null_space_note == BILATERAL_NOTE
    assert "Replay Mode: feedback_tracked_dynamics" in hud.lines
    assert "Shaft Source: response" in hud.lines
    assert hud.null_space_note in hud.lines
    assert hud.closure is not None
    assert hud.closure.algebraic_residual_inf <= 1e-9


def test_single_hand_anchor_reports_inactive_null_space() -> None:
    hud = _hud(bilateral_grip=False)
    assert hud.null_space_note == SINGLE_ANCHOR_NOTE
    assert SINGLE_ANCHOR_NOTE in hud.lines


def test_hud_without_force_split_has_no_closure_line() -> None:
    hud = _hud(
        replay_mode="inverse_dynamics",
        ztcf_force_n=None,
        zvcf_force_n=None,
        total_force_n=None,
        peak_root_residual_n=None,
        peak_grip_force_n=None,
    )
    assert hud.closure is None
    assert "Replay Mode: inverse_dynamics" in hud.lines
    assert hud.as_dict()["lines"] == list(hud.lines)


def test_ztcf_plus_zvcf_closes_tip_to_tail_under_glyph_bound() -> None:
    closure = verify_ztcf_zvcf_hud_closure(
        ztcf_wrench_si=np.array([10.0, -20.0, 80.0, 1.5, -2.0, 0.5]),
        zvcf_wrench_si=np.array([30.0, -90.0, 229.0, 4.5, -8.0, 1.5]),
        total_wrench_si=np.array([40.0, -110.0, 309.0, 6.0, -10.0, 2.0]),
        scale_m_per_n=np.float64(0.02),
    )
    assert closure.algebraic_residual_inf <= 1e-9
    assert closure.tip_to_tail_closure_m <= 1e-9
    assert closure.effective_max_glyph_m <= 3.0 + 1e-12
    assert closure.effective_scale_m_per_n < 0.02


@pytest.mark.parametrize(
    "overrides",
    [
        {"regularisation_grip": True},
        {"regularisation_grip": np.bool_(True)},
        {"regularisation_grip": -1.0},
        {"peak_grip_force_n": float("nan")},
        {"peak_root_residual_n": float("inf")},
        {"ztcf_force_n": np.array([True, False, True])},
        {"replay_mode": "kinematic_replay"},
        {"shaft_source": "measured"},
        {"bilateral_grip": 1},
        {"total_force_n": None},
        {"ztcf_force_n": np.array([1.0, 2.0])},
    ],
)
def test_hud_rejects_contract_violations(overrides: dict[str, object]) -> None:
    with pytest.raises(KineticHudContractError):
        _hud(**overrides)


def test_closure_rejects_mismatched_split_and_bad_scale() -> None:
    unit = np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(KineticHudContractError, match="drift \\+ control"):
        verify_ztcf_zvcf_hud_closure(
            ztcf_wrench_si=unit,
            zvcf_wrench_si=unit,
            total_wrench_si=np.array([25.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            scale_m_per_n=np.float64(0.005),
        )
    with pytest.raises(KineticHudContractError):
        verify_ztcf_zvcf_hud_closure(
            ztcf_wrench_si=unit,
            zvcf_wrench_si=unit,
            total_wrench_si=2.0 * unit,
            scale_m_per_n=np.float64(0.0),
        )


def _tracked_response() -> dict[str, object]:
    receipt = {
        "method": "feedback_tracked_dynamics",
        "replay_mode": "feedback_tracked_dynamics",
        "settings": {"shaft_source": "reference", "regularisation_grip": 1.0},
        "peaks": {"effort_n_m": 210.0},
        "verdict": "plausible",
        "reasons": [],
    }
    response: dict[str, object] = dict.fromkeys(RESPONSE_FIELDS)
    response.update(
        method=receipt["method"],
        verdict="plausible",
        reasons=[],
        peaks=receipt["peaks"],
        receipt=receipt,
    )
    return response


def test_controller_keeps_response_fields_and_attaches_hud() -> None:
    controller = KineticMatchExplorerController()
    assert controller.response_fields == RESPONSE_FIELDS
    view = controller.view_model(_tracked_response())
    assert tuple(view)[: len(RESPONSE_FIELDS)] == RESPONSE_FIELDS
    lines = view["hud"]["lines"]
    assert "Replay Mode: feedback_tracked_dynamics" in lines
    assert "Shaft Source: reference" in lines
    assert BILATERAL_NOTE in lines


def test_controller_inverse_dynamics_receipt_reads_as_inverse_dynamics() -> None:
    response = _tracked_response()
    receipt = dict(response["receipt"])  # type: ignore[call-overload]
    receipt.pop("replay_mode")
    receipt["method"] = "inverse_dynamics_allocation"
    receipt["peaks"] = {"grip_force_n": 640.0, "root_residual_n": 18.4}
    response["receipt"] = receipt
    view = KineticMatchExplorerController().view_model(response)
    assert "Replay Mode: inverse_dynamics" in view["hud"]["lines"]
    assert "Peak Grip Force: 640.0 N" in view["hud"]["lines"]


def test_controller_execute_goes_through_capability_contract() -> None:
    with pytest.raises(ValueError, match="needs 'out'"):
        KineticMatchExplorerController().execute({"bundle": "b.npz"})


def test_controller_import_stays_headless() -> None:
    code = (
        "import sys; import src.tools.model_explorer.kinetic_match_controller; "
        "print('PyQt6' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "False"


def test_feature_parity_registers_kinetic_match() -> None:
    parity = json.loads(
        (REPO_ROOT / "src" / "config" / "feature_parity.json").read_text("utf-8")
    )
    entries = parity.get("features", parity)
    assert "motion_matching.kinetic_match" in entries


def test_hud_vocabulary_matches_the_kinetic_match() -> None:
    assert REPLAY_MODES == (
        kinetic_match.REPLAY_MODE,
        kinetic_match.TRACKED_REPLAY_MODE,
    )
    assert set(SHAFT_SOURCES) == set(kinetic_match.SHAFT_SOURCES)
