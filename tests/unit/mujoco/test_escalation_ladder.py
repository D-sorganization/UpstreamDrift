"""Offline failing-first tests for the MuJoCo WP4 4-rung escalation ladder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python.escalation_ladder import (
    PLANT_DOF,
    RUNG_ORDER,
    ConfigCycleError,
    CorruptC3DInputError,
    LadderConfig,
    LadderValidationError,
    PassGates,
    RungOutcome,
    UnsupportedRungError,
    main,
    run_escalation_ladder,
    validate_config_tree,
    verify_receipt,
)

pytestmark = pytest.mark.unit


def _sample(n: int = 10) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 0.09, n, dtype=np.float64)
    return t, np.zeros((n, PLANT_DOF), dtype=np.float64)


def _out(
    rung: str,
    status: str,
    *,
    rms: float = 0.01,
    assist: float = 0.0,
    win: tuple[tuple[int, int], ...] = (),
) -> RungOutcome:
    return RungOutcome(
        rung, status, rms, 0.2, 5.0, assist, 0.5, win, f"{rung}:{status}"
    )


def test_rung_order_enforced_and_stops_on_first_pass() -> None:
    calls: list[str] = []
    t, q = _sample()
    cfg = LadderConfig(seed=42, mode="showcase", c3d_path=None)

    def r1(*_a: Any, **_k: Any) -> RungOutcome:
        calls.append("rung1_id_ff")
        return _out("rung1_id_ff", "ESCALATE", rms=0.12, win=((2, 6),))

    def r2(*_a: Any, **_k: Any) -> RungOutcome:
        calls.append("rung2_implicitfast_pd")
        return _out("rung2_implicitfast_pd", "PASS", rms=0.02)

    def r3(*_a: Any, **_k: Any) -> RungOutcome:
        calls.append("rung3_windowed_cem")
        return _out("rung3_windowed_cem", "PASS")

    runners = {"rung1_id_ff": r1, "rung2_implicitfast_pd": r2, "rung3_windowed_cem": r3}
    receipt = run_escalation_ladder(cfg, t, q, rung_runners=runners)
    assert calls == ["rung1_id_ff", "rung2_implicitfast_pd"]
    assert (
        receipt.final_status == "PASS"
        and receipt.winning_rung == "rung2_implicitfast_pd"
    )
    assert receipt.root_assist_used is False and verify_receipt(receipt) is True
    assert tuple(r.rung_id for r in receipt.rung_history) == RUNG_ORDER[:2]


def test_rung4_terminal_fail_without_root_assist_fallback() -> None:
    t, q = _sample()
    cfg = LadderConfig(seed=7, mode="showcase", c3d_path=None)
    fail = {
        r: (lambda *_a, _r=r, **_k: _out(_r, "ESCALATE", rms=0.2, win=((1, 4),)))
        for r in RUNG_ORDER[:3]
    }
    receipt = run_escalation_ladder(cfg, t, q, rung_runners=fail)
    assert receipt.final_status == "FAIL" and receipt.winning_rung is None
    assert receipt.root_assist_used is False and verify_receipt(receipt) is True
    assert tuple(r.rung_id for r in receipt.rung_history) == RUNG_ORDER
    assert receipt.rung_history[-1].status == "FAIL"
    bad = {"rung1_id_ff": lambda *_a, **_k: _out("rung1_id_ff", "PASS", assist=1.5)}
    with pytest.raises(LadderValidationError):
        run_escalation_ladder(cfg, t, q, rung_runners=bad)


def test_forged_pass_and_forged_receipt_rejected() -> None:
    t, q = _sample()
    cfg = LadderConfig(seed=9, mode="showcase", c3d_path=None)
    runners = {
        "rung1_id_ff": lambda *_a, **_k: _out("rung1_id_ff", "PASS", rms=0.5),
        "rung2_implicitfast_pd": lambda *_a, **_k: _out(
            "rung2_implicitfast_pd", "PASS"
        ),
    }
    receipt = run_escalation_ladder(cfg, t, q, rung_runners=runners)
    assert receipt.rung_history[0].status == "ESCALATE"
    assert receipt.winning_rung == "rung2_implicitfast_pd"
    forged = receipt.to_dict()
    forged["rung_history"][0]["status"] = "PASS"
    with pytest.raises(LadderValidationError):
        verify_receipt(forged)


def test_unsupported_rung_identifier_refused() -> None:
    t, q = _sample()
    cfg = LadderConfig(seed=1, mode="showcase", c3d_path=None)
    bad = {"rung9_unknown": lambda *_a, **_k: _out("rung9_unknown", "PASS")}
    with pytest.raises(UnsupportedRungError):
        run_escalation_ladder(cfg, t, q, rung_runners=bad)


def test_cli_exit_code_parity_and_atomic_json_write(tmp_path: Path) -> None:
    p_out = tmp_path / "pass.json"
    ok = {"rung1_id_ff": lambda *_a, **_k: _out("rung1_id_ff", "PASS")}
    p_args = ["--mode", "showcase", "--seed", "11", "--output-json", str(p_out)]
    assert main([*p_args, "--cpu-budget-s", "300"], rung_runners=ok) == 0
    assert p_out.exists() and list(tmp_path.glob("*.tmp.*")) == []
    data = json.loads(p_out.read_text(encoding="utf-8"))
    assert data["final_status"] == "PASS" and data["seed"] == 11
    assert data["root_assist_used"] is False and verify_receipt(data) is True

    f_out = tmp_path / "fail.json"
    fail = {
        r: (lambda *_a, _r=r, **_k: _out(_r, "ESCALATE", rms=0.2, win=((0, 3),)))
        for r in RUNG_ORDER[:3]
    }
    f_args = ["--mode", "showcase", "--seed", "11", "--output-json", str(f_out)]
    assert main(f_args, rung_runners=fail) == 1
    assert json.loads(f_out.read_text(encoding="utf-8"))["final_status"] == "FAIL"

    b_out = tmp_path / "bad.json"
    assert main(["--mode", "c3d", "--seed", "11", "--output-json", str(b_out)]) == 2
    assert not b_out.exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": True},
        {"rung2_budget_s": False},
        {"rung2_budget_s": 121.0},
        {"rung2_budget_s": float("nan")},
        {"rung3_budget_s": float("inf")},
        {"rung3_budget_s": 601.0},
        {"torque_cap_nm": 10**400},
        {"torque_cap_nm": np.bool_(True)},
        {"gates": PassGates(max_tracking_rms_rad=float("nan"))},
    ],
)
def test_non_finite_bool_and_overflow_refused(kwargs: dict[str, Any]) -> None:
    t, q = _sample()
    base: dict[str, Any] = {"seed": 3, "mode": "showcase", "c3d_path": None, **kwargs}
    with pytest.raises(LadderValidationError):
        run_escalation_ladder(LadderConfig(**base), t, q)


def test_cyclic_config_corrupt_c3d_and_non_monotonic_timestamps(tmp_path: Path) -> None:
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    with pytest.raises(ConfigCycleError):
        validate_config_tree(cyclic)
    corrupt = tmp_path / "bad.c3d"
    corrupt.write_bytes(b"\x00\x00not-a-c3d")
    t, q = _sample()
    with pytest.raises(CorruptC3DInputError):
        run_escalation_ladder(LadderConfig(seed=0, mode="c3d", c3d_path=corrupt), t, q)
    dup_t = np.array([0.0, 0.01, 0.01, 0.02], dtype=np.float64)
    q4 = np.zeros((4, PLANT_DOF), dtype=np.float64)
    with pytest.raises(LadderValidationError):
        run_escalation_ladder(LadderConfig(seed=0, mode="showcase"), dup_t, q4)


def _pass_receipt_dict() -> dict[str, Any]:
    t, q = _sample()
    cfg = LadderConfig(seed=9, mode="showcase")
    runners = {
        "rung1_id_ff": lambda *_a, **_k: _out(
            "rung1_id_ff", "ESCALATE", rms=0.12, win=((2, 6),)
        ),
        "rung2_implicitfast_pd": lambda *_a, **_k: _out(
            "rung2_implicitfast_pd", "PASS"
        ),
    }
    return run_escalation_ladder(cfg, t, q, rung_runners=runners).to_dict()


def test_forged_gates_and_snapshot_binding_rejected() -> None:
    forged = _pass_receipt_dict()
    forged["config_snapshot"]["gates"]["max_tracking_rms_rad"] = 999.0
    forged["rung_history"][-1]["tracking_rms_rad"] = 500.0
    with pytest.raises(LadderValidationError):
        verify_receipt(forged)

    forged = _pass_receipt_dict()
    forged["config_snapshot"]["seed"] = 12345
    with pytest.raises(LadderValidationError):
        verify_receipt(forged)

    forged = _pass_receipt_dict()
    forged["config_snapshot"]["mode"] = "c3d"
    with pytest.raises(LadderValidationError):
        verify_receipt(forged)

    forged = _pass_receipt_dict()
    forged["config_snapshot"]["rung2_budget_s"] = 0.001
    with pytest.raises(LadderValidationError):
        verify_receipt(forged)


def test_forged_nonterminal_and_malformed_receipt_rejected() -> None:
    forged = _pass_receipt_dict()
    forged["rung_history"][0]["tracking_rms_rad"] = 0.001
    with pytest.raises(LadderValidationError):
        verify_receipt(forged)

    forged = _pass_receipt_dict()
    forged["rung_history"][0]["failing_windows"] = []
    with pytest.raises(LadderValidationError):
        verify_receipt(forged)

    for mutate in (
        lambda d: d["rung_history"].__setitem__(0, 42),
        lambda d: d["rung_history"][0].update(extra=1),
        lambda d: d["config_snapshot"]["gates"].update(extra=1.0),
    ):
        forged = _pass_receipt_dict()
        mutate(forged)
        with pytest.raises(LadderValidationError):
            verify_receipt(forged)


def test_complex_trajectory_rejected() -> None:
    t, _q = _sample()
    q_complex: np.ndarray = np.zeros((10, PLANT_DOF), dtype=np.complex128)
    with pytest.raises(LadderValidationError):
        run_escalation_ladder(LadderConfig(seed=0, mode="showcase"), t, q_complex)


def test_caller_inputs_immutable_and_default_runners() -> None:
    t, q = _sample()
    t0, q0 = t.copy(), q.copy()
    receipt = run_escalation_ladder(LadderConfig(seed=5, mode="showcase"), t, q)
    assert receipt.final_status == "PASS" and receipt.root_assist_used is False
    assert np.array_equal(t, t0) and np.array_equal(q, q0)
