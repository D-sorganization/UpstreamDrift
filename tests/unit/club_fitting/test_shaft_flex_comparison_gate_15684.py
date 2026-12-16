"""F2/F5 rigid-vs-flexible comparison and disclosure envelope gate (#15684 Slice 5).

F2: the canonical Stiff chain delivery is compared against an explicit, logged
``ballpark_rigid`` fallback, never a silent one. F5: an open-loop flex sweep
passes only with zero grip deviation and all three modeling-limit disclosures.
Offline, no mocks.
"""

from __future__ import annotations

import ast
import dataclasses
import logging
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.shared.python.club_fitting.shaft_flex_comparison_gate import (
    LOGGER_NAME,
    REQUIRED_DISCLOSURE_FLAGS,
    DeliveryMetrics,
    SweepDisclosureEnvelope,
    compare_chain_vs_rigid_delivery,
    verify_flex_sweep_disclosure_envelope,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_MODULE = REPO_ROOT / "src/shared/python/club_fitting/shaft_flex_comparison_gate.py"


def _chain() -> DeliveryMetrics:
    return DeliveryMetrics(
        head_speed_mps=np.float64(49.2),
        dynamic_loft_rad=np.float64(0.2443),
        launch_rad=np.float64(0.2094),
        spin_rpm=np.float64(2450.0),
        carry_m=np.float64(242.5),
        tracking_rmse_m=np.float64(0.0085),
        shaft_mode="chain",
        flex_rating="Stiff",
        ei_profile_provenance="default_not_measured",
        fallback_logged=False,
        fallback_reason="",
    )


def _rigid(
    *, logged: bool = True, reason: str = "F2_rigid_baseline"
) -> DeliveryMetrics:
    return DeliveryMetrics(
        head_speed_mps=np.float64(48.1),
        dynamic_loft_rad=np.float64(0.2182),
        launch_rad=np.float64(0.1920),
        spin_rpm=np.float64(2310.0),
        carry_m=np.float64(236.0),
        tracking_rmse_m=np.float64(0.0079),
        shaft_mode="ballpark_rigid",
        flex_rating="Stiff",
        ei_profile_provenance="default_not_measured",
        fallback_logged=logged,
        fallback_reason=reason,
    )


def _envelope(**changes: object) -> SweepDisclosureEnvelope:
    base = SweepDisclosureEnvelope(
        club_id="driver",
        ei_profile_provenance="default_not_measured",
        max_grip_deviation_m=np.float64(0.0),
        disclosure_flags=frozenset(REQUIRED_DISCLOSURE_FLAGS),
        disclosure_texts={
            "prescribed_hands_no_adaptation": "Hands replay one track; no adaptation.",
            "rigid_fit_absorbed_bend": "Capture bend was absorbed by the rigid fit.",
            "default_not_measured_ei": "EI is a default profile, not bench data.",
        },
        point_count=9,
    )
    return dataclasses.replace(base, **changes)  # type: ignore[arg-type]


def test_f2_signed_deltas_and_structured_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """AC-01/AC-02: chain - rigid float64 deltas and one fallback WARNING."""
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        report = compare_chain_vs_rigid_delivery("driver", _chain(), _rigid())

    assert report.coordinate_frame == "z_up_rh"
    assert report.rigid_fallback_logged is True
    assert report.rigid_fallback_reason == "F2_rigid_baseline"
    expected = {
        "delta_head_speed_mps": 49.2 - 48.1,
        "delta_dynamic_loft_rad": 0.2443 - 0.2182,
        "delta_launch_rad": 0.2094 - 0.1920,
        "delta_spin_rpm": 140.0,
        "delta_carry_m": 6.5,
        "delta_tracking_rmse_m": 0.0085 - 0.0079,
    }
    for name, value in expected.items():
        delta = getattr(report, name)
        assert isinstance(delta, np.float64), name
        assert delta == np.float64(value), name
    records = [r for r in caplog.records if r.name == LOGGER_NAME]
    assert len(records) == 1
    assert records[0].levelno == logging.WARNING
    assert "ballpark_rigid" in records[0].getMessage()
    assert "F2_rigid_baseline" in records[0].getMessage()


@pytest.mark.parametrize(
    ("logged", "reason"), [(False, "F2_rigid_baseline"), (True, "   ")]
)
def test_f2_rejects_silent_or_unreasoned_rigid(logged: bool, reason: str) -> None:
    """AC-02: a silent or unreasoned ballpark_rigid fallback fails loudly."""
    with pytest.raises(ValueError, match="ballpark_rigid"):
        compare_chain_vs_rigid_delivery(
            "driver", _chain(), _rigid(logged=logged, reason=reason)
        )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("fallback_logged", True, "chain"),
        ("flex_rating", "Regular", "Stiff"),
        ("shaft_mode", "ballpark_rigid", "shaft_mode"),
        ("coordinate_frame", "y_up", "z_up_rh"),
        ("ei_profile_provenance", "measured_bench_ei_v1", "default_not_measured"),
    ],
)
def test_f2_rejects_non_canonical_chain(field: str, value: object, match: str) -> None:
    """AC-02/AC-04: the chain side must be the canonical Stiff chain."""
    bad = dataclasses.replace(_chain(), **{field: value})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=match):
        compare_chain_vs_rigid_delivery("driver", bad, _rigid())


@pytest.mark.parametrize(
    "bad_speed", [True, None, "49", float("nan"), float("inf"), 0.0, -5.0]
)
def test_pre_coercion_rejects_bad_head_speed(bad_speed: object) -> None:
    """AC-04: bool/None/str/NaN/Inf/non-positive speed rejected, unit in message."""
    bad = dataclasses.replace(_chain(), head_speed_mps=bad_speed)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"m/s"):
        compare_chain_vs_rigid_delivery("driver", bad, _rigid())


@pytest.mark.parametrize(
    ("field", "unit"),
    [("spin_rpm", "rpm"), ("carry_m", "m"), ("tracking_rmse_m", "m")],
)
def test_negative_non_negative_metrics_rejected(field: str, unit: str) -> None:
    """AC-04: spin, carry and tracking RMSE must be >= 0 with units named."""
    bad = dataclasses.replace(_rigid(), **{field: np.float64(-1.0)})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=rf"{field} \({unit}\)"):
        compare_chain_vs_rigid_delivery("driver", _chain(), bad)


def test_blank_club_id_rejected() -> None:
    """AC-04: club_id must be a non-empty string."""
    with pytest.raises(ValueError, match="club_id"):
        compare_chain_vs_rigid_delivery("  ", _chain(), _rigid())


def test_f5_envelope_passes_with_all_disclosures_and_zero_grip_drift() -> None:
    """AC-03: the valid envelope passes and echoes the verified flags."""
    verdict = verify_flex_sweep_disclosure_envelope(_envelope())
    assert verdict.passed is True
    assert verdict.verified_flags == REQUIRED_DISCLOSURE_FLAGS
    assert verdict.max_grip_deviation_m == np.float64(0.0)
    assert verdict.point_count == 9


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        (
            {"disclosure_flags": frozenset({"prescribed_hands_no_adaptation"})},
            "disclosure",
        ),
        (
            {
                "disclosure_texts": dict.fromkeys(
                    ("prescribed_hands_no_adaptation",), "x"
                )
            },
            "disclosure text",
        ),
        ({"max_grip_deviation_m": np.float64(1e-6)}, r"max_grip_deviation_m.*m"),
        ({"max_grip_deviation_m": float("nan")}, r"max_grip_deviation_m \(m\)"),
        ({"ei_profile_provenance": "measured_bench_ei_v1"}, "default_not_measured"),
        ({"point_count": 0}, "point_count"),
        ({"point_count": True}, "point_count"),
        ({"coordinate_frame": "y_up"}, "z_up_rh"),
    ],
)
def test_f5_envelope_rejections(changes: dict[str, object], match: str) -> None:
    """AC-03: missing disclosure, blank text, grip drift or bad provenance fail."""
    with pytest.raises(ValueError, match=match):
        verify_flex_sweep_disclosure_envelope(_envelope(**changes))


def test_contracts_stay_active_under_python_optimize() -> None:
    """AC-05: the gate still rejects a silent fallback under ``python -O``."""
    code = (
        "import dataclasses\n"
        "from tests.unit.club_fitting.test_shaft_flex_comparison_gate_15684 import "
        "_chain, _rigid\n"
        "from src.shared.python.club_fitting.shaft_flex_comparison_gate import "
        "compare_chain_vs_rigid_delivery\n"
        "try:\n"
        "    compare_chain_vs_rigid_delivery('driver', _chain(), _rigid(logged=False))\n"
        "except ValueError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(3)\n"
    )
    result = subprocess.run(  # noqa: S603 - fixed interpreter and inline code
        [sys.executable, "-O", "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=50,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_source_hygiene_no_bare_assert_print_or_pyqt6() -> None:
    """AC-05: no bare assert, print() or PyQt6 import in the module."""
    tree = ast.parse(SRC_MODULE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert), "bare assert is stripped by -O"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print", "print() forbidden in src/"
        if isinstance(node, ast.Import):
            assert all("PyQt6" not in a.name for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert "PyQt6" not in (node.module or "")
