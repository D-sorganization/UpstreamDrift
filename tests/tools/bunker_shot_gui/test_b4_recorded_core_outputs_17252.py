"""Recorded headless core outputs for BunkerShot3D WorkbenchModel (#17252 B4).

Drives ``src.tools.bunker_shot_gui.model.WorkbenchModel.run_shot`` with the real
headless ``bunkershot3d`` F0 solver (zero PyQt6 imports) and compares the compact
deterministic outputs against ``fixtures/recorded_core_outputs_b4.json``.

The tests never write the fixture. After an intended physics/core change,
regenerate and review the diff from the repository root::

    python3 -m tests.tools.bunker_shot_gui.test_b4_recorded_core_outputs_17252 --regenerate
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from bunkershot3d.sand import PlayingCondition
from src.shared.python.physics.rust_kernel import is_rust_available
from src.tools.bunker_shot_gui.design import (
    SandCondition,
    SolverSetup,
    SwingSetup,
    WedgeDesign,
)
from src.tools.bunker_shot_gui.model import WorkbenchModel

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

FIXTURE = Path(__file__).with_name("fixtures") / "recorded_core_outputs_b4.json"
REPO_ROOT = Path(__file__).resolve().parents[3]
COARSE = SolverSetup(
    n_profile_points=12, n_stations=5, playability_points=2, target_carry_m=12.0
)
NUMERIC_KEYS = (
    "peak_force_n",
    "impulse_n_s",
    "entry_speed_mps",
    "exit_speed_mps",
    "max_depth_m",
    "contact_duration_s",
    "peak_inertial_fraction",
    "carry_m",
)
SCENARIOS: dict[str, tuple[WedgeDesign, SandCondition, SwingSetup]] = {
    "default_firm": (
        WedgeDesign(name="std_58_m"),
        SandCondition(preset=PlayingCondition.FIRM),
        SwingSetup(),
    ),
    "fluffy_high_bounce": (
        WedgeDesign(name="high_bounce", loft_deg=56.0, marketed_bounce_deg=14.0),
        SandCondition(preset=PlayingCondition.FLUFFY),
        SwingSetup(clubhead_speed_mps=22.0, attack_angle_deg=-8.0, face_open_deg=6.0),
    ),
}


def _r(value: float | None) -> float | None:
    return None if value is None else round(float(value), 6)


def _record_all() -> dict[str, Any]:
    model = WorkbenchModel(COARSE)
    recorded: dict[str, Any] = {}
    for name, (design, sand, swing) in SCENARIOS.items():
        out = model.run_shot(design.geometry(), sand.sand_state(), swing)
        recorded[name] = {
            "verdict_status": out.verdict.status.value,
            "caveat_count": len(out.verdict.caveats),
            "clamped_area_fraction": _r(out.verdict.clamped_area_fraction),
            "fidelity_tier": out.fidelity_tier.value,
            "refused": out.refused,
            "delivered": {
                "effective_loft_deg": _r(out.delivered.effective_loft_deg),
                "effective_bounce_deg": _r(out.delivered.effective_bounce.angle_deg),
                "aim_offset_deg": _r(out.delivered.aim_offset_deg),
                "presentation_bounce_deg": _r(out.delivered.presentation_bounce_deg),
            },
            "metrics": {k: _r(getattr(out, k)) for k in NUMERIC_KEYS},
            "unavailable": list(out.unavailable),
        }
    return recorded


def _assert_matches(actual: Any, expected: Any, path: str = "root") -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected), path
        for key in expected:
            _assert_matches(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            _assert_matches(a, e, f"{path}[{i}]")
    elif isinstance(expected, float) and not isinstance(expected, bool):
        assert actual == pytest.approx(expected, rel=1e-4, abs=1e-5), path
    else:
        assert actual == expected, path


_CARRY_UNAVAILABLE_PREFIX = "carry: upstream_physics Rust kernel not available"


def _assert_matches_for_runtime(
    actual: dict[str, Any],
    expected: dict[str, Any],
    *,
    rust_available: bool,
) -> None:
    """Compare recorded outputs, accounting for absent ``upstream_physics`` wheel.

    When ``rust_available`` is True, compares the full fixture verbatim.
    When False (hosted CI without the Rust wheel), requires ``carry_m`` to be
    ``None`` with the explicit ``carry: upstream_physics ...`` unavailability
    reason, and still checks every non-Rust field and metric strictly.
    """
    if rust_available:
        _assert_matches(actual, expected)
        return
    assert set(actual) == set(expected), "root"
    for name in expected:
        act_case = actual[name]
        exp_case = expected[name]
        assert isinstance(act_case, dict) and isinstance(exp_case, dict), name
        assert set(act_case) == set(exp_case), name

        act_metrics = act_case["metrics"]
        exp_metrics = exp_case["metrics"]
        assert isinstance(act_metrics, dict) and isinstance(exp_metrics, dict), (
            f"{name}.metrics"
        )
        assert set(act_metrics) == set(exp_metrics), f"{name}.metrics"
        assert act_metrics["carry_m"] is None, f"{name}.metrics.carry_m"

        act_unavail = act_case["unavailable"]
        assert isinstance(act_unavail, list), f"{name}.unavailable"
        carry_reasons = [
            msg
            for msg in act_unavail
            if isinstance(msg, str) and msg.startswith(_CARRY_UNAVAILABLE_PREFIX)
        ]
        assert len(carry_reasons) == 1, f"{name}.unavailable missing carry reason"
        filtered_unavail = [msg for msg in act_unavail if msg not in carry_reasons]

        act_non_rust = {
            **act_case,
            "metrics": {k: v for k, v in act_metrics.items() if k != "carry_m"},
            "unavailable": filtered_unavail,
        }
        exp_non_rust = {
            **exp_case,
            "metrics": {k: v for k, v in exp_metrics.items() if k != "carry_m"},
        }
        _assert_matches(act_non_rust, exp_non_rust, f"root.{name}")


def test_workbench_model_runs_headless_without_pyqt6() -> None:
    """Running WorkbenchModel.run_shot in this checkout never imports PyQt6."""
    probe = (
        "import sys; from pathlib import Path; "
        f"root = Path({str(REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "import src.tools.bunker_shot_gui.model as model_mod; "
        "assert Path(model_mod.__file__).resolve().is_relative_to(root), "
        "f'wrong checkout imported: {model_mod.__file__}'; "
        "from src.tools.bunker_shot_gui.design import SandCondition, SolverSetup, SwingSetup, WedgeDesign; "
        "m = model_mod.WorkbenchModel(SolverSetup(n_profile_points=12, n_stations=5, playability_points=2, target_carry_m=12.0)); "
        "m.run_shot(WedgeDesign(name='p').geometry(), SandCondition().sand_state(), SwingSetup()); "
        "loaded = sorted(k for k in sys.modules if k == 'PyQt6' or k.startswith('PyQt6.')); "
        "assert not loaded, f'PyQt6 imported: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


def test_recorded_golden_outputs_match_workbench_model() -> None:
    """Recorded golden outputs match WorkbenchModel.run_shot within float tolerance."""
    assert FIXTURE.is_file(), f"Missing golden fixture {FIXTURE}"
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    _assert_matches_for_runtime(
        _record_all(), expected, rust_available=is_rust_available()
    )


def test_no_rust_runtime_comparison_rejects_non_carry_drift() -> None:
    """Even without the Rust wheel, non-carry drift and unexpected carry fail."""
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    valid_no_rust = copy.deepcopy(expected)
    for case in valid_no_rust.values():
        case["metrics"]["carry_m"] = None
        case["unavailable"] = [f"{_CARRY_UNAVAILABLE_PREFIX} (simulated)"]
    _assert_matches_for_runtime(valid_no_rust, expected, rust_available=False)

    drifted_force = copy.deepcopy(valid_no_rust)
    drifted_force["default_firm"]["metrics"]["peak_force_n"] += 1.0
    with pytest.raises(AssertionError, match="peak_force_n"):
        _assert_matches_for_runtime(drifted_force, expected, rust_available=False)

    unexpected_carry = copy.deepcopy(valid_no_rust)
    unexpected_carry["default_firm"]["metrics"]["carry_m"] = 0.5
    with pytest.raises(AssertionError, match="carry_m"):
        _assert_matches_for_runtime(unexpected_carry, expected, rust_available=False)

    missing_reason = copy.deepcopy(valid_no_rust)
    missing_reason["default_firm"]["unavailable"] = []
    with pytest.raises(AssertionError, match="unavailable"):
        _assert_matches_for_runtime(missing_reason, expected, rust_available=False)


def test_recorded_golden_matches_when_rust_wheel_is_blocked() -> None:
    """Simulates hosted CI without upstream_physics in a fresh subprocess."""
    probe = "\n".join(
        [
            "import importlib.util, json, sys",
            "from pathlib import Path",
            "class _BlockRust:",
            "    def find_spec(self, fullname, path, target=None):",
            "        if fullname == 'upstream_physics' or fullname.startswith('upstream_physics.'):",
            "            raise ModuleNotFoundError('blocked for CI simulation')",
            "        return None",
            "sys.meta_path.insert(0, _BlockRust())",
            f"root = Path({str(REPO_ROOT)!r}).resolve()",
            "sys.path.insert(0, str(root))",
            "p = root / 'tests/tools/bunker_shot_gui/test_b4_recorded_core_outputs_17252.py'",
            "spec = importlib.util.spec_from_file_location('b4_no_rust_probe', p)",
            "mod = importlib.util.module_from_spec(spec)",
            "spec.loader.exec_module(mod)",
            "from src.shared.python.physics.rust_kernel import is_rust_available",
            "assert not is_rust_available()",
            "expected = json.loads(mod.FIXTURE.read_text(encoding='utf-8'))",
            "mod._assert_matches_for_runtime(mod._record_all(), expected, rust_available=False)",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


def test_recorded_scenarios_are_deterministic() -> None:
    """Two runs of the same scenario produce identical rounded outputs."""
    assert _record_all() == _record_all()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()
    if args.regenerate:
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(
            json.dumps(_record_all(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return 0
    return pytest.main([__file__])


if __name__ == "__main__":
    raise SystemExit(main())
