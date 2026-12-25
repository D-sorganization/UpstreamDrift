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
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from bunkershot3d.sand import PlayingCondition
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
    _assert_matches(_record_all(), expected)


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
