"""Recorded headless core outputs for Shot Pattern Analysis (#17252 B3).

Drives ``src.tools.shot_pattern_analysis.core.run_analysis`` with the real
headless ``ShotPhysics`` backend (zero PyQt6 imports) and compares the compact
deterministic outputs against ``fixtures/recorded_core_outputs_b3.json``.

The tests never write the fixture. After an intended physics/core change,
regenerate and review the diff from the repository root::

    python3 -m tests.tools.shot_pattern_analysis.test_b3_recorded_core_outputs_17252 --regenerate
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.physics.rust_kernel import is_rust_available
from src.tools.shot_pattern_analysis.core import (
    PATTERN_NAMES,
    AnalysisCancelled,
    AnalysisConfig,
    opposite_curve_fraction,
    run_analysis,
    wilson_interval,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

#: The merge-queue ``tests`` lane runs changed test files without the wheel; the
#: unit gate has it and always runs these.
needs_rust_wheel = pytest.mark.skipif(
    not is_rust_available(), reason="Current upstream-physics Rust kernel required"
)

FIXTURE = Path(__file__).with_name("fixtures") / "recorded_core_outputs_b3.json"
REPO_ROOT = Path(__file__).resolve().parents[3]
SCENARIOS: dict[str, AnalysisConfig] = {
    "fixed_loft": AnalysisConfig(
        club_id="driver_b3",
        n_shots=12,
        face_sd_deg=1.0,
        curve_scale=1.0,
        seed=20_261_008,
        delivery_mode="fixed_loft",
    ),
    "shaft_rotation": AnalysisConfig(
        club_id="iron_b3",
        n_shots=12,
        face_sd_deg=0.8,
        curve_scale=1.0,
        seed=20_261_008,
        club_speed_mps=38.0,
        loft_deg=32.0,
        lie_deg=62.0,
        delivery_mode="shaft_rotation",
    ),
}
NOMINAL_KEYS = (
    "carry_x_m",
    "carry_y_m",
    "carry_m",
    "launch_azimuth_deg",
    "spin_rpm",
    "spin_axis_tilt_deg",
)
SUMMARY_KEYS = (
    "raw_mean_lateral_m",
    "aimed_mean_lateral_m",
    "lateral_sd_m",
    "aimed_lateral_sd_m",
    "raw_target_hit_fraction",
    "aimed_target_hit_fraction",
    "mean_carry_m",
    "opposite_curve_fraction",
)


def _r(value: float) -> float:
    return round(float(value), 6)


def _record_scenario(config: AnalysisConfig) -> dict[str, Any]:
    result = run_analysis(config)
    return {
        "target_x_m": _r(result.target_x_m),
        "shot_count": len(result.shots),
        "flight_sample_counts": {
            name: len(result.flight_samples[name]) for name in PATTERN_NAMES
        },
        "nominal_outcomes": {
            name: {
                k: _r(getattr(result.nominal_outcomes[name], k)) for k in NOMINAL_KEYS
            }
            for name in PATTERN_NAMES
        },
        "summary": {
            name: {k: _r(result.summary[name][k]) for k in SUMMARY_KEYS}
            for name in PATTERN_NAMES
        },
    }


def _record_all() -> dict[str, Any]:
    return {name: _record_scenario(cfg) for name, cfg in SCENARIOS.items()}


@needs_rust_wheel
def test_core_runs_headless_without_pyqt6() -> None:
    """Running shot_pattern_analysis.core in this checkout never imports PyQt6."""
    probe = (
        "import sys\n"
        "from pathlib import Path\n"
        f"root = Path({str(REPO_ROOT)!r}).resolve()\n"
        "sys.path.insert(0, str(root))\n"
        "import src.tools.shot_pattern_analysis.core as core_mod\n"
        "expected = (root / 'src' / 'tools' / 'shot_pattern_analysis' / 'core.py').resolve()\n"
        "actual = Path(core_mod.__file__).resolve()\n"
        "if actual != expected:\n"
        "    raise SystemExit(f'wrong checkout imported: {actual} != {expected}')\n"
        "core_mod.run_analysis(core_mod.AnalysisConfig(n_shots=4))\n"
        "loaded = sorted(m for m in sys.modules if m == 'PyQt6' or m.startswith('PyQt6.'))\n"
        "if loaded:\n"
        "    raise SystemExit(f'PyQt6 imported: {loaded}')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


@needs_rust_wheel
def test_recorded_golden_outputs_match_core() -> None:
    """Recorded 8-field headline summary golden matches core (requires upstream_physics wheel)."""
    actual = _record_all()
    assert FIXTURE.is_file(), f"Missing golden fixture {FIXTURE}"
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert actual == expected


def test_wilson_interval_and_dbc_guards() -> None:
    """Headless helpers and AnalysisConfig preconditions fail closed."""
    lo, hi = wilson_interval(0.5, 20)
    assert 0.0 <= lo < 0.5 < hi <= 1.0
    for bad_frac, bad_n in ((0.5, 0), (0.5, True), (1.5, 10)):
        with pytest.raises(ValueError):
            wilson_interval(bad_frac, bad_n)
    with pytest.raises(ValueError, match="at least one shot"):
        opposite_curve_fraction([])
    for kwargs in (
        {"n_shots": 1},
        {"n_shots": True},
        {"delivery_mode": "invalid"},
    ):
        with pytest.raises(ValueError):
            AnalysisConfig(**kwargs)


@needs_rust_wheel
def test_a_cancelled_analysis_raises() -> None:
    """A cancel request stops the run instead of returning partial patterns."""
    with pytest.raises(AnalysisCancelled):
        run_analysis(SCENARIOS["fixed_loft"], cancel_check=lambda: True)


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
