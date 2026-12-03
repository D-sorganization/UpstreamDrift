"""Rows from the 2026-12-31 architecture-budget cohort that can leave the waiver.

The cohort lives in ``scripts/config/architecture_budget.json``. These tests
cover symbols that already meet the budget, duplicate keys, and the small
extracts that bring a single function back under the limit. Expiry dates are
not extended.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.ci import check_architecture_budget as mod

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFIG_PATH = _REPO_ROOT / "scripts" / "config" / "architecture_budget.json"

# (path, symbol, rule) rows deleted because the symbol is inside the budget.
_REMOVED: tuple[tuple[str, str, str], ...] = (
    (
        "src/tools/capture_rig/reference_export.py",
        "export_comparison_video",
        "function-lines",
    ),
    (
        "src/engines/physics_engines/drake/python/motion_matching/humanoid_urdf.py",
        "_add_joint",
        "parameters",
    ),
    (
        "src/engines/physics_engines/drake/python/motion_matching/humanoid_urdf.py",
        "_emit_segment",
        "function-lines",
    ),
    (
        "src/engines/physics_engines/mujoco/python/grip_contact_sim.py",
        "simulate_grip_contact",
        "parameters",
    ),
    (
        "scripts/companion_catalog.py",
        "_catalog_payload",
        "function-lines",
    ),
    (
        "src/shared/python/analysis/nonlinear_dynamics.py",
        "NonlinearDynamicsMixin.estimate_lyapunov_exponent",
        "function-lines",
    ),
    (
        "src/engines/physics_engines/opensim/python/full_body_osim.py",
        "export_full_body_osim",
        "function-lines",
    ),
    (
        "src/shared/python/motion_pipeline/matching/cmc.py",
        "CMCMatchingSolver.match",
        "function-lines",
    ),
    (
        "src/shared/python/workspace/necromatcher_video_jobs.py",
        "NativeVideoSession.submit",
        "function-lines",
    ),
    # Batch 2: torque options grouped, export context bundled, validators split.
    ("src/tools/capture_rig/overlay_render.py", "render_frame", "parameters"),
    ("src/tools/capture_rig/overlay_render.py", "export_overlay", "function-lines"),
    ("src/tools/capture_rig/overlay_render.py", "export_overlay", "parameters"),
    (
        "src/shared/python/workspace/necromatcher_video.py",
        "_write_export",
        "parameters",
    ),
    (
        "src/shared/python/workspace/necromatcher_video.py",
        "_export_manifest",
        "parameters",
    ),
    ("scripts/companion_screenshots.py", "verify_screenshot_record", "function-lines"),
    ("scripts/companion_screenshots.py", "parse_registry", "function-lines"),
)

_PINOCCHIO_FIT = (
    "src/engines/physics_engines/pinocchio/python/motion_matching/fit_swing.py"
)
_DUPLICATE_SYMBOLS = ("_analytical_jacobian", "fit_swing_pinocchio")


def _load_config() -> dict:
    if not _CONFIG_PATH.is_file():
        raise FileNotFoundError(f"architecture budget config missing: {_CONFIG_PATH}")
    config = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or "exceptions" not in config:
        raise ValueError(f"malformed architecture budget config: {_CONFIG_PATH}")
    return config


def _rows_for(config: dict, path: str, symbol: str, rule: str) -> list[dict]:
    return [
        entry
        for entry in config["exceptions"]
        if entry.get("path") == path
        and entry.get("symbol") == symbol
        and entry.get("rule") == rule
    ]


@pytest.mark.unit
def test_dec31_rows_that_meet_budget_are_removed() -> None:
    """Cleared symbols stay inside the budget and no longer carry a waiver."""
    config = _load_config()
    max_function_lines = int(config["max_function_lines"])
    max_parameters = int(config["max_parameters"])

    for path, symbol, rule in _REMOVED:
        assert _rows_for(config, path, symbol, rule) == [], (
            f"stale waiver must be removed: {path}:{symbol}:{rule}"
        )
        source = _REPO_ROOT / path
        if not source.is_file():
            raise FileNotFoundError(source)
        findings = mod.analyze_python_file(
            source,
            max_function_lines=max_function_lines,
            max_parameters=max_parameters,
        )
        matched = [
            finding
            for finding in findings
            if finding.symbol == symbol and finding.rule == rule
        ]
        assert matched == [], f"{path}:{symbol} still exceeds {rule}: {matched}"


@pytest.mark.unit
def test_pinocchio_fit_swing_waivers_keep_a_single_13871_row() -> None:
    """Issue #13874 repeated the #13871 function-lines waivers; one row remains."""
    config = _load_config()
    for symbol in _DUPLICATE_SYMBOLS:
        rows = _rows_for(config, _PINOCCHIO_FIT, symbol, "function-lines")
        assert len(rows) == 1, f"expected one waiver for {symbol}, found {rows}"
        assert rows[0]["issue"] == 13871
        assert rows[0]["expires_on"] == "2026-12-31"


@pytest.mark.unit
def test_export_full_body_osim_parameter_waiver_is_unchanged() -> None:
    """The line extract does not drop or retarget the 9-parameter waiver."""
    config = _load_config()
    rows = _rows_for(
        config,
        "src/engines/physics_engines/opensim/python/full_body_osim.py",
        "export_full_body_osim",
        "parameters",
    )
    assert len(rows) == 1
    assert rows[0]["issue"] == 11739
    assert rows[0]["expires_on"] == "2026-12-31"
    findings = mod.analyze_python_file(
        _REPO_ROOT / "src/engines/physics_engines/opensim/python/full_body_osim.py",
        max_function_lines=int(config["max_function_lines"]),
        max_parameters=int(config["max_parameters"]),
    )
    parameter_findings = [
        finding
        for finding in findings
        if finding.symbol == "export_full_body_osim" and finding.rule == "parameters"
    ]
    assert len(parameter_findings) == 1
    assert parameter_findings[0].actual == 9
