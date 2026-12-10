"""#16441: cli.py Pink IK helpers meet the architecture budget.

Characterization for the extracted per-frame fit helper (the duplicated
block previously inlined twice in ``_solve_pink_ik``) plus budget guards:
both symbols must be within budget and carry no exception row.
"""

from __future__ import annotations

import inspect
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from scripts.ci import check_architecture_budget as mod
from src.shared.python.motion_matching.pipeline import cli

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFIG_PATH = _REPO_ROOT / "scripts" / "config" / "architecture_budget.json"
_CLI_PATH = (
    _REPO_ROOT / "src" / "shared" / "python" / "motion_matching" / "pipeline" / "cli.py"
)
_REL_CLI = "src/shared/python/motion_matching/pipeline/cli.py"


def _load_budget_config() -> dict:
    config = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or "exceptions" not in config:
        raise ValueError(f"malformed architecture budget config: {_CONFIG_PATH}")
    return config


@dataclass
class _FakeResidual:
    weld_translation_error_m: float
    marker_errors_m: dict[str, float] = field(default_factory=dict)


def test_pink_frame_fits_matches_inlined_block_semantics() -> None:
    """Finite values pass through; non-finite/empty marker errors become 0.0."""
    residuals = [
        _FakeResidual(1e-5, {"a": 0.1, "b": 0.3}),
        _FakeResidual(float("nan"), {"a": 0.2}),
        _FakeResidual(2e-5, {}),
        _FakeResidual(3e-5, {"a": float("inf")}),
    ]

    fits = cli._pink_frame_fits(residuals)

    assert [(f.closure_error_m, f.marker_rms_m) for f in fits] == [
        (1e-5, pytest.approx(0.2)),
        (0.0, pytest.approx(0.2)),
        (2e-5, 0.0),
        (3e-5, 0.0),
    ]
    assert all(math.isfinite(f.marker_rms_m) for f in fits)


@pytest.mark.unit
def test_solve_pink_ik_within_function_lines_budget() -> None:
    config = _load_budget_config()
    findings = mod.analyze_python_file(
        _CLI_PATH,
        max_function_lines=int(config["max_function_lines"]),
        max_parameters=int(config["max_parameters"]),
    )
    offenders = [
        f
        for f in findings
        if f.symbol == "_solve_pink_ik" and f.rule == "function-lines"
    ]
    assert offenders == [], f"_solve_pink_ik must meet budget: {offenders}"


@pytest.mark.unit
def test_simulate_and_receipt_within_parameters_budget() -> None:
    config = _load_budget_config()
    params = list(inspect.signature(cli._simulate_and_receipt).parameters)
    assert len(params) <= int(config["max_parameters"]), (
        f"_simulate_and_receipt has {len(params)} parameters: {params}"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("symbol", "rule"),
    [("_solve_pink_ik", "function-lines"), ("_simulate_and_receipt", "parameters")],
)
def test_cleared_cli_exceptions_have_no_rows(symbol: str, rule: str) -> None:
    config = _load_budget_config()
    rows = [
        entry
        for entry in config["exceptions"]
        if entry.get("path") == _REL_CLI
        and entry.get("symbol") == symbol
        and entry.get("rule") == rule
    ]
    assert rows == [], f"cleared exception row must be removed: {rows}"
