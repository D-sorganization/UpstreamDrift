"""Static contract tests for the single WSCG plot-regeneration entry point (#16720).

The 2D golf presentation pipeline is driven by
``MASTER_SCRIPT_ZTCF_ZVCF_PLOT_GENERATOR.m``. These tests pin the entry-point
contract without needing MATLAB/Simulink on the CI runner:

* it is a function (no hidden base-workspace state) with validated options;
* caller ``pwd``/path/warning state is restored through ``onCleanup``;
* plot rendering is opt-out so tables can be regenerated headlessly;
* the computed tables are returned to the caller instead of leaked;
* the repeated ``fileparts(mfilename('fullpath'))`` path math is resolved once.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
MATLAB_ROOT = (
    REPO_ROOT
    / "src"
    / "engines"
    / "Simscape_Multibody_Models"
    / "2D_Golf_Model"
    / "matlab"
)
ENTRY_POINT = MATLAB_ROOT / "MASTER_SCRIPT_ZTCF_ZVCF_PLOT_GENERATOR.m"

FORBIDDEN_PATTERNS = (
    r"\bclear\s+all\b",
    r"\bclearvars\b",
    r"\bevalin\s*\(\s*'base'",
    r"\bassignin\s*\(\s*'base'",
    r"^\s*cd\s+[^(]",
)

RETURNED_TABLES = (
    "BASE",
    "ZTCF",
    "DELTA",
    "BASEQ",
    "ZTCFQ",
    "DELTAQ",
    "ZVCFTable",
    "ZVCFTableQ",
    "SummaryTable",
)


def _code_lines() -> list[str]:
    """Return the entry point source with MATLAB comments stripped."""
    if not ENTRY_POINT.is_file():
        raise FileNotFoundError(f"Missing entry point: {ENTRY_POINT}")
    lines = ENTRY_POINT.read_text(encoding="utf-8").splitlines()
    return [line.split("%", 1)[0].rstrip() for line in lines]


@pytest.fixture(scope="module")
def code() -> str:
    return "\n".join(_code_lines())


def test_entry_point_is_a_function_returning_results(code: str) -> None:
    first_statement = next(line for line in _code_lines() if line.strip())
    assert re.match(
        r"^function\s+results\s*=\s*MASTER_SCRIPT_ZTCF_ZVCF_PLOT_GENERATOR\s*\(\s*opts\s*\)",
        first_statement,
    ), first_statement


def test_options_are_validated_in_arguments_block(code: str) -> None:
    match = re.search(r"^\s*arguments\b(.*?)^\s*end\b", code, re.MULTILINE | re.DOTALL)
    assert match is not None, (
        "entry point must validate options with an arguments block"
    )
    block = match.group(1)
    assert re.search(r"opts\.RenderPlots\s*\(1,1\)\s*logical", block)
    assert re.search(
        r"opts\.KillDampFinalValue\s*\(1,1\)\s*double\s*\{mustBeMember", block
    )


def test_caller_state_restored_with_on_cleanup(code: str) -> None:
    assert re.search(r"onCleanup\s*\(", code), (
        "caller state must be restored via onCleanup"
    )
    for state in ("pwd", "path", "warning"):
        assert re.search(rf"\b{state}\b", code), (
            f"{state} must be captured for restoration"
        )


@pytest.mark.parametrize("pattern", FORBIDDEN_PATTERNS)
def test_no_hidden_workspace_or_command_form_cd(code: str, pattern: str) -> None:
    assert re.search(pattern, code, re.MULTILINE) is None, pattern


def test_plot_rendering_is_opt_out(code: str) -> None:
    match = re.search(r"if\s+opts\.RenderPlots\b(.*?)\bend\b", code, re.DOTALL)
    assert match is not None, "SCRIPT_AllPlots must be guarded by opts.RenderPlots"
    assert "SCRIPT_AllPlots" in match.group(1)
    assert code.count("SCRIPT_AllPlots") == 1


@pytest.mark.parametrize("table", RETURNED_TABLES)
def test_tables_are_returned_to_caller(code: str, table: str) -> None:
    assert re.search(rf"results\.{table}\s*=\s*{table}\s*;", code), table


def test_script_directory_resolved_once(code: str) -> None:
    assert code.count("mfilename('fullpath')") == 1


def test_ztcf_extraction_still_uses_indexed_extractor(code: str) -> None:
    assert "extract_ztcf_row" in code
    assert "DelRow" not in code
