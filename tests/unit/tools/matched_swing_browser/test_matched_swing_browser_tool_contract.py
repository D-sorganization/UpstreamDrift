"""Unit tests for the headless Matched Swing Browser tool contract (Refs #17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import get_args

import pytest
from jsonschema import Draft202012Validator

from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContract,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)
from src.tools.matched_swing_browser.model import MatchedSwingBrowserModel

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _load_contract_module():
    """Import the Matched Swing Browser tool contract module."""
    from src.tools.matched_swing_browser import tool_contract

    return tool_contract


def test_matched_swing_browser_contract_imports_without_pyqt6() -> None:
    """Importing tool_contract and building the contract never imports PyQt6."""
    probe = (
        "import sys; from pathlib import Path; "
        f"root = Path({str(_REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "import src.tools.matched_swing_browser.tool_contract as mod; "
        "assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__; "
        "contract = mod.matched_swing_browser_contract(); "
        "assert contract.tool_id == 'matched_swing_browser'; "
        "qt_mods = sorted(m for m in sys.modules if m == 'PyQt6' or m.startswith('PyQt6.')); "
        "assert not qt_mods, qt_mods"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_matched_swing_browser_contract_matches_manifest_and_schema() -> None:
    """Contract registers cleanly in ToolContractRegistry and satisfies v1 JSON Schema."""
    mod = _load_contract_module()
    contract = mod.matched_swing_browser_contract()

    assert isinstance(contract, ToolContract)
    assert contract.tool_id == mod.TOOL_ID == "matched_swing_browser"
    assert contract.schema_version == 1

    validate_against_manifest(contract)
    registry = ToolContractRegistry([contract])
    assert registry.get("matched_swing_browser") == contract

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    assert tuple(r.kind for r in contract.results) == (
        "ledger_table",
        "playback_preview",
        "ledger_export",
    )


def _dummy_row(acceptance: dict[str, object]) -> SimpleNamespace:
    return SimpleNamespace(acceptance=acceptance)


def test_matched_swing_browser_verdict_enum_matches_extract_verdict_string() -> None:
    """Every enum value matches ``MatchedSwingBrowserModel.extract_verdict_string``."""
    mod = _load_contract_module()
    expected = set(get_args(mod.AcceptanceVerdict))
    observed = {
        MatchedSwingBrowserModel.extract_verdict_string(_dummy_row({})),
        MatchedSwingBrowserModel.extract_verdict_string(
            _dummy_row({"is_physically_accepted": True})
        ),
        MatchedSwingBrowserModel.extract_verdict_string(
            _dummy_row({"is_physically_accepted": False})
        ),
        MatchedSwingBrowserModel.extract_verdict_string(
            _dummy_row({"status": "diagnostic"})
        ),
        MatchedSwingBrowserModel.extract_verdict_string(
            _dummy_row({"status": "unverified"})
        ),
    }
    assert observed == expected
    assert "PASSED" in expected
    assert "ACCEPTED" not in expected


def test_matched_swing_browser_contract_defaults_and_validation() -> None:
    """Defaults validate cleanly and removed/invalid fields fail closed."""
    mod = _load_contract_module()
    contract = mod.matched_swing_browser_contract()

    resolved = validate_inputs(contract, {})
    assert set(resolved) == {
        "engine",
        "capture",
        "lane",
        "verdict",
        "drive_mode",
        "profile",
        "text",
    }
    assert all(value is None for value in resolved.values())
    assert set(resolved) == set(ordered_fields(contract))

    for verdict in get_args(mod.AcceptanceVerdict):
        assert validate_inputs(contract, {"verdict": verdict})["verdict"] == verdict

    for bad_input, match in (
        ({"verdict": "ACCEPTED"}, "verdict"),
        ({"verdict": "maybe"}, "verdict"),
        ({"max_rows": 200}, "max_rows"),
        ({"ledger_path": "../../../../etc/passwd"}, "ledger_path"),
        ({"surprise_field": True}, "surprise_field"),
    ):
        with pytest.raises(InvalidToolInputsError, match=match):
            validate_inputs(contract, bad_input)
