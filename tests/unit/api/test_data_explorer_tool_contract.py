"""Headless tool contract tests for data_explorer (Epic #17252)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast, get_args

import pytest

pytest.importorskip("jsonschema")
pytest.importorskip("fastapi")

from jsonschema import Draft202012Validator  # noqa: E402
from pydantic import JsonValue  # noqa: E402

from src.api.routes import data_explorer  # noqa: E402
from src.api.routes import data_explorer_tool_contract as contract_mod  # noqa: E402
from src.api.routes.data_explorer import (  # noqa: E402
    DatasetFilterRequest,
    FilterOperator,
)
from src.shared.python.tool_contract import (  # noqa: E402
    InvalidToolInputsError,
    validate_inputs,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"
_INPUTS: dict[str, JsonValue] = {
    "dataset": "swings.csv",
    "column": "club_speed",
    "value": "45.0",
}


def test_data_explorer_contract_schema_no_router_and_qt_free() -> None:
    assert not hasattr(contract_mod, "router")
    contract = contract_mod.data_explorer_contract()
    assert contract.tool_id == "data_explorer"
    assert contract.title == "Data Explorer (Import & Visualize)"
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; sys.modules['PyQt6'] = None; sys.modules['cv2'] = None; "
        "from src.api.routes.data_explorer_tool_contract import data_explorer_contract; "
        "assert data_explorer_contract().tool_id == 'data_explorer'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(_REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_defaults_and_every_operator_round_trip() -> None:
    contract = contract_mod.data_explorer_contract()
    operators = list(get_args(FilterOperator))
    properties = cast(dict[str, Any], contract.input_schema["properties"])
    assert properties["operator"]["enum"] == operators
    assert (properties["limit"]["minimum"], properties["limit"]["maximum"]) == (
        1,
        10000,
    )
    assert properties["dataset"]["minLength"] == 1
    assert properties["dataset"]["pattern"] == r"\S"

    filled_default = validate_inputs(contract, _INPUTS)
    req_default = DatasetFilterRequest.model_validate(filled_default)
    assert req_default.operator == "eq"
    assert req_default.limit == 100

    for op in operators:
        filled = validate_inputs(contract, _INPUTS | {"operator": op})
        req = DatasetFilterRequest.model_validate(filled)
        assert req.operator == op

    for limit in (1, 10000):
        filled = validate_inputs(contract, _INPUTS | {"limit": limit})
        req = DatasetFilterRequest.model_validate(filled)
        assert req.limit == limit


def test_invalid_inputs_raise_validation_error() -> None:
    contract = contract_mod.data_explorer_contract()
    bad_cases: tuple[dict[str, JsonValue], ...] = (
        {"operator": "regex"},
        {"limit": 0},
        {"limit": 10001},
        {"limit": True},
        {"limit": False},
        {"limit": float("nan")},
        {"limit": float("inf")},
        {"limit": float("-inf")},
        {"limit": "10"},
        {"limit": 1.5},
        {"extra": 1},
        {"dataset": ""},
        {"dataset": "   "},
        {"dataset": "\t\n"},
        {"dataset": 123},
        {"column": 123},
        {"value": 45.0},
        {"operator": 1},
    )
    for bad in bad_cases:
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, _INPUTS | bad)
    for missing in _INPUTS:
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(
                contract, {k: v for k, v in _INPUTS.items() if k != missing}
            )


def test_inputs_are_enough_to_run_the_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The route takes the dataset in its URL, so the inputs must name it."""
    (tmp_path / "swings.csv").write_text("club_speed\n45.0\n50.0\n", encoding="utf-8")
    monkeypatch.setattr(
        data_explorer, "_find_dataset_path", lambda name: tmp_path / name
    )
    contract = contract_mod.data_explorer_contract()

    def rows(**changes: str) -> list[dict[str, object]]:
        inputs = validate_inputs(contract, _INPUTS | changes)
        request = DatasetFilterRequest.model_validate(inputs)
        found = asyncio.run(data_explorer.filter_dataset(inputs["dataset"], request))
        return found.rows

    assert rows() == [{"club_speed": "45.0"}]
    assert rows(value="45") == []
    assert rows(value="45", operator="gt") == [{"club_speed": "50.0"}]
    assert "45 is not 45.0" in (contract.ui_hints.fields["operator"].help or "")
