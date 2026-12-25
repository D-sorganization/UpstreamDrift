"""Tests for the tool contract registry (Issue #17282 / Epic #17252)."""

from __future__ import annotations

import pytest

from src.shared.python.tool_contract import (
    ToolContract,
    ToolContractRegistry,
    UiHints,
    UnknownToolContractError,
)

pytestmark = pytest.mark.unit


def _contract(tool_id: str) -> ToolContract:
    return ToolContract(
        schema_version=1,
        tool_id=tool_id,
        title=f"Title of {tool_id}",
        input_schema={"type": "object", "properties": {}},
        ui_hints=UiHints(),
        results=(),
    )


def test_registered_contracts_are_listed_by_id_and_looked_up() -> None:
    first, second = map(_contract, ("shot_pattern_analysis", "swing_report_package"))
    registry = ToolContractRegistry([second, first])
    assert registry.contracts() == (first, second)
    assert registry.get("swing_report_package") is second


def test_a_tool_that_is_not_a_launcher_tile_is_refused_and_not_kept() -> None:
    registry = ToolContractRegistry()
    with pytest.raises(ValueError, match="no_such_tile"):
        registry.register(_contract("no_such_tile"))
    assert registry.contracts() == ()
    with pytest.raises(ValueError, match="no_such_tile"):
        ToolContractRegistry([_contract("no_such_tile")])


def test_a_second_contract_for_one_tool_is_refused() -> None:
    first = _contract("swing_report_package")
    registry = ToolContractRegistry([first])
    with pytest.raises(ValueError, match="swing_report_package.*already"):
        registry.register(_contract("swing_report_package"))
    assert registry.get("swing_report_package") is first


def test_unknown_lookup_names_the_tool() -> None:
    with pytest.raises(UnknownToolContractError, match="'ghost'"):
        ToolContractRegistry().get("ghost")
