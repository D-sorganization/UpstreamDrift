"""Tests for running a contracted tool headlessly (Issue #17332 / Epic #17252)."""

from __future__ import annotations

import subprocess
import sys
from types import MappingProxyType
from typing import Any, cast
from unittest.mock import Mock

import pytest

from src.shared.python import tool_contract as tc
from tests.unit.tool_contract.test_tool_contract import _EXAMPLE, _REPO_ROOT, _TOOL_ID

pytestmark = pytest.mark.unit

_CONTRACT = tc.ToolContract.model_validate(_EXAMPLE)


def test_registry_fails_closed_and_a_refusal_changes_nothing() -> None:
    registry = tc.ToolRunnerRegistry(tc.ToolContractRegistry([_CONTRACT]))
    first, not_callable = Mock(), cast(Any, "a,b")
    with pytest.raises(tc.UnknownToolContractError, match="'ghost'"):
        registry.register("ghost", first)
    with pytest.raises(tc.UnknownToolContractError, match="'ghost'"):
        registry.get("ghost")
    with pytest.raises(ValueError, match=_TOOL_ID):
        registry.register(_TOOL_ID, not_callable)
    with pytest.raises(tc.NoToolRunnerError, match=_TOOL_ID):
        registry.get(_TOOL_ID)
    registry.register(_TOOL_ID, first)
    with pytest.raises(ValueError, match=_TOOL_ID):
        registry.register(_TOOL_ID, Mock())
    assert registry.get(_TOOL_ID) is first


def test_run_returns_plain_new_data_or_raises_what_the_runner_raises() -> None:
    rows = [1.5, None]
    returned = MappingProxyType({"dispersion": {"rows": rows}, "csv": "a,b"})
    runner = Mock(return_value=returned)
    results = tc.run_tool(_CONTRACT, runner, {"shots": 3})
    runner.assert_called_once_with({"shots": 3})
    rows.append(2.0)
    assert type(results) is dict
    assert results == {"dispersion": {"rows": [1.5, None]}, "csv": "a,b"}
    with pytest.raises(KeyError, match="^'solver'$"):
        tc.run_tool(_CONTRACT, Mock(side_effect=KeyError("solver")), {})


_REFUSED = [(None, "None"), ([("csv", "a")], r"\[\("), ({}, "{}")]
_REFUSED += [({"csv": "a", "ghost": 1}, "'ghost'"), ({"csv": {1, 2}}, "'csv'")]
_REFUSED += [({"csv": "", "dispersion": [float("nan")]}, "'dispersion'")]
_REFUSED += [({"csv": float("inf")}, "'csv'")]


@pytest.mark.parametrize(("returned", "named"), _REFUSED)
def test_a_result_breaking_the_contract_is_refused(returned: Any, named: str) -> None:
    with pytest.raises(tc.InvalidToolResultError, match=f"{_TOOL_ID}.*{named}"):
        tc.run_tool(_CONTRACT, Mock(return_value=returned), {})


def test_module_loads_no_ui_or_server() -> None:
    code = "import sys; import src.shared.python.tool_contract.runs; "
    code += "sys.exit('PyQt6' in sys.modules or 'fastapi' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], cwd=_REPO_ROOT, timeout=60, check=True)
