"""Regression coverage for the shared physics contract helpers."""

from collections.abc import Iterator
from math import inf, nan
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.shared.python import contracts as dbc

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def restore_contract_level() -> Iterator[None]:
    """Run each test in ENFORCE mode and restore the prior level after."""
    previous = dbc.get_contract_level()
    dbc.set_contract_level(dbc.ContractLevel.ENFORCE)
    try:
        yield
    finally:
        dbc.set_contract_level(previous)


@pytest.mark.parametrize("value", [nan, inf, -inf])
def test_positive_rejects_nonfinite(value: float) -> None:
    with pytest.raises(dbc.PreconditionError, match="mass"):
        dbc.require_positive(value, "mass")


@pytest.mark.parametrize("component", [nan, inf, -inf])
def test_unit_vector_rejects_nonfinite(component: float) -> None:
    with pytest.raises(dbc.PreconditionError, match="axis"):
        dbc.require_unit_vector([component, 0, 0], "axis")


def test_convenience_validators_warn_and_continue(
    caplog: pytest.LogCaptureFixture,
) -> None:
    dbc.set_contract_level(dbc.ContractLevel.WARN)
    dbc.require_positive(nan, "mass")
    dbc.require_unit_vector([nan, 0, 0], "axis")
    dbc.require_finite([inf], "positions")
    dbc.ensure_valid_result(
        SimpleNamespace(is_valid=False, get_error_messages=lambda: ["bad pose"])
    )
    assert len(caplog.messages) >= 4
    for kind, detail in [
        ("pre-condition", "mass"),
        ("pre-condition", "axis"),
        ("pre-condition", "positions"),
        ("post-condition", "bad pose"),
    ]:
        assert any(f"[DbC {kind}]" in msg and detail in msg for msg in caplog.messages)


def test_class_invariant_warns_and_returns_method_result(
    caplog: pytest.LogCaptureFixture,
) -> None:
    dbc.set_contract_level(dbc.ContractLevel.WARN)

    @dbc.class_invariant(lambda obj: 1 / obj.mass > 0, "positive mass")
    class Body:
        def __init__(self) -> None:
            self.mass = -1

        def reset(self) -> int:
            self.mass = 0
            return self.mass

    assert Body().reset() == 0
    assert any(
        "[DbC invariant]" in msg and "after __init__" in msg for msg in caplog.messages
    )
    assert any(
        "[DbC invariant]" in msg and "after reset" in msg and "division by zero" in msg
        for msg in caplog.messages
    )


def test_contracts_module_passes_the_code_quality_checker() -> None:
    """The changed contracts module clears the CI placeholder/docstring gate.

    Regression for PR #16144's ``code-quality`` failure: touching
    ``contracts.py`` makes CI audit the whole file, which still held a
    tracked-task marker, an ellipsis example body and an undocumented
    ``_ContractState.enabled``.
    """
    from src.tools.code_quality_check import check_file

    assert check_file(Path(dbc.__file__)) == []
