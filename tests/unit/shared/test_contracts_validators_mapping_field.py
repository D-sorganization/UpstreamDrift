"""Contract tests for the UD-only ``require_mapping_field`` validator (#15786)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from src.shared.python._contracts_level import (
    ContractLevel,
    _ContractState,
    set_contract_level,
)
from src.shared.python._contracts_validators import require_mapping_field

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _restore_contract_level() -> Iterator[None]:
    previous = _ContractState.level
    try:
        yield
    finally:
        set_contract_level(previous)


def test_returns_the_value_of_a_present_key() -> None:
    """A dict carrying the key returns its value unchanged."""
    assert require_mapping_field({"a": 1}, "a", "cfg.json") == 1


def test_non_object_names_where() -> None:
    """A non-dict container raises TypeError naming the location."""
    with pytest.raises(TypeError, match=r"cfg\.json must be a JSON object"):
        require_mapping_field([("a", 1)], "a", "cfg.json")


def test_missing_key_names_where_and_key() -> None:
    """A missing key raises ValueError naming the location and the key."""
    with pytest.raises(ValueError, match=r"cfg\.json: missing required field 'b'"):
        require_mapping_field({"a": 1}, "b", "cfg.json")


def test_raises_even_when_contracts_are_off() -> None:
    """The helper raises explicitly, so disabling contracts cannot mute it."""
    set_contract_level(ContractLevel.OFF)
    with pytest.raises(ValueError, match="missing required field"):
        require_mapping_field({}, "a", "cfg.json")
