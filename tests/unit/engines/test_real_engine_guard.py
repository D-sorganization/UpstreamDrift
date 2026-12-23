"""A mocked engine must skip real-engine tests, not fail them (#17077)."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest

from tests.unit.engines.real_engine import import_real_engine

pytestmark = pytest.mark.unit

_NAME = "fake_engine_17077"


def test_mock_engine_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """``tests/unit/conftest.py`` stubs absent engines with ``MagicMock``."""
    monkeypatch.setitem(sys.modules, _NAME, MagicMock())
    with pytest.raises(pytest.skip.Exception, match="mock"):
        import_real_engine(_NAME)


def test_absent_engine_is_skipped() -> None:
    with pytest.raises(pytest.skip.Exception):
        import_real_engine("absent_engine_17077")


def test_real_module_is_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType(_NAME)
    monkeypatch.setitem(sys.modules, _NAME, module)
    assert import_real_engine(_NAME) is module
