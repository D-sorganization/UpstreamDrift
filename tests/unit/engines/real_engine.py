"""Skip real-engine tests when only a stand-in module is importable.

``tests/unit/conftest.py`` puts a ``MagicMock`` in ``sys.modules`` for an
absent ``pydrake`` or ``pinocchio`` so that other modules can be collected.
``pytest.importorskip`` accepts that mock, so a test that needs the real engine
fails instead of skipping (#17077).
"""

from __future__ import annotations

from types import ModuleType
from unittest.mock import NonCallableMock

import pytest


def import_real_engine(name: str) -> ModuleType:
    """Return the real engine module *name*, or skip the caller.

    Preconditions: *name* is an importable module name.
    Postconditions: the result is not a ``unittest.mock`` object.
    """
    module = pytest.importorskip(name)
    if isinstance(module, NonCallableMock):
        pytest.skip(f"{name} is a mock, not the real engine", allow_module_level=True)
    return module
