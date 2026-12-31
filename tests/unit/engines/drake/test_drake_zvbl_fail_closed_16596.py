"""ADR-0062 D4 fail-closed ``zvbl/1`` on an uninitialized Drake plant (#16596)."""

from __future__ import annotations

import numpy as np
import pytest

from src.engines.physics_engines.drake import Engine
from src.shared.python.core.contracts import StateError
from tests.unit.engines.real_engine import import_real_engine

pytestmark = [pytest.mark.unit, pytest.mark.requires_drake]


def test_drake_zvbl_before_initialization_fails_closed() -> None:
    """An uninitialized plant must raise, never publish an empty zvbl/1."""
    import_real_engine("pydrake")
    engine = Engine(time_step=0.0)
    with pytest.raises(StateError, match="zvbl"):
        engine.compute_zvbl(np.zeros(1))
