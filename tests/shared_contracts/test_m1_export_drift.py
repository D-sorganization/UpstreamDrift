"""Exercise shared spatial inertia and swing plane contracts in the always-on CI lane."""

from pathlib import Path

import pytest

from src.engines.pendulum_models.python.double_pendulum_model.m1.reduction import (
    extract,
)
from src.engines.pendulum_models.python.double_pendulum_model.m1.synthetic import (
    example,
)


@pytest.mark.unit
def test_checked_export_regenerates() -> None:
    golden = Path(__file__).parent / "fixtures" / "m1_synthetic.json"
    assert extract(*example()).to_json() == golden.read_text(encoding="utf-8")
