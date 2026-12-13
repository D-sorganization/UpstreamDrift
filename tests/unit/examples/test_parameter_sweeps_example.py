"""Tests for the analytical-toy labelling of ``examples/02_parameter_sweeps.py``.

The example uses a vacuum projectile range scaled by a fixed drag factor. These
tests pin that the example advertises itself as an ``analytical_toy`` (never a
validated aerodynamic simulation), that its pure range helpers are correct, and
that saving results records the toy engine label.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from src.shared.python.core.contracts import PreconditionError

pytestmark = pytest.mark.unit

EXAMPLE_PATH = (
    Path(__file__).resolve().parents[3] / "examples" / "02_parameter_sweeps.py"
)
GRAVITY = 9.80665


def _load_example() -> ModuleType:
    """Load the numeric-prefixed example module under a valid module name."""
    spec = importlib.util.spec_from_file_location(
        "example_02_parameter_sweeps", EXAMPLE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_example_declares_analytical_toy() -> None:
    """The example must brand itself as a toy, not an aerodynamic solver."""
    mod = _load_example()

    assert mod.ANALYTICAL_TOY_ENGINE == "analytical_toy"
    banner = mod.ANALYTICAL_TOY_BANNER.lower()
    assert "analytical_toy" in banner
    assert "not" in banner and "validated" in banner


@pytest.mark.parametrize("angle_deg", [30.0, 45.0, 60.0])
@pytest.mark.parametrize("velocity", [20.0, 30.0, 50.0])
def test_projectile_range_matches_vacuum_formula(
    velocity: float, angle_deg: float
) -> None:
    """The ideal range is the textbook R = v**2 sin(2 theta) / g."""
    mod = _load_example()
    theta = np.radians(angle_deg)

    expected = (velocity**2 * np.sin(2 * theta)) / GRAVITY
    assert mod.projectile_range(velocity, theta, GRAVITY) == pytest.approx(expected)


def test_toy_drag_range_scales_ideal_range_by_fixed_factor() -> None:
    """The toy range is the ideal range times the documented drag factor."""
    mod = _load_example()
    theta = np.radians(45.0)

    ideal = mod.projectile_range(40.0, theta, GRAVITY)
    assert mod.toy_drag_range(40.0, theta, GRAVITY) == pytest.approx(
        ideal * mod.TOY_DRAG_FACTOR
    )
    # A fixed factor is the toy part: it must not silently become 1.0.
    assert 0.0 < mod.TOY_DRAG_FACTOR < 1.0


def test_projectile_range_rejects_negative_velocity() -> None:
    """DbC: a negative launch speed violates the precondition."""
    mod = _load_example()

    with pytest.raises(PreconditionError):
        mod.projectile_range(-1.0, np.radians(45.0), GRAVITY)


def test_projectile_range_rejects_non_positive_gravity() -> None:
    """DbC: gravity must be positive for the range formula to be physical."""
    mod = _load_example()

    with pytest.raises(PreconditionError):
        mod.projectile_range(30.0, np.radians(45.0), 0.0)


def test_main_labels_saved_results_as_analytical_toy(tmp_path: Path) -> None:
    """Saved sweep results land under the analytical_toy engine directory."""
    mod = _load_example()

    results_path, report_path = mod.main(tmp_path)

    assert "analytical_toy" in results_path.parts
    assert results_path.exists()
    assert report_path.exists()
