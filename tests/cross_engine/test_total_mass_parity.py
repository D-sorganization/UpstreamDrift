"""Cross-engine total-mass parity (issue #16606).

MuJoCo, Drake and Pinocchio each compile the *same* full-body spec document,
so the sum of their body masses must agree to within ``1e-4 kg`` (0.1 g). A
larger delta means one converter dropped, duplicated or re-scaled a segment
mass, which silently breaks every downstream dynamics comparison.

The engines are guarded like the other cross-engine suites: the marker routes
the test in CI and ``real_module`` skips it when the engine is not installed
(or is a test double).
"""

from __future__ import annotations

import contextlib
import importlib
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_matching.same_input.plant import VectorPlant
from tests.support.real_engines import real_module

pytestmark = [pytest.mark.unit, pytest.mark.cross_engine]

MASS_PARITY_TOL_KG = 1e-4
ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = (
    ROOT
    / "docs/development/full_body_models/evidence/ground_support"
    / "anthro_driver_seeds/full_body_spec_hipcal_scaled.json"
)
ENGINE_MODULES = {
    "mujoco": "mujoco",
    "drake": "pydrake.multibody.plant",
    "pinocchio": "pinocchio",
}
ENGINE_MARKS = {
    "drake": (pytest.mark.requires_drake, pytest.mark.integration),
    "pinocchio": (pytest.mark.requires_pinocchio, pytest.mark.integration),
}
ENGINE_PAIRS = [
    pytest.param("mujoco", "drake", marks=ENGINE_MARKS["drake"]),
    pytest.param("mujoco", "pinocchio", marks=ENGINE_MARKS["pinocchio"]),
    pytest.param(
        "drake",
        "pinocchio",
        marks=(*ENGINE_MARKS["drake"], *ENGINE_MARKS["pinocchio"]),
    ),
]


@pytest.fixture(scope="module")
def spec_bytes() -> bytes:
    return SPEC_PATH.read_bytes()


@pytest.fixture(scope="module")
def plants(spec_bytes: bytes) -> dict[str, Any]:
    """Lazily built full-body plants, one per engine (module cache)."""
    # Import the engine roots before any test body: tests/conftest.py drops
    # engine modules first imported inside a test.
    for module in ("pydrake.all", "pinocchio"):
        with contextlib.suppress(ImportError):
            importlib.import_module(module)
    cache: dict[str, Any] = {}

    def get(engine: str) -> Any:
        if engine not in cache:
            real_module(ENGINE_MODULES[engine])
            cache[engine] = VectorPlant(engine, spec_bytes)
        return cache[engine]

    return {"get": get}


def _total_mass(engine: str, plant: Any) -> float:
    """Compiled total mass [kg] of one engine's plant."""
    if engine == "mujoco":
        return float(plant._adapter.model.body_mass.sum())
    if engine == "pinocchio":
        return float(sum(inertia.mass for inertia in plant._adapter.model.inertias))
    return float(plant._adapter.mass_kg)


@pytest.mark.requires_mujoco
def test_mujoco_reference_mass_is_positive(plants: dict[str, Any]) -> None:
    assert _total_mass("mujoco", plants["get"]("mujoco")) > 0.0


@pytest.mark.parametrize(("engine_a", "engine_b"), ENGINE_PAIRS)
def test_total_mass_is_parity_across_engines(
    plants: dict[str, Any], engine_a: str, engine_b: str
) -> None:
    mass_a = _total_mass(engine_a, plants["get"](engine_a))
    mass_b = _total_mass(engine_b, plants["get"](engine_b))

    delta = abs(mass_a - mass_b)
    assert delta < MASS_PARITY_TOL_KG, (
        f"{engine_a} total mass {mass_a!r} differs from {engine_b} "
        f"{mass_b!r} by {delta!r} kg (tolerance {MASS_PARITY_TOL_KG} kg)"
    )
