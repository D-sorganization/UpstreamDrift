"""A terrain grid is refused before it can use up the memory (Refs #17252)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.physics import terrain, terrain_representation
from src.shared.python.physics.terrain import elevation
from src.shared.python.physics.terrain_presets import (
    ENVIRONMENT_PRESETS,
    build_environment_preset,
)

pytestmark = pytest.mark.unit

MAPS = [terrain.ElevationMap, terrain_representation.ElevationMap]


@pytest.fixture(autouse=True)
def no_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail, rather than fill the memory, if an oversized grid is allocated."""

    def limited(real):
        def allocate(shape, *args, **kwargs):
            assert np.prod(shape, dtype=float) <= 12_000_000, "oversized grid"
            return real(shape, *args, **kwargs)

        return allocate

    def meshgrid(*axes):
        assert np.prod([len(a) for a in axes], dtype=float) <= 12_000_000, "oversized"
        return real_meshgrid(*axes)

    real_meshgrid = np.meshgrid
    monkeypatch.setattr(np, "full", limited(np.full))
    monkeypatch.setattr(np, "meshgrid", meshgrid)


@pytest.mark.parametrize("grid", MAPS)
@pytest.mark.parametrize(
    ("width", "resolution"), [(4000.0, 1.0), (40.0, 0.01), (1e300, 1e-300)]
)
def test_an_oversized_grid_is_refused(grid, width: float, resolution: float) -> None:
    with pytest.raises(ValueError, match="elevation samples"):
        grid.flat(width, width, resolution)
    with pytest.raises(ValueError, match="elevation samples"):
        grid.sloped(width, width, resolution, 1.0, 0.0)


@pytest.mark.parametrize("grid", MAPS)
def test_a_grid_at_the_cap_is_built(grid, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(elevation, "MAX_ELEVATION_SAMPLES", 200)
    assert grid.flat(10.0, 20.0, 1.0).data.shape == (20, 10)
    assert grid.sloped(10.0, 20.0, 1.0, 1.0, 0.0).data.shape == (20, 10)
    with pytest.raises(ValueError, match="elevation samples"):
        grid.flat(10.0, 21.0, 1.0)


@pytest.mark.parametrize("grid", MAPS)
@pytest.mark.parametrize(
    ("width", "length", "resolution"),
    [
        (True, 10.0, 1.0),
        (10.0, True, 1.0),
        (10.0, 10.0, True),
        ("10", 10.0, 1.0),
        (10.0, 10.0, "1"),
    ],
)
def test_a_non_numeric_grid_size_is_refused(grid, width, length, resolution) -> None:
    with pytest.raises(TypeError):
        grid.flat(width, length, resolution)
    with pytest.raises(TypeError):
        grid.sloped(width, length, resolution, 1.0, 0.0)


@pytest.mark.parametrize("grid", MAPS)
@pytest.mark.parametrize(
    ("width", "length", "resolution"),
    [
        (float("nan"), 10.0, 1.0),
        (float("inf"), 10.0, 1.0),
        (10.0, float("nan"), 1.0),
        (10.0, float("inf"), 1.0),
        (10.0, 10.0, float("nan")),
        (10.0, 10.0, float("inf")),
    ],
)
def test_a_non_finite_grid_size_is_refused(grid, width, length, resolution) -> None:
    with pytest.raises(ValueError, match="finite"):
        grid.flat(width, length, resolution)
    with pytest.raises(ValueError, match="finite"):
        grid.sloped(width, length, resolution, 1.0, 0.0)


def test_only_the_putting_green_is_too_fine_for_the_desktop_maximum() -> None:
    """The desktop tool offers up to 1000 m by 2000 m for every preset."""
    refused = []
    for name in ENVIRONMENT_PRESETS:
        try:
            build_environment_preset(
                name, width=1000.0, length=2000.0, slope=1.0, direction=0.0
            )
        except ValueError:
            refused.append(name)
    assert refused == ["putting_green"]
