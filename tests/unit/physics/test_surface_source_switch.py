"""Changing a surface source must replace its data and coordinate convention."""

from pathlib import Path

import numpy as np
import pytest

from src.engines.physics_engines.putting_green.python.green_surface import (
    ContourPoint,
    GreenSurface,
)
from src.shared.python.physics.topography import ElevationPoint, TopographyData

pytestmark = pytest.mark.unit

# Corners of z = 0.01 x + 0.02 y, in metres.
_CORNERS = [(0.0, 0.0, 0.0), (4.0, 0.0, 0.04), (0.0, 6.0, 0.12), (4.0, 6.0, 0.16)]
_QUERY = np.array([1.0, 3.0])


@pytest.fixture(params=["terrain", "green"])
def surface(request: pytest.FixtureRequest) -> TopographyData | GreenSurface:
    if request.param == "terrain":
        return TopographyData()
    return GreenSurface(width=4.0, height=6.0)


def _load_plane(surface: TopographyData | GreenSurface) -> None:
    if isinstance(surface, TopographyData):
        surface.set_contour_points([ElevationPoint(*p) for p in _CORNERS])
    else:
        surface.set_contour_points([ContourPoint(*p) for p in _CORNERS])


def test_grid_to_contours_and_back(surface: TopographyData | GreenSurface) -> None:
    surface.set_heightmap(np.full((5, 6), 2.0), smooth=False)
    _load_plane(surface)
    assert surface.get_elevation_at(_QUERY) == pytest.approx(0.07)
    np.testing.assert_allclose(surface.get_gradient_at(_QUERY), [0.01, 0.02])
    surface.set_heightmap(np.full((5, 6), 3.0), smooth=False)
    assert surface.get_elevation_at(_QUERY) == pytest.approx(3.0)


def test_new_contours_drive_sampling_statistics_and_export(tmp_path: Path) -> None:
    topo = TopographyData()
    topo.set_heightmap(np.full((4, 4), 8.0), smooth=False)
    _load_plane(topo)
    np.testing.assert_allclose(
        topo.sample_uniform(3, 2), [[0.0, 0.02, 0.04], [0.12, 0.14, 0.16]], atol=1e-12
    )
    assert topo.get_statistics()["mean_elevation"] == pytest.approx(0.08)
    path = tmp_path / "plane.npy"
    topo.save_to_file(path)
    saved = np.load(path)
    assert saved[0, -1] == pytest.approx(0.04)
    assert saved[-1, 0] == pytest.approx(0.12)


def test_failed_grid_replacement_preserves_contours(
    surface: TopographyData | GreenSurface,
) -> None:
    _load_plane(surface)
    with pytest.raises(ValueError):
        surface.set_heightmap(np.ones(4), smooth=False)
    assert surface.get_elevation_at(_QUERY) == pytest.approx(0.07)
    if isinstance(surface, TopographyData):
        assert surface.bounds.max_z == pytest.approx(0.16)
        assert surface.get_statistics()["mean_elevation"] == pytest.approx(0.08)
