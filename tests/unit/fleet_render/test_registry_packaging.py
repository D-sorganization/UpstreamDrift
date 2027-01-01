"""The installed CLI and source checkout must resolve the same preset catalog."""

import tomllib
from pathlib import Path

import pytest


@pytest.mark.unit
def test_registry_ships_in_source_and_wheel() -> None:
    root = Path(__file__).resolve().parents[3]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    build = project["tool"]["hatch"]["build"]
    catalog = Path("src/config/render/presets/registry.json")
    assert "src/**/*" in build["include"]
    assert catalog.parts[0] in build["targets"]["wheel"]["packages"]
    assert (root / catalog).is_file()
