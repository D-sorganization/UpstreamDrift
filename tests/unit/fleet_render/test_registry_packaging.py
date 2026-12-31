"""The installed CLI and source checkout must resolve the same preset catalog."""

import tomllib
from pathlib import Path

import pytest


@pytest.mark.unit
def test_registry_ships_in_source_and_wheel() -> None:
    root = Path(__file__).resolve().parents[3]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    build = project["tool"]["hatch"]["build"]
    catalog = "render/presets/registry.json"
    assert catalog in build["include"]
    assert build["targets"]["wheel"]["force-include"][catalog] == catalog
    assert (root / catalog).is_file()
