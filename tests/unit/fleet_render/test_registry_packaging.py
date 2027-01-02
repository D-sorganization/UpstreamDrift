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


@pytest.mark.unit
def test_preset_07_entrypoint_ships_beside_src() -> None:
    root = Path(__file__).resolve().parents[3]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    build = project["tool"]["hatch"]["build"]
    script = "scripts/showcase07.py"
    assert script in build["include"]
    assert build["targets"]["wheel"]["force-include"][script] == script
    assert (root / script).is_file()
