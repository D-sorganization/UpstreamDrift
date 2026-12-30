"""Exercise Hatchling's static wheel inputs through a source archive (#17965)."""

import shutil
import tarfile
import tomllib
from pathlib import Path
from zipfile import ZipFile

import pytest
from build import ProjectBuilder

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]


def test_wheel_inputs_survive_sdist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wheel builder must find the same forced files outside the checkout."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    forced = config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    for schema in ("swing-report-manifest-v1.json", "swing-report-v1.json"):
        assert forced[f"schemas/{schema}"] == f"schemas/{schema}"

    # Use the real build tables in a small project. The custom hook assembles
    # unrelated UI and vendor trees that are not part of this fixture.
    monkeypatch.setenv("HATCH_BUILD_NO_HOOKS", "true")
    source = tmp_path / "source"
    for name in ("pyproject.toml", "README.md", "src/__init__.py", *forced):
        destination = source / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)

    dist = tmp_path / "dist"
    archive = ProjectBuilder(source).build("sdist", dist)
    unpacked = tmp_path / "unpacked"
    with tarfile.open(archive) as sdist:
        sdist.extractall(unpacked, filter="data")
    (project,) = unpacked.iterdir()
    wheel = ProjectBuilder(project).build("wheel", dist)
    with ZipFile(wheel) as package:
        for name, target in forced.items():
            assert package.read(target) == (ROOT / name).read_bytes()
