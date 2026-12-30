"""Check source archive contents, CI bundle enforcement and remote installation.

The packaging test builds a wheel outside the checkout to catch omitted files
(#17965). The install checks cover missing UI bundles and remote bootstraps
that run without a local checkout (#2496).
"""

from __future__ import annotations

import shutil
import tarfile
import tomllib
from pathlib import Path
from zipfile import ZipFile

import pytest
from build import ProjectBuilder

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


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


class TestUIBuildHookMissingDist:
    """UIBuildHook.initialize() must fail loudly when CI is set and ui/dist is absent."""

    def _get_initialize_source(self) -> str:
        return (ROOT / "build_hooks.py").read_text()

    def test_ci_block_raises_when_dist_missing(self) -> None:
        """The CI block in initialize() must raise when dist_dir is absent, not silently return."""
        source = self._get_initialize_source()

        assert '_env_flag("CI")' in source
        assert "if skip_requested and not force_ui_build:" in source
        assert "UI bundle is missing" in source
        assert "raise RuntimeError(msg)" in source

    def test_hatch_sdist_preserves_built_ui_artifacts(self) -> None:
        """The sdist-to-wheel path must carry the prebuilt UI bundle forward."""
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        hatch_build = pyproject["tool"]["hatch"]["build"]

        assert "ui/dist/**/*" in hatch_build.get("include", [])
        assert "ui/dist/**/*" in hatch_build.get("artifacts", [])


class TestInstallShNotLocalInstall:
    """install.sh must not run `pipx install .` or `pip3 install .` as a remote-install script."""

    def _install_sh_source(self) -> str:
        return (ROOT / "install.sh").read_text(encoding="utf-8")

    def test_install_sh_does_not_install_from_dot(self) -> None:
        """install.sh must not use `install .` (current-directory install fails without a checkout)."""
        source = self._install_sh_source()
        for line in source.splitlines():
            stripped = line.strip()
            # Skip commented lines
            if stripped.startswith("#"):
                continue
            # Check for bare `install .` at the end of the install command
            if (
                "pipx install ." in stripped
                or "pip3 install ." in stripped
                or "pip install ." in stripped
            ):
                raise AssertionError(
                    f"install.sh runs a local-checkout install command: {stripped!r}\n"
                    "This fails when the script is run via `curl | bash` without a checkout."
                )

    def test_install_sh_clones_or_uses_remote_url(self) -> None:
        """install.sh must either clone the repo or install from a git/pypi URL."""
        source = self._install_sh_source()
        # At least one of: git clone, pip install git+, pip install from a URL, gh repo clone
        has_remote_install = (
            "git clone" in source
            or "git+https" in source
            or "git+http" in source
            or "git+${REPO_URL}" in source
            or "pipx install git+" in source
            or "pip3 install git+" in source
            or "pip install git+" in source
        )
        assert has_remote_install, (
            "install.sh does not clone the repo or install from a remote URL. "
            "When run via `curl | bash`, there is no local checkout."
        )
