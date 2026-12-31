"""The report's runtime imports are declared outside the dev extra (#18229)."""

from pathlib import Path
import re

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # type: ignore[no-redef]

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
PYPROJECT = Path(__file__).resolve().parents[4] / "pyproject.toml"


def _names(requirements: list[str]) -> set[str]:
    return {re.split(r"[<>=!~\[ ;]", entry)[0].lower() for entry in requirements}


@pytest.mark.parametrize("package", ["jsonschema", "pyarrow", "pandas", "numpy"])
def test_an_install_of_the_report_has_what_it_imports(package: str) -> None:
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    extra = project["optional-dependencies"].get("swing-report", [])
    assert package in _names(project["dependencies"] + extra)
