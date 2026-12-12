"""
Stage 2 hygiene test: after the upstream_drift_tools -> sidekick rename,
no src/ or tests/ file (except this one) should import from upstream_drift_tools.

Stage 3 (#6564): the deprecated alias package itself has been removed, so the
directory must no longer exist anywhere in the tree.

Issue: #5619, #6564
"""

import ast
import pathlib

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = pathlib.Path(__file__).parents[3]
DEPRECATED_PACKAGE = "upstream_drift_tools"

DEPRECATED_PACKAGE_DIR = REPO_ROOT / "src" / "shared" / "python" / DEPRECATED_PACKAGE

# Files that may still import the removed name, each for a documented reason.
# The allowlist is shrink-only: test_allowed_import_sites_stay_honest fails if
# an entry stops importing, so a fixed file cannot linger here.
_ALLOWED_IMPORT_SITES = {
    # Deliberately exercises the supported deprecated alias shim to prove the
    # delegation and the deprecation warning still work (Stage 2 window).
    "tests/integration/test_installed_provider_authority.py": (
        "integrates the deprecated alias shim on purpose"
    ),
    # A pinned Tools child copy: matching path in vendor/ud-tools, so this
    # repository must not edit it. The import has to be migrated upstream in
    # D-sorganization/Tools and arrive here through a submodule pin bump.
    "src/shared/python/sidekick/ui/tools_sidebar/data_processor_tab.py": (
        "Tools-owned child copy; fix upstream, not here"
    ),
}


def _is_deprecated_name(dotted: str) -> bool:
    """Return whether a dotted module name is the removed package or a submodule."""
    return dotted.split(".", 1)[0] == DEPRECATED_PACKAGE


def _dotted_name(node: ast.expr) -> str | None:
    """Render a Name/Attribute chain as a dotted string, or None if not static."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _source_imports_deprecated_package(source: str) -> bool:
    """Return whether ``source`` imports the removed package by name.

    Only real import statements (and literal ``import_module``/``__import__``
    calls) count. Comments, docstrings and compatibility-alias registries that
    merely mention the old spelling are not imports and must not fail.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        # An unparseable file cannot execute an import.
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(_is_deprecated_name(alias.name) for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if node.module is not None and _is_deprecated_name(node.module):
                return True
        elif isinstance(node, ast.Call) and _dotted_name(node.func) in {
            "importlib.import_module",
            "__import__",
        }:
            first = node.args[0] if node.args else None
            if (
                isinstance(first, ast.Constant)
                and isinstance(first.value, str)
                and _is_deprecated_name(first.value)
            ):
                return True
    return False


def _find_deprecated_imports(directory: str, ignore_self: bool = False) -> list[str]:
    found_files = []
    dir_path = REPO_ROOT / directory
    for py_file in dir_path.rglob("*.py"):
        relative = py_file.relative_to(REPO_ROOT).as_posix()
        if relative in _ALLOWED_IMPORT_SITES:
            continue
        if ignore_self and py_file.name == "test_no_deprecated_imports.py":
            continue
        try:
            content = py_file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if _source_imports_deprecated_package(content):
            found_files.append(relative)
    return found_files


def test_no_upstream_drift_tools_imports_in_src():
    """After Stage 2, no src/ file should import from upstream_drift_tools."""
    files = _find_deprecated_imports("src")
    assert files == [], f"Found upstream_drift_tools imports in src/: {files}"


def test_no_upstream_drift_tools_imports_in_tests():
    """After Stage 2, no tests/ file (except this hygiene test) should import from upstream_drift_tools."""
    files = _find_deprecated_imports("tests", ignore_self=True)
    assert files == [], f"Found upstream_drift_tools imports in tests/: {files}"


def test_deprecated_alias_package_removed():
    """Stage 3 (#6564): the deprecated alias package must no longer exist."""
    assert not DEPRECATED_PACKAGE_DIR.exists(), (
        "The deprecated upstream_drift_tools/ package still exists at "
        f"{DEPRECATED_PACKAGE_DIR}; migrate remaining imports to sidekick "
        "and delete the directory."
    )


@pytest.mark.parametrize(
    "source",
    [
        "import upstream_drift_tools\n",
        "import upstream_drift_tools.theme\n",
        "from upstream_drift_tools import theme\n",
        "from upstream_drift_tools.theme import tokens\n",
        "import importlib\nimportlib.import_module('upstream_drift_tools')\n",
        "__import__('upstream_drift_tools.theme')\n",
    ],
    ids=[
        "plain-import",
        "submodule-import",
        "from-import",
        "from-submodule-import",
        "import-module",
        "dunder-import",
    ],
)
def test_real_imports_are_flagged(source: str) -> None:
    """Every actual import spelling of the removed package is a violation."""
    assert _source_imports_deprecated_package(source)


@pytest.mark.parametrize(
    "source",
    [
        '"""Logging utilities for upstream_drift_tools."""\n',
        "# upstream_drift_tools was renamed to sidekick.\n",
        'ALIASES = ("shared.python.upstream_drift_tools",)\n',
        "from src.shared.python import sidekick\n",
        "def upstream_drift_tools():\n    return None\n",
    ],
    ids=[
        "docstring-mention",
        "comment-mention",
        "registry-string",
        "unrelated-import",
        "function-name",
    ],
)
def test_mentions_that_are_not_imports_are_clean(source: str) -> None:
    """Comments, docstrings and alias registries are not deprecated imports."""
    assert not _source_imports_deprecated_package(source)


def test_allowed_import_sites_stay_honest() -> None:
    """Every allowlisted file must still import the shim it is allowed to exercise."""
    for relative, reason in _ALLOWED_IMPORT_SITES.items():
        source = (REPO_ROOT / relative).read_text(encoding="utf-8")
        assert _source_imports_deprecated_package(source), (
            f"{relative} ({reason}) no longer imports upstream_drift_tools; "
            "remove it from _ALLOWED_IMPORT_SITES (the allowlist is shrink-only)."
        )
