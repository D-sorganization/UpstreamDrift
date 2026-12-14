"""Rename-prep ledger for the #16383 *configuration* surface (``pyproject.toml``).

#16383 renames the import root ``src`` to ``upstream_drift`` after the v3.0-rc
freeze, so nothing here renames anything. ``package_root_refs`` measures the
module-identity strings inside ``.py`` files; this ledger covers the surface that
scanner cannot see -- the build, packaging, lint, type and test pins declared in
``pyproject.toml``. Those are the sites whose failure mode is silent: a stale
``[project.scripts]`` value builds and installs fine and only raises
``ModuleNotFoundError`` when a user runs the command; a stale
``tool.mypy.overrides.module`` pattern quietly stops type-checking a subtree; a
stale ``pythonpath``/``testpaths`` entry quietly collects zero tests.

The ledger is keyed by *config surface*, not by site count, so ordinary work
(adding a tool, adding an exclusion) stays green while a brand-new surface that
carries the root -- or a shape the rename pass would mishandle -- fails closed and
forces a written ruling.
"""

from __future__ import annotations

import tomllib
from collections import Counter
from typing import Any

import pytest

from scripts.packaging.package_root_config_refs import (
    ENTRY_POINT,
    GLOB,
    MODULE_PATTERN,
    PATH,
    UNRULED,
    scan_config_document,
    scan_pyproject,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def scan(document: str, root: str = "src") -> list[tuple[str, str, bool]]:
    """Return ``(location, family, is_key)`` for every root site in a TOML snippet."""
    return [
        (ref.location, ref.family, ref.is_key)
        for ref in scan_config_document(tomllib.loads(document), root=root)
    ]


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        pytest.param(
            '[project.scripts]\nud-sim = "src.sim_run.cli:main"\n',
            [("project.scripts.ud-sim", ENTRY_POINT, False)],
            id="console-script",
        ),
        pytest.param(
            '[project.entry-points."upstream_drift.embeddable_tools"]\n'
            'sidekick = "src.tools.sidekick._embed_adapter"\n',
            [
                (
                    "project.entry-points.upstream_drift.embeddable_tools.sidekick",
                    ENTRY_POINT,
                    False,
                )
            ],
            id="entry-point-group",
        ),
        pytest.param(
            "[[tool.mypy.overrides]]\n"
            'module = ["src.shared.python.spatial_algebra.*"]\n',
            [("tool.mypy.overrides[0].module[0]", MODULE_PATTERN, False)],
            id="mypy-module-pattern",
        ),
        pytest.param(
            '[tool.pytest.ini_options]\npythonpath = ["src", "src/shared/python"]\n',
            [
                ("tool.pytest.ini_options.pythonpath[0]", PATH, False),
                ("tool.pytest.ini_options.pythonpath[1]", PATH, False),
            ],
            id="pytest-pythonpath",
        ),
        pytest.param(
            '[tool.hatch.build]\ninclude = ["src/**/*"]\n',
            [("tool.hatch.build.include[0]", GLOB, False)],
            id="build-glob",
        ),
        pytest.param(
            '[tool.ruff.lint.per-file-ignores]\n"src/shared/python/**" = ["BLE001"]\n',
            [("tool.ruff.lint.per-file-ignores.src/shared/python/**", GLOB, True)],
            id="rooted-table-key",
        ),
    ],
)
def test_each_governed_surface_reports_its_family(
    document: str, expected: list[tuple[str, str, bool]]
) -> None:
    assert scan(document) == expected


def test_a_surface_without_a_ruling_fails_closed() -> None:
    """An unruled config surface is exactly what a rename pass would silently miss."""
    assert scan('[tool.brand_new_gate]\ninputs = ["src/data/session.c3d"]\n') == [
        ("tool.brand_new_gate.inputs[0]", UNRULED, False)
    ]
    assert scan('[tool.brand_new_gate]\n"src/data/x.csv" = true\n') == [
        ("tool.brand_new_gate.src/data/x.csv", UNRULED, True)
    ]


def test_shape_contradicting_the_surface_is_unruled() -> None:
    """A dotted module in a path surface (or vice versa) needs a human ruling."""
    assert scan('[tool.pytest.ini_options]\npythonpath = ["src.shared.python"]\n') == [
        ("tool.pytest.ini_options.pythonpath[0]", UNRULED, False)
    ]
    assert scan('[project.scripts]\nud = "src/tools/launcher.py"\n') == [
        ("project.scripts.ud", UNRULED, False)
    ]


def test_foreign_and_prose_mentions_are_not_rename_sites() -> None:
    """Only a string *rooted* at the package root is a site.

    ``vendor/ud-tools/src/shared/python`` is the pinned Tools tree's own ``src``
    root, which #16383 must leave alone; renaming it would break the vendor seam.
    """
    document = (
        "[tool.pytest.ini_options]\n"
        'pythonpath = ["vendor/ud-tools/src/shared/python", "./src", "mysrc/x",\n'
        '    "the src/shared/python child copy", "upstream_drift"]\n'
    )
    assert scan(document) == []


def test_only_the_leading_segment_is_the_package_root() -> None:
    """Engine trees contain their *own* nested ``src`` directories that survive."""
    dotted = scan('[project.scripts]\nud = "src.engines.drake.python.src.cli:main"\n')
    slashed = scan('[tool.mypy]\nexclude = ["src/engines/drake/python/src/"]\n')
    assert [family for _, family, _ in (dotted + slashed)] == [ENTRY_POINT, PATH]


def test_bare_root_key_is_an_option_name_not_a_path() -> None:
    """A table key spelled exactly like the root is a setting name, not a path.

    ``[tool.ruff] src`` and ``[tool.ruff.lint.per-file-ignores] src`` are option
    names that never move with the package; a bare *value* ``"src"`` does move.
    """
    assert scan('[tool.ruff]\nsrc = ["src"]\n') == [("tool.ruff.src[0]", PATH, False)]
    assert scan('[tool.ruff.lint.per-file-ignores]\nsrc = ["T201"]\n') == []


def test_non_string_scalars_and_empty_documents_carry_no_sites() -> None:
    assert scan("") == []
    assert scan('[tool.ruff]\nsrc = ["src", 3, true]\nexclude = { x = 1 }\n') == [
        ("tool.ruff.src[0]", PATH, False)
    ]


def test_the_ledger_scans_a_half_migrated_tree() -> None:
    """The same scan verifies the rename afterwards, under the new root."""
    document = '[tool.pytest.ini_options]\npythonpath = ["src", "upstream_drift"]\n'
    assert scan(document, root="upstream_drift") == [
        ("tool.pytest.ini_options.pythonpath[1]", PATH, False)
    ]


@pytest.fixture(scope="module")
def repo_refs() -> list[Any]:
    return list(scan_pyproject())


def test_repo_pyproject_leaves_no_surface_unruled(repo_refs: list[Any]) -> None:
    """Every root-carrying config site in the shipped ``pyproject.toml`` is ruled."""
    unruled = [
        f"  {ref.location} = {ref.value!r}"
        for ref in repo_refs
        if ref.family == UNRULED
    ]
    assert not unruled, (
        "pyproject.toml gained a package-root site in a config surface that the "
        "rename ledger has no ruling for. Rule it in "
        "scripts/packaging/package_root_config_refs.py (GOVERNED / "
        "ENTRY_POINT_RULINGS) or move the setting -- otherwise the #16383 pass "
        "would silently skip it:\n" + "\n".join(unruled)
    )


def test_repo_pyproject_covers_every_rename_surface(repo_refs: list[Any]) -> None:
    """The ruled surfaces are a closed list; a new or vanished one needs a ruling.

    Counting *surfaces* rather than sites keeps ordinary PRs (a new embed tool, a
    new mypy exclusion) green, while still pinning the full inventory the rename
    pass has to clear -- and forcing this ledger to be updated when it does.
    """
    assert {ref.ruling for ref in repo_refs if ref.family != UNRULED} == {
        "project.entry-points",
        "project.scripts",
        "tool.coverage.run.omit",
        "tool.coverage.run.source",
        "tool.hatch.build.exclude",
        "tool.hatch.build.include",
        "tool.hatch.build.targets.wheel.packages",
        "tool.mypy.exclude",
        "tool.mypy.overrides.module",
        "tool.pytest.ini_options.pythonpath",
        "tool.pytest.ini_options.testpaths",
        "tool.ruff.exclude",
        "tool.ruff.lint.per-file-ignores",
        "tool.ruff.src",
    }


def test_repo_pyproject_ledger_is_alive(repo_refs: list[Any]) -> None:
    """A scanner that finds nothing would pass every assertion above vacuously."""
    counts = Counter(ref.family for ref in repo_refs)
    for family in (ENTRY_POINT, MODULE_PATTERN, PATH, GLOB):
        assert counts[family] > 0, (family, dict(counts))
    keyed = [ref for ref in repo_refs if ref.is_key]
    assert {ref.ruling for ref in keyed} == {"tool.ruff.lint.per-file-ignores"}
