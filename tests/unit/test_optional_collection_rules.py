"""Meta-tests for the conftest optional-collection allowlist.

``tests/conftest.py`` can silently drop whole test files via
``pytest_ignore_collect`` when a named module is unavailable. That is legitimate
for genuinely optional stacks, but three of the rules named modules that do not
exist in *any* supported configuration, so 20 tests had never run and could
never run — with no skip entry, no summary count and no CI signal (#8006).

These tests make an unsatisfiable rule fail the build instead of deleting tests.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

import tests.conftest as conftest
from tests.conftest import _OPTIONAL_COLLECTION_RULES

REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.unit


def _module_is_resolvable(name: str) -> bool:
    """True if ``name`` can be located on the current import path."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        # A parent package that itself fails to import still means the guarded
        # stack is genuinely absent rather than misnamed.
        return True


def _rule_targets() -> list[tuple[str, str]]:
    """(rule path suffix, module name) for every module named by a rule."""
    targets: list[tuple[str, str]] = []
    for rule in _OPTIONAL_COLLECTION_RULES:
        label = rule.path_suffixes[0]
        targets += [(label, module) for module in rule.modules]
        targets += [(label, module) for module, _symbol in rule.symbols]
    return targets


def test_every_guarded_module_is_resolvable() -> None:
    """A guard must protect an *optional* stack, not a misspelled or dead name."""
    unresolvable = [
        (label, module)
        for label, module in _rule_targets()
        if not _module_is_resolvable(module)
    ]

    assert not unresolvable, (
        "Optional-collection rules name modules that cannot be located in this "
        "configuration. A rule like this does not tolerate a missing extra -- it "
        "permanently deletes the guarded tests with no skip entry (#8006). Fix "
        "the import or delete the rule:\n"
        + "\n".join(f"  {label}: {module}" for label, module in unresolvable)
    )


def test_every_guarded_path_exists() -> None:
    """A rule pointing at a deleted path is dead configuration."""
    missing = [
        suffix
        for rule in _OPTIONAL_COLLECTION_RULES
        for suffix in rule.path_suffixes
        if not (REPO_ROOT / suffix).exists()
    ]
    assert not missing, (
        f"Optional-collection rules reference paths that no longer exist: {missing}"
    )


@pytest.mark.parametrize(
    "path",
    [
        "tests/unit/test_start_api_server.py",
        "tests/unit/test_c3d_export_features.py",
    ],
)
def test_previously_hidden_files_are_collectable(path: str) -> None:
    """The files un-hidden by #8006 must stay importable."""
    target = REPO_ROOT / path
    assert target.is_file(), f"{path} is missing"

    suffixes = {
        suffix for rule in _OPTIONAL_COLLECTION_RULES for suffix in rule.path_suffixes
    }
    assert path not in suffixes, (
        f"{path} was re-added to the optional-collection allowlist; it imports "
        "modules that are present in the default configuration and must be "
        "collected (#8006)."
    )


# --- #17354: real-Qt test modules must not abort scheduled collection ---------
#
# Evidence (scheduled Heavy Integration run 50568960667, 2026-12-20, and ten
# consecutive predecessors): "Interrupted: 67 errors during collection"
# (pytest exit code 2). The scheduled venvs document PyQt6/pytest-qt as
# optional extras (``gui``/``gui-tools``), yet 66 test modules import the real
# Qt stack at module-import time. Two failure states appear in the run log:
#   * "No module named 'PyQt6.QtTest'; 'PyQt6' is not a package" — while the
#     repo-root conftest MagicMock stub is installed (MagicMock blocks
#     dunder-attribute access, so the stub has no ``__path__``);
#   * "No module named 'PyQt6'" — after
#     ``tests/unit/launcher/chat_history/conftest.py`` pops the MagicMock
#     entries for its own real-Qt restore and the restore then fails.
# Both states make every dotted gate module below unresolvable, so
# ``pytest_ignore_collect`` can drop exactly these paths (#8006 keeps them
# collectable wherever the extras are importable).

_GUI_GATE_MODULES = ("PyQt6.QtTest", "PyQt6.QtSvg", "PyQt6.QtCore", "pytestqt.qtbot")


def _gui_paths_by_gate() -> dict[str, tuple[str, ...]]:
    """Gate module -> guarded paths, read from the live conftest rules."""
    mapping: dict[str, tuple[str, ...]] = {}
    for rule in _OPTIONAL_COLLECTION_RULES:
        if rule.modules and rule.modules[0] in _GUI_GATE_MODULES:
            mapping[rule.modules[0]] = tuple(rule.path_suffixes)
    return mapping


def _missing(module_name: str):
    """Availability probe where only ``module_name`` is missing."""

    def _available(name: str) -> bool:
        return name != module_name

    return _available


def test_gui_gates_are_registered() -> None:
    """Each scheduled-run GUI gate maps to at least one guarded path list."""
    mapping = _gui_paths_by_gate()
    assert set(mapping) == set(_GUI_GATE_MODULES), (
        "expected one optional-collection rule per gate module named by run "
        f"50568960667; found {sorted(mapping)}"
    )
    assert sum(len(paths) for paths in mapping.values()) == 66, (
        "the guarded GUI paths must cover all 66 erroring modules from the "
        "scheduled run log"
    )


@pytest.mark.parametrize("gate", _GUI_GATE_MODULES)
def test_gui_paths_are_ignored_when_their_real_gui_requirement_is_missing(
    gate: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Modules that import the real Qt stack must be ignored, not errored,
    when that optional extra is absent (#17354)."""
    mapping = _gui_paths_by_gate()
    assert gate in mapping, f"no optional-collection rule is gated on {gate!r}"
    monkeypatch.setattr(conftest, "_module_available", _missing(gate))
    for path in mapping[gate]:
        assert conftest._should_ignore_optional_collection_path(path) is True, (
            f"{path} would raise a collection error without {gate}; it needs "
            "an optional-collection rule (#17354)."
        )


def test_gui_tests_stay_collectable_with_the_full_gui_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With every GUI extra importable (documented ``gui-tools`` configuration)
    none of the guarded tests may be silently dropped (#8006)."""
    monkeypatch.setattr(conftest, "_module_available", lambda name: True)
    monkeypatch.setattr(conftest, "_symbol_available", lambda module, symbol: True)
    guarded = {path for paths in _gui_paths_by_gate().values() for path in paths}
    assert guarded, "no GUI-guarded paths registered yet (#17354)"
    for path in guarded:
        assert conftest._should_ignore_optional_collection_path(path) is False, (
            f"{path} is ignored even though the full GUI stack is importable; "
            "the guard deletes tests in a configuration where they can run."
        )


def test_shared_path_keeps_later_rules_when_first_rule_is_satisfied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A path guarded by two rules is ignored when either requirement is missing.

    ``tests/unit/sidekick/test_ui_modules_importable.py`` is guarded both by the
    process-calculator rule and by the #17354 ``PyQt6.QtCore`` gate. With the
    calculator anchor importable but real Qt absent, the GUI rule must still
    apply; returning on the first path match makes it dead configuration.
    """
    shared = "tests/unit/sidekick/test_ui_modules_importable.py"
    monkeypatch.setattr(conftest, "_module_available", _missing("PyQt6.QtCore"))
    assert conftest._should_ignore_optional_collection_path(shared) is True


@pytest.mark.parametrize("gate", _GUI_GATE_MODULES)
def test_gui_rules_do_not_capture_unrelated_paths(
    gate: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing GUI extras must never ignore non-GUI test modules."""
    monkeypatch.setattr(conftest, "_module_available", _missing(gate))
    for path in (
        "tests/unit/ci/test_scheduled_failure_streak.py",
        "tests/unit/test_optional_collection_rules.py",
        "scripts/ci/check_scheduled_failure_streak.py",
    ):
        assert conftest._should_ignore_optional_collection_path(path) is False


@pytest.mark.timeout(600)
def test_collection_survives_scheduled_ci_gui_absence(tmp_path: Path) -> None:
    """End-to-end: replicate the scheduled Heavy lane (no PyQt6, no pytest-qt).

    Under the same conditions run 50568960667 aborted with "67 errors during
    collection" (pytest exit code 2). The two GUI targets are directories
    because scheduled lanes recurse them and they reproduce the two distinct
    error states; ``tests/unit/ci`` is a non-GUI control that must still be
    collected.
    """
    blocker = tmp_path / "ud_gui_absent.py"
    blocker.write_text(
        '"""Plugin that hides the optional GUI stack, as the scheduled lanes '
        'do."""\n'
        "import sys\n\n\n"
        "class _BlockGui:\n"
        '    NAMES = ("PyQt6", "pytestqt")\n\n'
        "    def find_spec(self, fullname, path=None, target=None):\n"
        '        if fullname.split(".")[0] in self.NAMES:\n'
        "            raise ModuleNotFoundError(\n"
        "                f'No module named {fullname!r}', name=fullname\n"
        "            )\n"
        "        return None\n\n\n"
        "sys.meta_path.insert(0, _BlockGui())\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{tmp_path}{os.pathsep}{existing}" if existing else str(tmp_path)
    )
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env["MPLBACKEND"] = "Agg"
    targets = [
        "tests/engines/golf_suite_launcher",  # stub-state PyQt6.QtTest errors
        "tests/unit/launcher",  # post-chat_history-pop bare-PyQt6 errors
        "tests/unit/ci",  # non-GUI control
    ]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            # The scheduled venvs do not ship pytest-qt, so its pytest11
            # entry point never loads there; suppress it locally to match.
            "-p",
            "no:pytest-qt",
            "-p",
            "ud_gui_absent",
            *targets,
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=560,
    )
    output = proc.stdout + proc.stderr
    assert "errors during collection" not in output, output[-4000:]
    assert "ERROR collecting" not in output, output[-4000:]
    assert proc.returncode == 0, output[-4000:]
    normalized = output.replace("\\", "/").lower()
    # The gate's own skip warning is positive proof each rule fired in the
    # subprocess (an ignored path is never imported, so no collection error).
    # The warning prints the absolute normalized path, so match the suffix.
    assert (
        "tests/engines/golf_suite_launcher/test_gui_e2e_15522.py because "
        "required optional imports are missing"
    ) in normalized, "the QtTest-gated module was not ignored by the #17354 rule"
    assert (
        "tests/unit/launcher/test_custom_title_bar_drag.py because "
        "required optional imports are missing"
    ) in normalized, "the bare-PyQt6-gated module was not ignored by the #17354 rule"
    assert "tests/unit/ci/" in normalized, (
        "the non-GUI control must still be collected when GUI extras are absent"
    )
