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


# --- #17354: real-Qt test modules must not break scheduled collection -------
#
# Evidence: scheduled Heavy Integration run 50568960667 (2026-12-20) and ten
# consecutive predecessors were interrupted with "67 errors during collection"
# (pytest exit code 2). Every failing import is a test module that needs the
# real PyQt6 / pytest-qt stack at module-import time while the scheduled venvs
# document these as optional extras (``gui``/``gui-tools`` in pyproject.toml).
# The mapping below is taken verbatim from the run log's
# ``E   ModuleNotFoundError: No module named '<name>'`` lines.

_GUI_TESTS_NEEDING_PYQT6_QTTEST = (
    "tests/engines/golf_suite_launcher/test_gui_e2e_15522.py",
    "tests/engines/myosuite_gui/test_gui_e2e_15522.py",
    "tests/engines/pinocchio_golf_gui/test_gui_e2e_15522.py",
    "tests/launchers/exercise_e2e/test_gui_e2e_15522.py",
    "tests/launchers/golf_suite_e2e/test_gui_e2e_15522.py",
    "tests/launchers/swing_objective_e2e/test_gui_e2e_15522.py",
    "tests/launchers/test_startup_session.py",
    "tests/tools/anatomical_event_table/test_gui_e2e_15522.py",
    "tests/tools/ball_flight_gui/test_gui_e2e_15522.py",
    "tests/tools/bunker_shot_gui/test_gui_e2e_15522.py",
    "tests/tools/capture_rig/test_camera_setup_actions.py",
    "tests/tools/capture_rig/test_camera_setup_dialog.py",
    "tests/tools/capture_rig/test_coaching_dialog.py",
    "tests/tools/capture_rig/test_gui_e2e_15522.py",
    "tests/tools/capture_rig/test_guided_capture_acceptance.py",
    "tests/tools/capture_rig/test_reference_library_dialog.py",
    "tests/tools/capture_rig/test_wizard_actions.py",
    "tests/tools/grip_wrench_plots/test_gui_e2e_15522.py",
    "tests/tools/ground_reaction_plots/test_gui_e2e_15522.py",
    "tests/tools/impact_parameters_panel/test_gui_e2e_15522.py",
    "tests/tools/model_explorer/test_gui_e2e_15522.py",
    "tests/tools/motion_matching/test_motion_matching_gui_e2e_15522.py",
    "tests/tools/pose_subscriber_demo/test_pose_subscriber_gui_e2e_15522.py",
    "tests/tools/putting_analytics_gui/test_gui_e2e_15522.py",
    "tests/tools/shadow_tracker/test_shadow_tracker_qtest_e2e.py",
    "tests/tools/shot_pattern_analysis/test_gui_e2e_15522.py",
    "tests/tools/swing_flight_pipeline/test_gui_e2e_15522.py",
    "tests/ui/engines/opensim/test_opensim_gui_e2e_15522.py",
    "tests/ui/explorer/test_best_match_feature_row.py",
    "tests/ui/tools/launch_monitor/test_launch_monitor_gui_e2e_15522.py",
)

_GUI_TESTS_NEEDING_PYQT6_QTSVG = (
    "tests/heavy_integration/test_phase1_security_integration.py",
    "tests/integration/test_phase1_security_integration.py",
    "tests/launchers/test_golf_launcher.py",
    "tests/launchers/test_golf_launcher_startup_timeout.py",
    "tests/launchers/test_launcher_dialogs.py",
    "tests/launchers/test_launcher_orchestrator.py",
    "tests/launchers/test_matlab_suite_dialog.py",
    "tests/launchers/test_settings_dialog.py",
    "tests/launchers/test_settings_dialog_decomposition.py",
    "tests/launchers/test_workspace_tabs.py",
)

_GUI_TESTS_NEEDING_PYQT6_CORE = (
    "tests/unit/launcher/test_custom_title_bar_drag.py",
    "tests/unit/launcher/test_layout_hierarchy.py",
    "tests/unit/launcher/test_sidebar_icons.py",
    "tests/unit/launcher/test_sidekick_not_floating.py",
    "tests/unit/launcher/test_sidekick_startup_coordination.py",
    "tests/unit/launcher/test_sidekick_tab_dispatch.py",
    "tests/unit/launchers/test_animated_components.py",
    "tests/unit/launchers/test_custom_title_bar.py",
    "tests/unit/launchers/test_dbc_dry_contracts.py",
    "tests/unit/launchers/test_engine_status_reset_12962.py",
    "tests/unit/launchers/test_frameless_window.py",
    "tests/unit/launchers/test_launcher_robustness_12886.py",
    "tests/unit/launchers/test_launcher_sidebar_resizing.py",
    "tests/unit/launchers/test_model_card_skeleton.py",
    "tests/unit/pendulum_simulator/test_responsive.py",
    "tests/unit/plot_style/widgets/test_color_picker.py",
    "tests/unit/plot_style/widgets/test_colormap_picker.py",
    "tests/unit/plot_style/widgets/test_data_channel_editor.py",
    "tests/unit/plot_style/widgets/test_marker_style_picker.py",
    "tests/unit/shared_python/test_advanced_analysis_features.py",
    "tests/unit/shared_python/test_dashboard_advanced_analysis.py",
    "tests/unit/shared_python/test_launcher_integration.py",
    "tests/unit/sidekick/test_ui_modules_importable.py",
    "tests/unit/sidekick/test_unit_preferences_manager.py",
)

_GUI_TESTS_NEEDING_PYTESTQT = (
    "tests/tools/capture_rig/test_simple_panel.py",
    "tests/tools/capture_rig/test_simple_steps.py",
)

# (module whose absence makes the paths uncollectable, paths) as observed in
# run 50568960667. The gate module names are dotted deliberately: bare
# top-level names (``PyQt6``, ``pytestqt``) make ``find_spec`` return None
# instead of raising when absent, which the #8006 resolvable-guard in this
# module treats as a misspelled rule.
_GUI_COLLECTION_GATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("PyQt6.QtTest", _GUI_TESTS_NEEDING_PYQT6_QTTEST),
    ("PyQt6.QtSvg", _GUI_TESTS_NEEDING_PYQT6_QTSVG),
    ("PyQt6.QtCore", _GUI_TESTS_NEEDING_PYQT6_CORE),
    ("pytestqt.qtbot", _GUI_TESTS_NEEDING_PYTESTQT),
)

_ALL_EVIDENCED_GUI_TESTS = tuple(
    path for _gate, paths in _GUI_COLLECTION_GATES for path in paths
)


def _missing(module_name: str) -> object:
    """Build an availability probe where only ``module_name`` is missing."""

    def _available(name: str) -> bool:
        return name != module_name

    return _available


@pytest.mark.parametrize(("gate_module", "paths"), _GUI_COLLECTION_GATES)
def test_gui_tests_are_ignored_when_their_real_gui_requirement_is_missing(
    gate_module: str, paths: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Modules that import the real Qt stack at collection time must be ignored,
    not errored, when that optional extra is absent (#17354)."""
    import tests.conftest as conftest

    monkeypatch.setattr(conftest, "_module_available", _missing(gate_module))
    for path in paths:
        assert conftest._should_ignore_optional_collection_path(path) is True, (
            f"{path} would raise a collection error without {gate_module}; it "
            "needs an optional-collection rule (#17354)."
        )


def test_gui_tests_stay_collectable_with_the_full_gui_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With every GUI extra present (documented ``gui-tools`` configuration) none
    of the guarded tests may be silently dropped (#8006)."""
    import tests.conftest as conftest

    monkeypatch.setattr(conftest, "_module_available", lambda name: True)
    for path in _ALL_EVIDENCED_GUI_TESTS:
        assert conftest._should_ignore_optional_collection_path(path) is False, (
            f"{path} is ignored even though the full GUI stack is importable; "
            "the guard deletes tests in a configuration where they can run."
        )


def test_shared_path_keeps_later_rules_when_first_rule_is_satisfied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A path guarded by two rules is ignored when either requirement is missing.

    ``tests/unit/sidekick/test_ui_modules_importable.py`` is already guarded by
    the process-calculator rule; when that anchor is importable but real Qt is
    not, the GUI rule must still apply (first-match-wins made the second rule
    dead code before #17354).
    """
    import tests.conftest as conftest

    monkeypatch.setattr(conftest, "_module_available", _missing("PyQt6.QtCore"))
    assert (
        conftest._should_ignore_optional_collection_path(
            "tests/unit/sidekick/test_ui_modules_importable.py"
        )
        is True
    )


@pytest.mark.parametrize(
    "gate_module",
    [gate for gate, _paths in _GUI_COLLECTION_GATES],
)
def test_gui_rules_do_not_capture_unrelated_paths(
    gate_module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing GUI extras must never ignore non-GUI test modules."""
    import tests.conftest as conftest

    monkeypatch.setattr(conftest, "_module_available", _missing(gate_module))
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
