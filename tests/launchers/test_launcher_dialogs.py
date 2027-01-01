"""Tests for launcher_dialogs.py."""

import importlib
import sys
from collections.abc import Iterator
from pathlib import Path  # noqa: E402
from unittest.mock import MagicMock, patch  # noqa: E402

import pytest  # noqa: E402
from PyQt6.QtWidgets import QMainWindow  # noqa: E402
from src.launchers import wsl_probe  # noqa: E402
from src.launchers.launcher_dialogs import DialogsManager  # noqa: E402

pytestmark = pytest.mark.unit

_SHARED_PYTHON = "src.shared.python"
_GUI_PKG = f"{_SHARED_PYTHON}.gui_pkg"
_HELP_SYSTEM = f"{_GUI_PKG}.help_system"
_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _lend_gui_pkg_to_shared_python_stand_in(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Let the help-dialog test patch ``gui_pkg.help_system`` in any collection order.

    Collecting ``src/shared/python/ai/tests/test_access_policy.py`` leaves a bare
    ``ModuleType`` as ``src.shared.python``, so ``patch`` walks to
    ``shared.python.gui_pkg`` and finds no such attribute, even though the real
    submodule is importable through the stand-in's ``__path__``. Lend the
    stand-in that attribute for one test.

    Postcondition: the lent export and any submodule this test was first to load
    are withdrawn, so neither reaches the tests of another module.
    """
    package = importlib.import_module(_SHARED_PYTHON)
    if package.__spec__ is None:
        monkeypatch.setattr(package, "SUITE_ROOT", _REPO_ROOT, raising=False)
    already_loaded = _GUI_PKG in sys.modules
    gui_pkg = importlib.import_module(_GUI_PKG)
    importlib.import_module(_HELP_SYSTEM)
    if "gui_pkg" not in vars(package):
        monkeypatch.setattr(package, "gui_pkg", gui_pkg, raising=False)
    yield
    if already_loaded:
        return
    for name in list(sys.modules):
        if name == _GUI_PKG or name.startswith(f"{_GUI_PKG}."):
            del sys.modules[name]
    vars(package).pop("gui_pkg", None)


@pytest.fixture(autouse=True)
def _clean_wsl_cache():
    import importlib

    _ld = importlib.import_module("src.launchers.launcher_dialogs")
    _ld.wsl_probe.reset_wsl_probe_cache()
    wsl_probe.reset_wsl_probe_cache()
    yield
    _ld.wsl_probe.reset_wsl_probe_cache()
    wsl_probe.reset_wsl_probe_cache()


from typing import Any


class DummyLauncher(QMainWindow):
    def __getattr__(self, name: str) -> Any:
        for mgr_name in ("manager", "dialogs_manager"):
            if mgr_name in self.__dict__:
                manager = self.__dict__[mgr_name]
                if name in manager.__dict__ or hasattr(type(manager), name):
                    attr = getattr(manager, name)
                    import types

                    if isinstance(attr, types.MethodType):
                        return types.MethodType(attr.__func__, self)
                    return attr
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )

    def __delattr__(self, name: str) -> None:
        for mgr_name in ("manager", "dialogs_manager"):
            if mgr_name in self.__dict__:
                manager = self.__dict__[mgr_name]
                if name in manager.__dict__:
                    delattr(manager, name)
                    return
        super().__delattr__(name)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Resolve the module at construction time: earlier tests in the same
        # xdist worker can leave sys.modules holding a different instance of
        # launcher_dialogs than the file-level import captured, and patches
        # in the tests below target the live module.
        import importlib

        _ld = importlib.import_module("src.launchers.launcher_dialogs")
        self.manager = _ld.DialogsManager(self)

        self.available_models = {"m1": "model1"}
        self.model_order = ["m1"]
        self.model_cards = {}
        self.selected_model = None
        self.docker_available = True
        self.registry = None
        self.toast_manager = None

        # Fake attributes for tests
        self.btn_ai = MagicMock()
        self.content_splitter = MagicMock()
        self.ai_panel = MagicMock()
        self.btn_customize_tiles = MagicMock()
        self.layout_manager = MagicMock()
        self.chk_wsl = MagicMock()
        self.chk_docker = MagicMock()
        self.lbl_execution_mode = MagicMock()
        self.update_launch_button = MagicMock()


@pytest.fixture
def launcher(qapp) -> DummyLauncher:
    return DummyLauncher()


@pytest.fixture(autouse=True)
def _clean_wsl_probe_cache():
    """Isolate the process-lifetime WSL probe cache from other test files.

    Launcher-construction tests elsewhere in the suite exercise the real
    checkbox handler and store a probe result; without this reset the
    "uncached" path here is unreachable and the cached-path assertions see
    someone else's result (CI-only, worker-order dependent).
    """
    import importlib

    _ld = importlib.import_module("src.launchers.launcher_dialogs")
    _ld.wsl_probe.reset_wsl_probe_cache()
    wsl_probe.reset_wsl_probe_cache()
    yield
    _ld.wsl_probe.reset_wsl_probe_cache()
    wsl_probe.reset_wsl_probe_cache()


@patch("src.launchers.launcher_dialogs.UI_COMPONENTS_AVAILABLE", True)
@patch("src.shared.python.ui.toast.ToastManager")
def test_init_ui_components_true(mock_toast, launcher) -> None:
    with patch.object(launcher, "_setup_keyboard_shortcuts") as mock_setup:
        launcher._init_ui_components()
        mock_toast.assert_called_once_with(launcher)
        mock_setup.assert_called_once()
        assert launcher.toast_manager is not None


@patch("src.launchers.launcher_dialogs.UI_COMPONENTS_AVAILABLE", False)
def test_init_ui_components_false(launcher) -> None:
    launcher._init_ui_components()
    assert launcher.toast_manager is None


def test_setup_keyboard_shortcuts(launcher) -> None:
    created_shortcuts: list[MagicMock] = []

    def make_shortcut(*args, **kwargs):
        sc = MagicMock()
        created_shortcuts.append(sc)
        return sc

    with patch(
        "src.launchers.launcher_dialogs.QShortcut", side_effect=make_shortcut
    ) as mock_shortcut:
        launcher._setup_keyboard_shortcuts()
        assert mock_shortcut.call_count >= 4
        # Every created shortcut must have a non-empty, human-readable objectName set
        for sc in created_shortcuts:
            assert sc.setObjectName.called
            name_arg = sc.setObjectName.call_args[0][0]
            assert name_arg and name_arg != "(shortcut)"


@patch("src.launchers.launcher_dialogs.HELP_SYSTEM_AVAILABLE", True)
def test_show_help_dialog_true(launcher) -> None:
    with patch("src.shared.python.gui_pkg.help_system.HelpDialog") as mock_dialog:
        instance = MagicMock()
        mock_dialog.return_value = instance
        launcher._show_help_dialog("topic")
        mock_dialog.assert_called_once_with(launcher, initial_topic="topic")
        instance.exec.assert_called_once()


@patch("src.launchers.launcher_dialogs.HELP_SYSTEM_AVAILABLE", False)
def test_show_help_dialog_false(launcher) -> None:
    with patch("src.launchers.ui_components.HelpDialog") as mock_dialog:
        instance = MagicMock()
        mock_dialog.return_value = instance
        launcher._show_help_dialog()
        mock_dialog.assert_called_once_with(launcher)
        instance.exec.assert_called_once()


@patch("src.shared.python.ui.qt.widgets.document_reader.show_document")
def test_open_project_map_exists(mock_show, launcher) -> None:
    with patch("src.launchers.launcher_dialogs.Path.exists", return_value=True):
        launcher._open_project_map()
        mock_show.assert_called_once()


@patch("src.launchers.launcher_dialogs.QMessageBox.warning")
def test_open_project_map_not_exists(mock_warning, launcher) -> None:
    with patch("src.launchers.launcher_dialogs.Path.exists", return_value=False):
        launcher._open_project_map()
        mock_warning.assert_called_once()


@patch("src.launchers.launcher_dialogs.QMessageBox.about")
def test_show_about_dialog(mock_about, launcher) -> None:
    launcher._show_about_dialog()
    mock_about.assert_called_once()


def test_show_shortcuts_modal(launcher) -> None:
    with patch(
        "src.launchers.launcher_dialogs.show_keyboard_shortcuts_modal"
    ) as mock_modal:
        launcher._show_shortcuts_modal()
        mock_modal.assert_called_once_with(launcher)


def test_show_shortcuts_overlay(launcher) -> None:
    with patch(
        "src.launchers.launcher_dialogs.show_keyboard_shortcuts_modal"
    ) as mock_modal:
        launcher._show_shortcuts_overlay()
        mock_modal.assert_called_once_with(launcher)


@patch("src.launchers.launcher_dialogs.UI_COMPONENTS_AVAILABLE", True)
def test_show_preferences(launcher) -> None:
    with patch.object(launcher, "_open_settings") as mock_open:
        launcher._show_preferences()
        mock_open.assert_called_once_with(tab=4)


def test_show_toast(launcher) -> None:
    launcher.toast_manager = MagicMock()
    launcher.show_toast("msg", "success")
    launcher.toast_manager.show_success.assert_called_with("msg")

    launcher.show_toast("msg", "error")
    launcher.toast_manager.show_error.assert_called_with("msg")

    launcher.show_toast("msg", "warning")
    launcher.toast_manager.show_warning.assert_called_with("msg")

    launcher.show_toast("msg", "info")
    launcher.toast_manager.show_info.assert_called_with("msg")


@patch("src.launchers.launcher_dialogs.AI_AVAILABLE", True)
def test_open_ai_settings(launcher) -> None:
    with patch("src.shared.python.ai.gui.AISettingsDialog") as mock_dialog:
        instance = MagicMock()
        instance.exec.return_value = True
        mock_dialog.return_value = instance
        launcher._open_ai_settings()
        mock_dialog.assert_called_with(launcher)


@patch("src.launchers.launcher_dialogs.AI_AVAILABLE", False)
def test_open_ai_settings_not_available(launcher) -> None:
    with patch("src.shared.python.ai.gui.AISettingsDialog") as mock_dialog:
        launcher._open_ai_settings()
        mock_dialog.assert_not_called()


@patch("src.launchers.launcher_dialogs.AI_AVAILABLE", False)
def test_toggle_ai_assistant_not_available(launcher) -> None:
    launcher.toggle_ai_assistant(True)


@patch("src.launchers.launcher_dialogs.AI_AVAILABLE", True)
def test_toggle_ai_assistant(launcher) -> None:
    launcher.btn_ai_sidebar = MagicMock()
    launcher.btn_ai_sidebar.isChecked.return_value = False
    launcher.sidekick_sidebar = MagicMock()

    launcher.toggle_ai_assistant(True)
    launcher.btn_ai_sidebar.setChecked.assert_called_with(True)
    launcher.sidekick_sidebar.setVisible.assert_called_with(True)

    launcher.toggle_ai_assistant(False)
    launcher.sidekick_sidebar.setVisible.assert_called_with(False)


@patch("src.launchers.launcher_dialogs.QDesktopServices.openUrl")
def test_report_bug(mock_open, launcher) -> None:
    launcher._report_bug()
    mock_open.assert_called_once()


@patch("src.launchers.settings_dialog.SettingsWidget")
def test_open_settings(mock_widget, launcher) -> None:
    instance = MagicMock()
    mock_widget.return_value = instance
    with patch("src.launchers.launcher_diagnostics.LauncherDiagnostics") as mock_diag:
        diag_inst = MagicMock()
        diag_inst.run_all_checks.return_value = {}
        mock_diag.return_value = diag_inst

        launcher._open_settings(tab=1)
        mock_widget.assert_called_once()
        instance.show.assert_called_once()


def test_open_diagnostics(launcher) -> None:
    with patch.object(launcher, "_open_settings") as mock_open:
        launcher.open_diagnostics()
        mock_open.assert_called_with(tab=2)


def test_open_environment_manager(launcher) -> None:
    with patch.object(launcher, "_open_settings") as mock_open:
        launcher.open_environment_manager()
        mock_open.assert_called_with(tab=1)


def test_reset_layout_to_defaults_overwrites_existing_backup(
    launcher,
    tmp_path: Path,
) -> None:
    config_file = tmp_path / "layout.json"
    backup_file = config_file.with_suffix(".json.bak")
    backup_file.write_text("old backup", encoding="utf-8")
    config_file.write_text("first layout", encoding="utf-8")
    launcher._initialize_model_order = MagicMock()
    launcher._sync_model_cards = MagicMock()
    launcher._rebuild_grid = MagicMock()

    with patch("src.launchers.launcher_dialogs.LAYOUT_CONFIG_FILE", config_file):
        launcher._reset_layout_to_defaults()
        config_file.write_text("second layout", encoding="utf-8")
        launcher._reset_layout_to_defaults()

    assert not config_file.exists()
    assert backup_file.read_text(encoding="utf-8") == "second layout"
    assert launcher._initialize_model_order.call_count == 2


def test_reset_layout_to_defaults_not_exists(launcher) -> None:
    with (
        patch("src.launchers.launcher_dialogs.Path.exists", return_value=False),
        patch(
            "src.launchers.launcher_dialogs.Path.home",
            return_value=Path("<owner-home>"),
        ),
    ):
        launcher._initialize_model_order = MagicMock()
        launcher._sync_model_cards = MagicMock()
        launcher._rebuild_grid = MagicMock()

        launcher._reset_layout_to_defaults()
        launcher._initialize_model_order.assert_called_once()


def test_reset_layout_to_defaults_error(launcher) -> None:
    with (
        patch("src.launchers.launcher_dialogs.Path.exists", side_effect=OSError("err")),
        patch.object(launcher, "show_toast") as mock_toast,
    ):
        launcher._reset_layout_to_defaults()
        mock_toast.assert_called_once()


def test_open_help(launcher) -> None:
    with patch.object(launcher, "_show_help_dialog") as mock_show:
        launcher.open_help()
        mock_show.assert_called_once()


@patch("src.launchers.launcher_dialogs.LayoutManagerDialog")
def test_open_layout_manager(mock_dialog, launcher) -> None:
    instance = MagicMock()
    instance.exec.return_value = True
    instance.selected_ids.return_value = ["m1"]
    mock_dialog.return_value = instance

    launcher._apply_model_selection = MagicMock()
    launcher.open_layout_manager()
    launcher._apply_model_selection.assert_called_with(["m1"])

    instance.exec.return_value = False
    launcher.open_layout_manager()
    assert launcher._apply_model_selection.call_count == 1


def test_toggle_layout_mode(launcher) -> None:
    launcher.toggle_layout_mode(True)
    assert launcher.layout_edit_mode is True
    launcher.layout_manager.set_edit_mode.assert_called_with(True)

    launcher.toggle_layout_mode(False)
    launcher.layout_manager.set_edit_mode.assert_called_with(False)


def test_on_docker_mode_changed(launcher) -> None:
    launcher.chk_wsl.isChecked.return_value = True
    launcher.docker_available = True
    launcher.toast_manager = MagicMock()

    with patch.object(launcher, "update_execution_status") as mock_exec:
        launcher.btn_launch = MagicMock()
        launcher._on_docker_mode_changed(2)
        launcher.chk_wsl.setChecked.assert_called_with(False)
        mock_exec.assert_called_once()
        launcher.update_launch_button.assert_called_once()
        launcher.toast_manager.show_info.assert_called()


def test_on_docker_mode_changed_disable(launcher) -> None:
    launcher.toast_manager = MagicMock()
    with patch.object(launcher, "update_execution_status"):
        launcher._on_docker_mode_changed(0)
        launcher.toast_manager.show_info.assert_called_with(
            "Local mode - engines will run on host system"
        )


@patch("src.launchers.launcher_dialogs.QMessageBox.question")
def test_on_docker_mode_changed_unavailable(mock_question, launcher) -> None:
    from PyQt6.QtWidgets import QMessageBox

    # Test case 1: loading is True, should silently uncheck chk_docker if Docker is not available
    launcher.docker_available = False
    launcher.launcher.loading = True
    launcher.chk_wsl.isChecked.return_value = False
    launcher.toast_manager = MagicMock()
    with patch.object(launcher, "update_execution_status"):
        launcher._on_docker_mode_changed(2)
    mock_question.assert_not_called()
    launcher.chk_docker.setChecked.assert_called_with(False)
    assert launcher.docker_available is False

    # Test case 2: loading is False, QMessageBox.question returns Yes, should set docker_available to True
    launcher.docker_available = False
    launcher.launcher.loading = False
    mock_question.return_value = QMessageBox.StandardButton.Yes
    with patch.object(launcher, "update_execution_status"):
        launcher._on_docker_mode_changed(2)
    mock_question.assert_called_once()
    assert launcher.docker_available is True

    # Test case 3: loading is False, QMessageBox.question returns No, should keep docker_available False and revert checkbox
    mock_question.reset_mock()
    launcher.docker_available = False
    launcher.launcher.loading = False
    mock_question.return_value = QMessageBox.StandardButton.No
    with patch.object(launcher, "update_execution_status"):
        launcher._on_docker_mode_changed(2)
    mock_question.assert_called_once()
    assert launcher.docker_available is False
    launcher.chk_docker.setChecked.assert_called_with(False)


def test_on_wsl_mode_changed(launcher) -> None:
    launcher.chk_docker.isChecked.return_value = True
    launcher.toast_manager = MagicMock()

    # WSL availability already probed (async, #8903); the toggle applies it.
    # Store via the live module: the handler reads its own wsl_probe binding.
    import importlib

    _ld = importlib.import_module("src.launchers.launcher_dialogs")
    _ld.wsl_probe.store_wsl_result(_ld.wsl_probe.WslProbeResult(available=True))

    with patch.object(launcher, "update_execution_status") as mock_exec:
        launcher.btn_launch = MagicMock()  # trigger update_launch_button branch
        launcher._on_wsl_mode_changed(2)
        launcher.chk_docker.setChecked.assert_called_with(False)
        mock_exec.assert_called_once()
        launcher.update_launch_button.assert_called_once()
        launcher.toast_manager.show_info.assert_called()


def test_on_wsl_mode_changed_uncached_starts_async_probe(launcher) -> None:
    """No cached result => async worker starts, handler returns without blocking."""
    import importlib

    _ld = importlib.import_module("src.launchers.launcher_dialogs")
    _ld.wsl_probe.reset_wsl_probe_cache()
    launcher.chk_docker.isChecked.return_value = True
    worker = MagicMock()

    with (
        patch.object(_ld.wsl_probe, "WslAvailabilityWorker", return_value=worker),
        patch.object(launcher, "update_execution_status") as mock_exec,
    ):
        launcher._on_wsl_mode_changed(2)
        mock_exec.assert_not_called()  # deferred until the probe result lands

    worker.start.assert_called_once()
    launcher.chk_wsl.setEnabled.assert_called_with(False)
    launcher.chk_docker.setChecked.assert_called_with(False)


def test_on_wsl_mode_changed_error(launcher) -> None:
    import importlib

    _ld = importlib.import_module("src.launchers.launcher_dialogs")
    _ld.wsl_probe.store_wsl_result(
        _ld.wsl_probe.WslProbeResult(available=False, detail="err")
    )
    with patch.object(_ld, "QMessageBox") as mock_box:
        launcher._on_wsl_mode_changed(2)
    # Non-blocking dialog (open, not the modal .warning): see PR #8976.
    mock_box.return_value.open.assert_called_once()


def test_on_wsl_mode_changed_missing_ubuntu_warns_and_reverts(launcher) -> None:
    import importlib

    _ld = importlib.import_module("src.launchers.launcher_dialogs")
    _ld.wsl_probe.store_wsl_result(
        _ld.wsl_probe.WslProbeResult(available=False, detail="Ubuntu not found in WSL")
    )

    with patch.object(_ld, "QMessageBox") as mock_box:
        launcher._on_wsl_mode_changed(2)

    mock_box.return_value.open.assert_called_once()
    launcher.chk_wsl.setChecked.assert_called_with(False)


def test_on_wsl_mode_changed_timeout_warns_and_reverts(launcher) -> None:
    import importlib

    _ld = importlib.import_module("src.launchers.launcher_dialogs")
    _ld.wsl_probe.store_wsl_result(
        _ld.wsl_probe.WslProbeResult(
            available=False, detail="Command 'wsl' timed out after 5 seconds"
        )
    )

    with patch.object(_ld, "QMessageBox") as mock_box:
        launcher._on_wsl_mode_changed(2)

    mock_box.return_value.open.assert_called_once()
    launcher.chk_wsl.setChecked.assert_called_with(False)


def test_on_wsl_mode_changed_disable(launcher) -> None:
    launcher.toast_manager = MagicMock()
    with patch.object(launcher, "update_execution_status"):
        launcher._on_wsl_mode_changed(0)
        launcher.toast_manager.show_info.assert_called_with("Local Windows mode")


def test_update_execution_status(launcher) -> None:
    # Strings updated to match the launcher's new "Runtime: ..." vocabulary
    # — see runtime_mode_help.RUNTIME_MODE_HELP_HTML for the source-of-truth
    # explanation that all three labels are derived from.
    launcher.chk_wsl.isChecked.return_value = True
    launcher.update_execution_status()
    launcher.lbl_execution_mode.setText.assert_called_with("Runtime: WSL2")

    launcher.chk_wsl.isChecked.return_value = False
    launcher.chk_docker.isChecked.return_value = True
    launcher.update_execution_status()
    launcher.lbl_execution_mode.setText.assert_called_with("Runtime: Docker")

    launcher.chk_docker.isChecked.return_value = False
    launcher.update_execution_status()
    from src.launchers.runtime_mode_help import native_runtime_name

    launcher.lbl_execution_mode.setText.assert_called_with(
        f"Runtime: {native_runtime_name()}"
    )


def test_update_execution_status_no_label(launcher) -> None:
    del launcher.lbl_execution_mode
    launcher.update_execution_status()  # Should simply return


def test_dependency_error_dialog(qapp) -> None:
    from src.launchers.launcher_dialogs import DependencyErrorDialog

    dialog = DependencyErrorDialog(
        model_name="MuJoCo Test",
        dependency_name="MuJoCo",
        install_cmd="pip install mujoco",
        doc_url="https://mujoco.org",
        error_detail="ImportError",
    )
    assert dialog.install_cmd == "pip install mujoco"
    assert dialog.doc_url == "https://mujoco.org"

    # Test copy button callback
    with patch("PyQt6.QtWidgets.QApplication.clipboard") as mock_clipboard:
        clipboard_inst = MagicMock()
        mock_clipboard.return_value = clipboard_inst
        dialog._copy_command()
        clipboard_inst.setText.assert_called_with("pip install mujoco")

    # Test open doc callback
    with patch("src.launchers.launcher_dialogs.QDesktopServices.openUrl") as mock_open:
        dialog._open_doc()
        mock_open.assert_called_once()


@patch("src.launchers.launcher_dialogs.DependencyErrorDialog")
def test_show_dependency_error_mixin(mock_dialog_class, launcher) -> None:
    dialog_inst = MagicMock()
    mock_dialog_class.return_value = dialog_inst

    launcher.show_dependency_error(
        "MuJoCo Test",
        "MuJoCo",
        "pip install mujoco",
        "https://mujoco.org",
        "ImportError",
    )
    mock_dialog_class.assert_called_once_with(
        parent=launcher,
        model_name="MuJoCo Test",
        dependency_name="MuJoCo",
        install_cmd="pip install mujoco",
        doc_url="https://mujoco.org",
        error_detail="ImportError",
    )
    dialog_inst.exec.assert_called_once()
