"""Regression tests for MuJoCoSimWidget.open_meshcat_browser (#16931)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[6]
MUJOCO_PKG = (
    REPO_ROOT
    / "src"
    / "engines"
    / "physics_engines"
    / "mujoco"
    / "python"
    / "mujoco_humanoid_golf"
)
VISUALIZATION_TAB_PATH = MUJOCO_PKG / "gui" / "tabs" / "visualization_tab.py"
SIM_WIDGET_PATH = MUJOCO_PKG / "sim_widget.py"
MESHCAT_ADAPTER_PATH = MUJOCO_PKG / "meshcat_adapter.py"

_ADAPTER_URL = "http://127.0.0.1:6001/static/"

pytestmark = pytest.mark.unit


def _find_sim_widget_calls(tree: ast.AST, method_name: str) -> list[int]:
    """Return line numbers where ``self.sim_widget.<method_name>(...)`` is called."""
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == method_name
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "sim_widget"
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id == "self"
        ):
            lines.append(node.lineno)
    return lines


def _find_class_methods(tree: ast.AST, class_name: str) -> set[str]:
    """Return method names defined directly on ``class_name``."""
    methods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    methods.add(item.name)
    return methods


def _load_sim_widget_class() -> type[Any]:
    """Import MuJoCoSimWidget without instantiating Qt widgets."""
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    try:
        from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.sim_widget import (
            MuJoCoSimWidget,
        )
    except (ImportError, OSError) as exc:  # pragma: no cover - optional GUI dependency
        pytest.skip(f"MuJoCoSimWidget not loadable: {exc}")

    return MuJoCoSimWidget


def _load_meshcat_adapter_module() -> Any:
    """Import the meshcat_adapter module without constructing a Visualizer."""
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    try:
        from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf import (
            meshcat_adapter as meshcat_adapter_module,
        )
    except (ImportError, OSError) as exc:  # pragma: no cover - optional dependency
        pytest.skip(f"MuJoCoMeshcatAdapter not loadable: {exc}")

    return meshcat_adapter_module


def _bare_adapter(vis: Any, url: str | None) -> Any:
    """An adapter instance built without touching meshcat, the browser, or sockets."""
    module = _load_meshcat_adapter_module()
    adapter = module.MuJoCoMeshcatAdapter.__new__(module.MuJoCoMeshcatAdapter)
    adapter.vis = vis
    adapter.url = url
    return adapter


class _RecordingLauncher:
    """Inert stand-in for ``webbrowser.open`` with a fixed outcome."""

    def __init__(self, outcome: bool) -> None:
        self.outcome = outcome
        self.urls: list[str] = []

    def __call__(self, url: str) -> bool:
        self.urls.append(url)
        return self.outcome


class _Visualizer:
    """Inert stand-in for ``meshcat.Visualizer`` counting ``url()`` re-queries."""

    def __init__(self) -> None:
        self.url_queries = 0

    def url(self) -> str:
        self.url_queries += 1
        return "http://127.0.0.1:7007/requeried/"


def _install_launcher(
    monkeypatch: pytest.MonkeyPatch, outcome: bool
) -> _RecordingLauncher:
    """Replace the adapter's browser launcher so no real browser can start."""
    launcher = _RecordingLauncher(outcome)
    monkeypatch.setattr(_load_meshcat_adapter_module().webbrowser, "open", launcher)
    return launcher


def _function(tree: ast.AST, name: str) -> ast.FunctionDef | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def test_visualization_tab_call_resolves_on_sim_widget() -> None:
    """The tab calls self.sim_widget.open_meshcat_browser and sim_widget defines it."""
    tab_tree = ast.parse(
        VISUALIZATION_TAB_PATH.read_text(encoding="utf-8"),
        filename=str(VISUALIZATION_TAB_PATH),
    )
    sim_tree = ast.parse(
        SIM_WIDGET_PATH.read_text(encoding="utf-8"),
        filename=str(SIM_WIDGET_PATH),
    )

    call_lines = _find_sim_widget_calls(tab_tree, "open_meshcat_browser")
    assert call_lines, (
        "Expected visualization_tab.py to call self.sim_widget.open_meshcat_browser()"
    )

    defined_methods = _find_class_methods(sim_tree, "MuJoCoSimWidget")
    assert "open_meshcat_browser" in defined_methods, (
        "Expected MuJoCoSimWidget in sim_widget.py to define open_meshcat_browser()"
    )


def test_open_meshcat_browser_delegates_to_adapter() -> None:
    """open_meshcat_browser calls meshcat_adapter.open_browser() once and returns True."""
    sim_widget_cls = _load_sim_widget_class()
    adapter = MagicMock()
    adapter.open_browser.return_value = True
    stub = SimpleNamespace(meshcat_adapter=adapter)

    result = sim_widget_cls.open_meshcat_browser(stub)

    assert result is True
    adapter.open_browser.assert_called_once_with()


def test_open_meshcat_browser_without_adapter_returns_false(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """open_meshcat_browser returns False and logs a warning when no adapter exists."""
    sim_widget_cls = _load_sim_widget_class()
    stub = SimpleNamespace(meshcat_adapter=None)

    with caplog.at_level("WARNING"):
        result = sim_widget_cls.open_meshcat_browser(stub)

    assert result is False
    assert any(
        "meshcat adapter not initialized" in record.message.lower()
        for record in caplog.records
    )


def test_open_meshcat_browser_without_visualizer_reports_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An adapter with no visualizer is unavailable: False, nothing launched, warned."""
    sim_widget_cls = _load_sim_widget_class()
    launcher = _install_launcher(monkeypatch, True)
    stub = SimpleNamespace(meshcat_adapter=_bare_adapter(vis=None, url=None))

    with caplog.at_level("WARNING"):
        result = sim_widget_cls.open_meshcat_browser(stub)

    assert result is False
    assert launcher.urls == []
    assert any("unavailable" in record.message.lower() for record in caplog.records)


def test_open_meshcat_browser_launcher_refusal_returns_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the launcher refuses the adapter's URL, the widget must not claim success."""
    sim_widget_cls = _load_sim_widget_class()
    launcher = _install_launcher(monkeypatch, False)
    visualizer = _Visualizer()
    stub = SimpleNamespace(
        meshcat_adapter=_bare_adapter(vis=visualizer, url=_ADAPTER_URL)
    )

    result = sim_widget_cls.open_meshcat_browser(stub)

    assert result is False
    assert launcher.urls == [_ADAPTER_URL]
    assert visualizer.url_queries == 0


def test_open_meshcat_browser_returns_true_only_when_adapter_url_opened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launched adapter-owned URL that the launcher accepted yields True."""
    sim_widget_cls = _load_sim_widget_class()
    launcher = _install_launcher(monkeypatch, True)
    visualizer = _Visualizer()
    stub = SimpleNamespace(
        meshcat_adapter=_bare_adapter(vis=visualizer, url=_ADAPTER_URL)
    )

    result = sim_widget_cls.open_meshcat_browser(stub)

    assert result is True
    assert launcher.urls == [_ADAPTER_URL]
    assert visualizer.url_queries == 0


def test_on_open_meshcat_warns_only_when_the_open_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed open reports the unavailable status; a successful one stays silent."""
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    try:
        from PyQt6 import QtWidgets
    except (ImportError, OSError) as exc:  # pragma: no cover - optional GUI dependency
        pytest.skip(f"PyQt6 not loadable: {exc}")
    try:
        from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.gui.tabs.visualization_tab import (
            VisualizationTab,
        )
    except (ImportError, OSError) as exc:  # pragma: no cover - optional GUI dependency
        pytest.skip(f"VisualizationTab not loadable: {exc}")

    class _StubSim:
        def __init__(self) -> None:
            self.opened = False

        def open_meshcat_browser(self) -> bool:
            return self.opened

        def __getattr__(self, name: str) -> Any:
            return lambda *args, **kwargs: None

    warnings: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        staticmethod(lambda *a, **k: warnings.append(a)),
    )
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    sim = _StubSim()
    tab = VisualizationTab(sim)  # type: ignore[arg-type]
    try:
        sim.opened = False
        tab.on_open_meshcat()
        assert len(warnings) == 1

        sim.opened = True
        tab.on_open_meshcat()
        assert len(warnings) == 1
    finally:
        tab.deleteLater()
        app.processEvents()


def test_adapter_never_invents_a_url() -> None:
    """The adapter's only URL is the one its visualizer produced (``self.vis.url()``)."""
    tree = ast.parse(
        MESHCAT_ADAPTER_PATH.read_text(encoding="utf-8"),
        filename=str(MESHCAT_ADAPTER_PATH),
    )

    invented = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and "://" in node.value
    ]
    assert invented == []

    assign_targets = {
        target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert "host_url" not in assign_targets


def test_on_open_meshcat_surfaces_the_outcome_instead_of_assuming_success() -> None:
    """The tab must inspect the widget's result, not pre-gate on the adapter itself."""
    tree = ast.parse(
        VISUALIZATION_TAB_PATH.read_text(encoding="utf-8"),
        filename=str(VISUALIZATION_TAB_PATH),
    )
    handler = _function(tree, "on_open_meshcat")
    assert handler is not None, "Expected on_open_meshcat in visualization_tab.py"

    gated_on_adapter = [
        node.attr
        for node in ast.walk(handler)
        if isinstance(node, ast.Attribute) and node.attr == "meshcat_adapter"
    ]
    assert gated_on_adapter == [], (
        "on_open_meshcat must not decide availability from the adapter attribute"
    )

    def _opens(node: ast.AST) -> bool:
        return any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "open_meshcat_browser"
            for call in ast.walk(node)
        )

    guarded = [
        node
        for node in ast.walk(handler)
        if isinstance(node, ast.If) and _opens(node.test)
    ]
    assert guarded, "Expected on_open_meshcat to branch on the open result"
    assert not any(_opens(stmt) for node in guarded for stmt in node.body), (
        "The open belongs in the condition, not on the failure branch"
    )
    warned = any(
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "warning"
        for node in guarded
        for stmt in node.body
        for call in ast.walk(stmt)
    )
    assert warned, "Expected an unavailable warning when the open did not succeed"
