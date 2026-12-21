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
