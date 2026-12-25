import ast
import math
from collections.abc import Iterator
from unittest.mock import patch

import pytest
from double_pendulum_model.ui.pendulum_pyqt_app import PendulumController
from src.shared.python.ui.qt.utils import get_qapp


@pytest.fixture
def controller() -> Iterator[PendulumController]:
    app = get_qapp()  # held so Qt is not torn down under the widget
    assert app is not None
    yield PendulumController()


def test_safe_eval_valid_math(controller: PendulumController) -> None:
    """Test that safe mathematical expressions are evaluated correctly."""
    assert controller._safe_eval("1 + 2") == 3.0
    assert controller._safe_eval("sin(0)") == 0.0
    assert controller._safe_eval("cos(0)") == 1.0
    assert controller._safe_eval("pi") == math.pi
    assert controller._safe_eval("3 * 4 + 5") == 17.0


def test_safe_eval_handles_errors(controller: PendulumController) -> None:
    """Test that invalid expressions return 0.0 gracefully."""
    assert controller._safe_eval("invalid_syntax(") == 0.0
    assert controller._safe_eval("unknown_var") == 0.0
    assert controller._safe_eval("1 / 0") == 0.0


def test_safe_eval_security_blocks(controller: PendulumController) -> None:
    """Test that potential security exploits are blocked."""
    # Attribute access - returns 0.0
    assert controller._safe_eval("pi.__class__") == 0.0

    # Builtin access
    assert controller._safe_eval("__import__('os')") == 0.0


def test_safe_eval_enforces_ast_validation(controller: PendulumController) -> None:
    """Test that AST validation is actually performed."""
    # In the vulnerable version, ast.parse is NOT called.
    # In the fixed version, it MUST be called.
    with patch("ast.parse", side_effect=ast.parse) as mock_parse:
        controller._safe_eval("1+1")
        assert mock_parse.called, "ast.parse should be called to validate input"
