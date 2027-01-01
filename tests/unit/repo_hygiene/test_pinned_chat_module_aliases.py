"""Retired chat modules resolve directly to pinned Tools across all spellings."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _run_isolated_import(code: str, cwd: Path) -> None:
    """Run an import scenario with a clean project path and headless Qt."""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["QT_QPA_PLATFORM"] = "offscreen"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize(
    ("module_tail", "relative_file", "exported_symbol"),
    [
        ("chat.turn_wire", "chat/turn_wire.py", "WireStore"),
        (
            "chat.websocket_protocol",
            "chat/websocket_protocol.py",
            "run_chat_websocket_protocol",
        ),
    ],
)
@pytest.mark.parametrize(
    "spelling_order",
    [
        ("shared.python.{tail}", "src.shared.python.{tail}", "{tail}"),
        ("src.shared.python.{tail}", "shared.python.{tail}", "{tail}"),
        ("{tail}", "src.shared.python.{tail}", "shared.python.{tail}"),
    ],
)
def test_retired_headless_chat_modules_share_pinned_provider(
    tmp_path: Path,
    module_tail: str,
    relative_file: str,
    exported_symbol: str,
    spelling_order: tuple[str, str, str],
) -> None:
    """All three spellings resolve to the exact same pinned Tools module object."""
    spellings = [pattern.format(tail=module_tail) for pattern in spelling_order]
    code = f"""
import importlib
import sys
from pathlib import Path

repo = Path({str(_REPO_ROOT)!r})
sys.path[:0] = [
    str(repo),
    str(repo / "src"),
    str(repo / "vendor/ud-tools/src"),
    str(repo / "vendor/ud-tools/src/shared/python"),
]
import src  # noqa: F401
loaded = [importlib.import_module(name) for name in {spellings!r}]
provider = (repo / "vendor/ud-tools/src/shared/python" / {relative_file!r}).resolve()
for mod in loaded:
    assert Path(mod.__file__).resolve() == provider, mod.__file__
    assert mod is loaded[0]
    assert hasattr(mod, {exported_symbol!r})
"""
    _run_isolated_import(code, tmp_path)


@pytest.mark.parametrize(
    ("module_tail", "relative_file", "exported_symbol"),
    [
        ("chat._qt.bubbles", "chat/_qt/bubbles.py", "ChatMessageBubble"),
        ("chat._qt.messaging", "chat/_qt/messaging.py", "MessagingMixin"),
    ],
)
def test_retired_qt_chat_modules_share_pinned_provider(
    tmp_path: Path,
    module_tail: str,
    relative_file: str,
    exported_symbol: str,
) -> None:
    """Retired Qt chat modules resolve to pinned Tools when PyQt6 is loadable."""
    try:
        import PyQt6.QtCore  # noqa: F401
        import PyQt6.QtWidgets  # noqa: F401
    except (ImportError, OSError) as exc:
        pytest.skip(f"PyQt6 not loadable: {exc}")

    spellings = [
        f"shared.python.{module_tail}",
        f"src.shared.python.{module_tail}",
        module_tail,
    ]
    code = f"""
import importlib
import sys
from pathlib import Path

repo = Path({str(_REPO_ROOT)!r})
sys.path[:0] = [
    str(repo),
    str(repo / "src"),
    str(repo / "vendor/ud-tools/src"),
    str(repo / "vendor/ud-tools/src/shared/python"),
]
import src  # noqa: F401
loaded = [importlib.import_module(name) for name in {spellings!r}]
provider = (repo / "vendor/ud-tools/src/shared/python" / {relative_file!r}).resolve()
for mod in loaded:
    assert Path(mod.__file__).resolve() == provider, mod.__file__
    assert mod is loaded[0]
    assert hasattr(mod, {exported_symbol!r})
"""
    _run_isolated_import(code, tmp_path)


@pytest.mark.parametrize(
    "module_tail",
    [
        "chat._qt.bubbles",
        "chat._qt.messaging",
        "chat.turn_wire",
        "chat.websocket_protocol",
    ],
)
def test_retired_chat_module_fails_closed_when_tools_provider_missing(
    tmp_path: Path,
    module_tail: str,
) -> None:
    """Missing pinned provider raises ModuleNotFoundError instead of falling back."""
    code = f"""
import importlib
import sys
from pathlib import Path

repo = Path({str(_REPO_ROOT)!r})
sys.path[:0] = [str(repo), str(repo / "src")]
import src.shared.python.ud_import_alias_policy as policy
policy._TOOLS_SHARED_PYTHON = Path({str(tmp_path / "missing-vendor")!r})
for spelling in (
    f"shared.python.{module_tail}",
    f"src.shared.python.{module_tail}",
    {module_tail!r},
):
    try:
        importlib.import_module(spelling)
    except ModuleNotFoundError as error:
        assert "no vendored or installed Tools module" in str(error)
    else:
        raise AssertionError(f"{{spelling}} unexpectedly resolved without Tools provider")
"""
    _run_isolated_import(code, tmp_path)
