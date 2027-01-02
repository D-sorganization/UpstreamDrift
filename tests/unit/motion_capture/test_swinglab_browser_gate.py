"""CI must fail when optional browser discovery would skip a browser suite."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.unit.motion_capture import test_swinglab_viewer as runner

pytestmark = pytest.mark.unit


def test_required_browser_suite_rejects_silent_skips(monkeypatch):
    monkeypatch.setenv("SWINGLAB_REQUIRE_BROWSER", "1")
    monkeypatch.setattr(runner.shutil, "which", lambda _: "node")
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="# tests 2\n# skipped 2\n", stderr=""
        ),
    )
    with pytest.raises(AssertionError, match="browser.*skip"):
        runner.test_swinglab_node_suite(Path("swinglab_layers_browser.test.mjs"))
