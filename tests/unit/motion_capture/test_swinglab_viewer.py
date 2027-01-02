"""Run the SwingLab viewer's Node suites from pytest (#17902)."""

import os
import re
import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path

import pytest

from src.shared.python.motion_capture.swinglab_shell_security import (
    audit_offline_html_shell,
)
from tests.unit.motion_capture.swinglab_suite_lock import (
    browser_lock_path,
    exclusive_lock,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
BUILD = Path(__file__).parents[3] / "src/motion_capture/swinglab_viewer/build.mjs"
SUITES = sorted(Path(__file__).resolve().parent.glob("swinglab_*.test.mjs"))
SUITE_TIMEOUT_S = 240
BROWSER_SUITES = [s for s in SUITES if s.name.endswith("_browser.test.mjs")]
# Concurrent software-rendered Chromium suites starve each other past the
# per-suite limit, so they take turns. The outer limit covers that queue only.
QUEUE_WAIT_S = SUITE_TIMEOUT_S * (len(BROWSER_SUITES) - 1)
SUITE_PARAMS = [
    pytest.param(
        suite,
        id=suite.name,
        marks=pytest.mark.timeout(
            300 + (QUEUE_WAIT_S if suite in BROWSER_SUITES else 0)
        ),
    )
    for suite in SUITES
]


@pytest.mark.parametrize("suite", SUITE_PARAMS)
def test_swinglab_node_suite(suite: Path) -> None:
    """Each `swinglab_*.test.mjs` file passes under Node's own test runner."""
    node = shutil.which("node")
    assert node, f"Node is required to run {suite.name}"
    turn = (
        exclusive_lock(browser_lock_path(), wait_s=QUEUE_WAIT_S)
        if suite in BROWSER_SUITES
        else nullcontext()
    )
    with turn:
        proc = subprocess.run(
            [node, "--test", "--test-reporter=tap", str(suite)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=SUITE_TIMEOUT_S,
        )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    if suite in BROWSER_SUITES and os.getenv("SWINGLAB_REQUIRE_BROWSER"):
        assert re.search(r"^# skipped 0$", proc.stdout, re.MULTILINE), (
            f"Required browser suite reported skips or no summary: {suite.name}\n"
            f"{proc.stdout}\n{proc.stderr}"
        )


def test_built_page_passes_the_offline_shell_audit(tmp_path: Path) -> None:
    """The bundle meets the content security policy and sink rules of #17920."""
    node = shutil.which("node")
    assert node, "Node is required to build the viewer"
    subprocess.run(
        [node, str(BUILD), "viewer.html"], cwd=tmp_path, check=True, timeout=50
    )
    page = (tmp_path / "viewer.html").read_text(encoding="utf-8")
    assert audit_offline_html_shell(page).csp_verified
