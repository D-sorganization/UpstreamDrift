"""Run the SwingLab viewer's Node suites from pytest (#17902)."""

import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from src.shared.python.motion_capture.swinglab_shell_security import (
    audit_offline_html_shell,
)
from tests.unit.motion_capture.swinglab_browser_slot import browser_slot

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
BUILD = Path(__file__).parents[3] / "src/motion_capture/swinglab_viewer/build.mjs"
SUITES = sorted(Path(__file__).resolve().parent.glob("swinglab_*.test.mjs"))


@pytest.fixture(scope="session")
def built_swinglab_html(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the viewer bundle once per pytest session for the Node suites."""
    node = shutil.which("node")
    assert node, "Node is required to build the viewer"
    out_dir = tmp_path_factory.mktemp("swinglab_bundle")
    subprocess.run(
        [node, str(BUILD), "viewer.html"], cwd=out_dir, check=True, timeout=120
    )
    return out_dir / "viewer.html"


@pytest.fixture
def browser_turn(
    suite: Path, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[None]:
    """Run one Chromium suite at a time across this run's xdist workers.

    Parallel software-WebGL browsers starve each other past their interaction
    timeouts. The wait happens in setup, so each suite's budget times only its
    own work.
    """
    if not suite.name.endswith("_browser.test.mjs"):
        yield
        return
    with browser_slot(tmp_path_factory.getbasetemp().parent / "swinglab.lock"):
        yield


@pytest.mark.parametrize("suite", SUITES, ids=lambda path: path.name)
@pytest.mark.timeout(300, func_only=True)
@pytest.mark.usefixtures("browser_turn")
def test_swinglab_node_suite(suite: Path, built_swinglab_html: Path) -> None:
    """Each `swinglab_*.test.mjs` file passes under Node's own test runner."""
    node = shutil.which("node")
    assert node, f"Node is required to run {suite.name}"
    env = {**os.environ, "SWINGLAB_TEST_HTML": str(built_swinglab_html)}
    proc = subprocess.run(
        [node, "--test", "--test-reporter=tap", str(suite)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=240,
        env=env,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    if "_browser.test.mjs" in suite.name and os.getenv("SWINGLAB_REQUIRE_BROWSER"):
        assert re.search(r"^# skipped 0$", proc.stdout, re.MULTILINE), (
            f"Required browser suite reported skips or no summary: {suite.name}\n"
            f"{proc.stdout}\n{proc.stderr}"
        )


def test_built_page_passes_the_offline_shell_audit(built_swinglab_html: Path) -> None:
    """The bundle meets the content security policy and sink rules of #17920."""
    page = built_swinglab_html.read_text(encoding="utf-8")
    assert audit_offline_html_shell(page).csp_verified


def test_browser_slot_admits_one_holder_at_a_time(tmp_path: Path) -> None:
    """Concurrent browser suites take turns instead of sharing the CPU."""
    lock = tmp_path / "swinglab.lock"
    running: list[int] = []
    peaks: list[int] = []

    def hold() -> None:
        with browser_slot(lock):
            running.append(1)
            peaks.append(len(running))
            time.sleep(0.05)
            running.pop()

    threads = [threading.Thread(target=hold) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert peaks == [1, 1, 1, 1]
