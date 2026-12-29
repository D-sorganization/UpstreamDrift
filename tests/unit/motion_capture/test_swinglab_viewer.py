"""Run the SwingLab viewer's Node suites from pytest (#17902)."""

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
SUITES = sorted(Path(__file__).resolve().parent.glob("swinglab_*.test.mjs"))


@pytest.mark.parametrize("suite", SUITES, ids=lambda path: path.name)
def test_swinglab_node_suite(suite: Path) -> None:
    """Each `swinglab_*.test.mjs` file passes under Node's own test runner."""
    node = shutil.which("node")
    assert node, f"Node is required to run {suite.name}"
    proc = subprocess.run(
        [node, "--test", str(suite)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=50,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
