"""Run the Node tests of the 3D model viewer's geometry (#18233)."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
SUITE = Path(__file__).with_name("model_viewer_geometry_18233.test.mjs")


def test_geometry_node_suite() -> None:
    node = shutil.which("node")
    if not node and not os.environ.get("CI"):
        pytest.skip("Node is not installed")
    assert node, "Node is required to run the geometry tests"
    done = subprocess.run(
        [node, "--test", str(SUITE)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=30,
    )
    assert done.returncode == 0, f"{done.stdout}\n{done.stderr}"
