"""Run the SwingLab viewer's Node suites from pytest (#17902)."""

import shutil
import subprocess
from pathlib import Path

import pytest

from src.shared.python.motion_capture.swinglab_shell_security import (
    audit_offline_html_shell,
    audit_playback_js_loop,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
BUILD = Path(__file__).parents[3] / "src/motion_capture/swinglab_viewer/build.mjs"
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


def test_built_page_passes_the_offline_shell_audit(tmp_path: Path) -> None:
    """The bundle meets the content security policy and sink rules of #17920."""
    node = shutil.which("node")
    assert node, "Node is required to build the viewer"
    subprocess.run(
        [node, str(BUILD), "viewer.html"], cwd=tmp_path, check=True, timeout=50
    )
    page = (tmp_path / "viewer.html").read_text(encoding="utf-8")
    assert audit_offline_html_shell(page).csp_verified


def test_preview_kernel_reuses_scene_objects() -> None:
    """Check the numeric loop and its FK dependency independently."""
    preview = BUILD.with_name("preview.mjs").read_text(encoding="utf-8")
    for function in ("evaluate", "direction", "step"):
        audit_playback_js_loop(preview, loop_fn_name=function)
    fk = BUILD.with_name("kinematics.mjs").read_text(encoding="utf-8")
    audit_playback_js_loop(fk, loop_fn_name="inPlace")
