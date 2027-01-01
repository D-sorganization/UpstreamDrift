"""Synthetic-only discovery tests for the local SwingLab launcher."""

from pathlib import Path

import pytest

from src.motion_capture.swinglab_viewer.launch import library

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_local_library_handles_absent_and_mixed_files(tmp_path: Path) -> None:
    assert library(tmp_path / "absent")[1]
    assert library(tmp_path)[1]
    for name in ("one.RW3", "two.C3D", "skip.txt"):
        (tmp_path / name).touch()
    slots, warning = library(tmp_path)
    assert list(slots) == ["1.rw3", "2.c3d"]
    assert not warning


def test_session_page_preserves_offline_policy(tmp_path: Path) -> None:
    """A capture cannot add HTML, filenames or network permissions."""
    from src.motion_capture.swinglab_viewer.launch import session_page

    page = tmp_path / "viewer.html"
    page.write_bytes(b"<head>connect-src 'none'</head><body></body>")
    (tmp_path / "synthetic.rw3").write_bytes(b"</script><img>")
    content = session_page(page, tmp_path)
    assert b"connect-src 'none'" in content
    assert b"synthetic" not in content and b"<img>" not in content
    assert b"1.rw3" in content and b"localLibrary" in content
