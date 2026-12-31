"""Public showcase and README image requirements."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"

_LOCAL_IMG = re.compile(r'<img[^>]+src="(?P<src>[^"]+)"')
_MD_IMG = re.compile(r"!\[[^\]]*\]\((?P<src>[^)]+)\)")


def _text() -> str:
    return README.read_text(encoding="utf-8")


def _section(text: str, start: str, end: str) -> str:
    s = text.index(start)
    e = text.index(end, s)
    return text[s:e]


def _local_images(text: str) -> list[str]:
    srcs = [m.group("src") for m in _LOCAL_IMG.finditer(text)]
    srcs += [m.group("src") for m in _MD_IMG.finditer(text)]
    return [s for s in srcs if not s.startswith(("http://", "https://", "data:"))]


def test_release_badge_in_badge_row() -> None:
    text = _text()
    badge_row = text.split("---", 1)[0]
    assert (
        "https://img.shields.io/github/v/release/D-sorganization/UpstreamDrift"
        in badge_row
    )
    assert "include_prereleases" in badge_row


def test_only_reviewed_showcase_previews() -> None:
    from PIL import Image

    text = _text()
    images = _local_images(text)
    assert images == ["assets/branding/logo.png"] + [
        f"assets/readme/showcase/{name}.webp"
        for name in (
            "swing",
            "ground-reaction",
            "sequence",
            "axial-loads",
            "impact",
            "shaft-flex",
        )
    ]
    assert images[1] in text.split("## Contents")[0]
    biomechanics = _section(text, "### Biomechanics", "## Installation")
    assert all(image in biomechanics for image in images[2:5])
    for path in images[1:]:
        preview = ROOT / path
        assert preview.stat().st_size < 2_500_000
        with Image.open(preview) as preview_file:
            assert preview_file.format == "WEBP" and preview_file.is_animated
            duration = 0
            for i in range(preview_file.n_frames):
                preview_file.seek(i)
                preview_file.load()
                duration += preview_file.info["duration"]
            assert 5000 <= duration <= 8000


def test_engine_support_describes_backends_without_replay() -> None:
    section = _section(_text(), "## Engine Support", "## Theory")
    assert not _local_images(section)
    for backend in ("MuJoCo", "Drake", "Pinocchio"):
        assert backend in section


def test_every_local_readme_image_exists() -> None:
    missing = [s for s in _local_images(_text()) if not (ROOT / s).is_file()]
    assert not missing


def test_reject_unreviewed_source(tmp_path: Path) -> None:
    from scripts.build_readme_showcase_assets import build

    (tmp_path / "01_Impact_and_Club_Parameters.mp4").write_bytes(b"replacement")
    with pytest.raises(ValueError, match="Unreviewed"):
        build(tmp_path)
