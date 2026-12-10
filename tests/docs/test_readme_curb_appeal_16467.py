"""README curb-appeal contract for issue #16467 (Phase 1).

Acceptance criteria:
- Latest-release badge in the existing badge row (above the fold).
- Single hero GIF above the fold from committed showcase evidence.
- Forces and torques 60/40 split-pane GIF in the Biomechanics section.
- Multi-backend (MuJoCo/Drake/Pinocchio) GIF in the Engine Support
  (architecture) section.
- Every local image the README embeds exists on disk.
"""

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


def test_single_hero_gif_above_the_fold() -> None:
    text = _text()
    above_fold = text.split("## Contents", 1)[0]
    gifs = [s for s in _local_images(above_fold) if s.endswith(".gif")]
    assert len(gifs) == 1, gifs
    assert (ROOT / gifs[0]).is_file()


def test_forces_torques_split_pane_gif_in_biomechanics() -> None:
    section = _section(_text(), "### Biomechanics", "## Installation")
    assert "60/40" in section
    gifs = [s for s in _local_images(section) if s.endswith(".gif")]
    assert gifs == ["assets/readme/forces_torques_split_pane.gif"]
    assert (ROOT / gifs[0]).is_file()


def test_multi_backend_gif_in_engine_support() -> None:
    section = _section(_text(), "## Engine Support", "## Theory")
    gifs = [s for s in _local_images(section) if s.endswith(".gif")]
    assert len(gifs) == 1, gifs
    assert (ROOT / gifs[0]).is_file()
    for backend in ("MuJoCo", "Drake", "Pinocchio"):
        assert backend in section


def test_every_local_readme_image_exists() -> None:
    missing = [s for s in _local_images(_text()) if not (ROOT / s).is_file()]
    assert not missing


def test_split_pane_composer_is_sixty_forty() -> None:
    from PIL import Image

    from scripts.build_readme_showcase_assets import compose_split_pane

    left = Image.new("RGB", (60, 40), (255, 0, 0))
    right = Image.new("RGB", (40, 40), (0, 0, 255))
    out = compose_split_pane([left], right, (100, 40))
    assert out.size == (100, 40)
    assert out.getpixel((0, 0)) == (255, 0, 0)
    assert out.getpixel((99, 0)) == (0, 0, 255)
    # 60/40 boundary: pixel 59 is left pane, pixel 60 is right pane.
    assert out.getpixel((59, 20)) == (255, 0, 0)
    assert out.getpixel((60, 20)) == (0, 0, 255)
