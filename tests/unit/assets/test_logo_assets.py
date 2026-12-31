"""Contract tests for the UpstreamDrift logo and every icon generated from it."""

from __future__ import annotations

import importlib.util
import io
import struct
import sys
from pathlib import Path
from types import ModuleType

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
BRANDING_DIR = REPO_ROOT / "assets" / "branding"
LAUNCHER_ASSETS = REPO_ROOT / "src" / "launchers" / "assets"
TAURI_ICONS = REPO_ROOT / "ui" / "src-tauri" / "icons"
WEB_PUBLIC = REPO_ROOT / "ui" / "public"
MASTER = BRANDING_DIR / "logo.svg"

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def generator() -> ModuleType:
    path = BRANDING_DIR / "generate_logo_assets.py"
    spec = importlib.util.spec_from_file_location("generate_logo_assets", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_every_generated_asset_exists_at_its_declared_sizes(
    generator: ModuleType,
) -> None:
    for asset in generator.ASSETS:
        with Image.open(REPO_ROOT / asset.path) as image:
            if asset.path.endswith(".ico"):
                actual = {width for width, _ in image.info["sizes"]}
            elif asset.path.endswith(".icns"):
                representations = set(image.info["sizes"])
                assert representations == set(generator.ICNS_REPRESENTATIONS)
                actual = {width * scale for width, _, scale in representations}
            else:
                assert image.width == image.height, asset.path
                actual = {image.width}
        assert actual == set(asset.sizes), asset.path


def test_every_tauri_png_is_generated(generator: ModuleType) -> None:
    declared = {asset.path for asset in generator.ASSETS}
    shipped = {
        path.relative_to(REPO_ROOT).as_posix() for path in TAURI_ICONS.glob("*.*")
    }
    assert shipped <= declared


def test_web_svgs_are_the_master_logo() -> None:
    master = MASTER.read_bytes()
    assert (WEB_PUBLIC / "app-icon.svg").read_bytes() == master
    assert (REPO_ROOT / "assets/logos/golf_logo.svg").read_bytes() == master


def test_favicons_are_byte_identical() -> None:
    assert (LAUNCHER_ASSETS / "favicon.ico").read_bytes() == (
        WEB_PUBLIC / "favicon.ico"
    ).read_bytes()


def test_16px_icon_separates_golfer_arc_and_tile() -> None:
    """At 16 px the white golfer, green arc and navy tile each stay visible."""
    with Image.open(WEB_PUBLIC / "favicon.ico") as icon:
        icon.size = (16, 16)
        icon.load()
        rgba = icon.convert("RGBA")
    pixels = [rgba.getpixel((x, y)) for x in range(16) for y in range(16)]
    solid = [pixel[:3] for pixel in pixels if pixel[3] > 200]
    white = [p for p in solid if min(p) > 200]
    green = [p for p in solid if p[1] > p[0] + 60 and p[1] > p[2] + 40]
    navy = [p for p in solid if max(p) < 100]
    assert len(white) >= 20
    assert len(green) >= 20
    assert len(navy) >= 60


def test_retired_robot_and_photo_marks_are_gone() -> None:
    retired = [
        path.name
        for pattern in ("golf_robot*", "golf_icon.*", "favicon_cropped.*")
        for path in LAUNCHER_ASSETS.glob(pattern)
    ]
    assert retired == []


def test_checked_in_rasters_match_the_svg_sources(generator: ModuleType) -> None:
    pytest.importorskip("PyQt6.QtSvg", exc_type=ImportError)
    assert generator.find_stale_assets(REPO_ROOT) == []


def test_generator_detects_a_stale_asset(generator: ModuleType, tmp_path: Path) -> None:
    pytest.importorskip("PyQt6.QtSvg", exc_type=ImportError)
    branding = tmp_path / "assets" / "branding"
    branding.mkdir(parents=True)
    for name in ("logo.svg", "logo-small.svg"):
        (branding / name).write_bytes((BRANDING_DIR / name).read_bytes())
    generator.write_assets(tmp_path)
    assert generator.find_stale_assets(tmp_path) == []

    Image.new("RGBA", (512, 512), "red").save(branding / "logo.png")
    (tmp_path / "ui/public/app-icon.svg").unlink()
    assert generator.find_stale_assets(tmp_path) == [
        "assets/branding/logo.png",
        "ui/public/app-icon.svg",
    ]


def _replace_icns_entry(path: Path, entry: bytes, frame: Image.Image) -> None:
    """Swap one PNG chunk of an ICNS file, leaving every other chunk as it was."""
    png = io.BytesIO()
    frame.save(png, "PNG")
    data = path.read_bytes()
    chunks: list[bytes] = []
    replaced = False
    offset = 8
    while offset < len(data):
        kind, length = struct.unpack(">4sI", data[offset : offset + 8])
        chunk = data[offset : offset + length]
        if kind == entry:
            chunk = struct.pack(">4sI", kind, 8 + png.tell()) + png.getvalue()
            replaced = True
        if kind != b"TOC ":  # optional, and its lengths would now be wrong
            chunks.append(chunk)
        offset += length
    assert replaced, entry
    body = b"".join(chunks)
    path.write_bytes(struct.pack(">4sI", b"icns", 8 + len(body)) + body)


@pytest.mark.parametrize(
    ("entry", "pixels"),
    [
        (b"ic13", 256),  # 128 pt @2x, same pixels as 256 pt @1x (ic08)
        (b"ic14", 512),  # 256 pt @2x, same pixels as 512 pt @1x (ic09)
        (b"ic08", 256),
        (b"ic13", 128),  # right artwork colour, wrong physical size
    ],
)
def test_generator_detects_one_stale_icns_representation(
    generator: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    entry: bytes,
    pixels: int,
) -> None:
    monkeypatch.setattr(
        generator,
        "render_logo",
        lambda _branding, size: Image.new("RGBA", (size, size), generator.NAVY),
    )
    branding = tmp_path / "assets" / "branding"
    branding.mkdir(parents=True)
    (branding / "logo.svg").write_bytes(b"<svg/>")
    generator.write_assets(tmp_path)
    assert generator.find_stale_assets(tmp_path) == []

    icns = "ui/src-tauri/icons/icon.icns"
    colour = generator.NAVY if pixels == 128 else "red"
    _replace_icns_entry(
        tmp_path / icns, entry, Image.new("RGBA", (pixels, pixels), colour)
    )
    assert generator.find_stale_assets(tmp_path) == [icns]


@pytest.mark.parametrize("size", [0, -1, True, 16.0])
def test_render_rejects_invalid_sizes(generator: ModuleType, size: object) -> None:
    with pytest.raises(ValueError, match="size"):
        generator.render_logo(BRANDING_DIR, size)
