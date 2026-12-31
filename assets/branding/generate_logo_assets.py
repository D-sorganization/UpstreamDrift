"""Generate every UpstreamDrift logo raster and icon from the SVG sources.

``logo.svg`` is the master mark. ``logo-small.svg`` is the same mark drawn
heavier and without the ball for frames of ``SMALL_MAX_PX`` or less. Edit those
two files, run this script, and commit the results. ``ASSETS`` lists every file
it writes.

Usage:
    python3 assets/branding/generate_logo_assets.py          # write all assets
    python3 assets/branding/generate_logo_assets.py --check  # report stale ones

Rendering needs PyQt6 (its QtSvg module). It runs headless.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from PIL import IcnsImagePlugin, Image, ImageChops, ImageStat

REPO_ROOT = Path(__file__).resolve().parents[2]
BRANDING = "assets/branding"
LAUNCHER = "src/launchers/assets"
TAURI = "ui/src-tauri/icons"
WEB = "ui/public"

NAVY = "#12294b"
SMALL_MAX_PX = 24
# Small frames are drawn larger and averaged down; big ones need only Qt's own
# anti-aliasing.
SUPERSAMPLE = 4
SUPERSAMPLE_MAX_PX = 128
# Mean 8-bit channel difference allowed for anti-aliasing between Qt versions.
MAX_MEAN_DIFFERENCE = 2.0

ICO_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
FAVICON_SIZES = (16, 24, 32, 48)
# The (width, height, scale) entries Pillow writes into an ICNS container, from
# 16@2x upwards. Entries with equal pixel sizes are still separate chunks.
ICNS_REPRESENTATIONS = (
    (16, 16, 2),
    (32, 32, 2),
    (128, 128, 1),
    (128, 128, 2),
    (256, 256, 1),
    (256, 256, 2),
    (512, 512, 1),
    (512, 512, 2),
)
ICNS_SIZES = tuple(sorted({width * scale for width, _, scale in ICNS_REPRESENTATIONS}))


@dataclass(frozen=True)
class RasterAsset:
    """One generated file: its repository path and the pixel sizes it holds."""

    path: str
    sizes: tuple[int, ...]
    opaque: bool = False


ASSETS: tuple[RasterAsset, ...] = (
    RasterAsset(f"{BRANDING}/logo.png", (512,)),
    RasterAsset(f"{LAUNCHER}/golf_logo.png", (512,)),
    RasterAsset(f"{LAUNCHER}/golf_logo.ico", ICO_SIZES),
    RasterAsset(f"{LAUNCHER}/golf_suite_unified.ico", ICO_SIZES),
    RasterAsset(f"{LAUNCHER}/favicon.ico", FAVICON_SIZES),
    RasterAsset(f"{WEB}/favicon.ico", FAVICON_SIZES),
    # iOS paints transparent corners black, so this one fills its square.
    RasterAsset(f"{WEB}/apple-touch-icon.png", (180,), opaque=True),
    RasterAsset(f"{TAURI}/icon.png", (512,)),
    RasterAsset(f"{TAURI}/icon.ico", ICO_SIZES),
    RasterAsset(f"{TAURI}/icon.icns", ICNS_SIZES),
    RasterAsset(f"{TAURI}/32x32.png", (32,)),
    RasterAsset(f"{TAURI}/64x64.png", (64,)),
    RasterAsset(f"{TAURI}/128x128.png", (128,)),
    RasterAsset(f"{TAURI}/128x128@2x.png", (256,)),
    RasterAsset(f"{TAURI}/StoreLogo.png", (50,)),
    *(
        RasterAsset(f"{TAURI}/Square{size}x{size}Logo.png", (size,))
        for size in (30, 44, 71, 89, 107, 142, 150, 284, 310)
    ),
)
SVG_COPIES: tuple[str, ...] = (f"{WEB}/app-icon.svg", "assets/logos/golf_logo.svg")


def render_logo(branding_dir: Path, size: int) -> Image.Image:
    """Return the logo as a ``size`` x ``size`` RGBA image.

    Raises:
        ValueError: if ``size`` is not a positive int or the SVG is invalid.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError(f"size must be a positive int, got {size!r}")

    from PyQt6.QtGui import QImage, QPainter
    from PyQt6.QtSvg import QSvgRenderer

    name = "logo-small.svg" if size <= SMALL_MAX_PX else "logo.svg"
    renderer = QSvgRenderer(str(branding_dir / name))
    if not renderer.isValid():
        raise ValueError(f"invalid or missing SVG source: {branding_dir / name}")
    scale = SUPERSAMPLE if size <= SUPERSAMPLE_MAX_PX else 1
    canvas_px = size * scale
    canvas = QImage(canvas_px, canvas_px, QImage.Format.Format_RGBA8888_Premultiplied)
    canvas.fill(0)
    painter = QPainter(canvas)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter)
    painter.end()
    bits = canvas.constBits()
    if bits is None:
        raise ValueError("Qt returned an empty image")
    raw = bits.asstring(canvas.sizeInBytes())
    # Downsample while premultiplied so edges do not pick up dark fringes.
    image = Image.frombytes("RGBa", (canvas_px, canvas_px), raw)
    return image.reduce(scale).convert("RGBA")


def _frames(asset: RasterAsset, branding_dir: Path) -> dict[int, Image.Image]:
    frames = {size: render_logo(branding_dir, size) for size in asset.sizes}
    if not asset.opaque:
        return frames
    return {
        size: Image.alpha_composite(Image.new("RGBA", frame.size, NAVY), frame)
        for size, frame in frames.items()
    }


def _save(asset: RasterAsset, frames: dict[int, Image.Image], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    largest = frames[max(frames)]
    others = [frame for frame in frames.values() if frame is not largest]
    if path.suffix == ".ico":
        largest.save(
            path, sizes=[(size, size) for size in frames], append_images=others
        )
    elif path.suffix == ".icns":
        largest.save(path, append_images=others)
    else:
        image = largest.convert("RGB") if asset.opaque else largest
        image.save(path, optimize=True)


Representation = tuple[int, int, int]  # (width, height, scale)


def _load_frames(path: Path) -> dict[Representation, Image.Image]:
    """Return every representation stored in ``path``, decoded to RGBA."""
    with Image.open(path) as image:
        if path.suffix == ".png":
            return {(image.width, image.height, 1): image.convert("RGBA")}
        sizes = sorted(image.info["sizes"])
    frames = {}
    for size in sizes:
        width, height = size[:2]
        scale = size[2] if len(size) > 2 else 1  # ICO sizes carry no scale
        # Reopen per frame: Pillow keeps the first decoded frame of an ICNS.
        with Image.open(path) as image:
            image.size = (width, height)  # type: ignore[misc]
            if isinstance(image, IcnsImagePlugin.IcnsImageFile):
                image.load(scale=scale)
            frames[(width, height, scale)] = image.convert("RGBA")
    return frames


def _matches(path: Path, expected: dict[int, Image.Image]) -> bool:
    """Tell whether ``path`` holds exactly the expected representations.

    ``expected`` maps a physical pixel size to its image. Every representation
    in the file is compared with the image of its own physical size.
    """
    if not path.is_file():
        return False
    actual = _load_frames(path)
    representations: tuple[Representation, ...] = (
        ICNS_REPRESENTATIONS
        if path.suffix == ".icns"
        else tuple((size, size, 1) for size in expected)
    )
    if actual.keys() != set(representations):
        return False
    for (width, height, scale), frame in actual.items():
        if frame.size != (width * scale, height * scale):
            return False
        difference = ImageChops.difference(frame, expected[width * scale])
        if max(ImageStat.Stat(difference).mean) > MAX_MEAN_DIFFERENCE:
            return False
    return True


def write_assets(repo_root: Path) -> None:
    """Write every raster in ``ASSETS`` and every SVG copy under ``repo_root``."""
    branding_dir = repo_root / BRANDING
    for asset in ASSETS:
        _save(asset, _frames(asset, branding_dir), repo_root / asset.path)
    for copy in SVG_COPIES:
        (repo_root / copy).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(branding_dir / "logo.svg", repo_root / copy)


def find_stale_assets(repo_root: Path) -> list[str]:
    """Return the sorted paths that are missing or differ from the SVG sources."""
    branding_dir = repo_root / BRANDING
    stale = [
        asset.path
        for asset in ASSETS
        if not _matches(repo_root / asset.path, _frames(asset, branding_dir))
    ]
    master = (branding_dir / "logo.svg").read_bytes()
    for copy in SVG_COPIES:
        path = repo_root / copy
        if not path.is_file() or path.read_bytes() != master:
            stale.append(copy)
    return sorted(stale)


def main(argv: list[str] | None = None) -> int:
    """Write the assets, or with ``--check`` exit 1 when any is stale."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report stale assets")
    args = parser.parse_args(argv)
    if not args.check:
        write_assets(REPO_ROOT)
        return 0
    stale = find_stale_assets(REPO_ROOT)
    for path in stale:
        sys.stderr.write(f"stale logo asset: {path}\n")
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
