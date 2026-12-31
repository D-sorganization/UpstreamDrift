#!/usr/bin/env python3
"""Golf Modeling Suite - Unified Setup Script.

Syncs repository state, resolves the application icon, and creates desktop shortcuts.

Refactored to address DRY and Orthogonality violations identified in the
Pragmatic Programmer assessment (2026-01-23).
"""

from __future__ import annotations

import pathlib
import platform
import subprocess
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage

# Configure logging
from src.shared.python.gui_pkg.launcher_utils import (
    check_python_dependencies,
    get_repo_root,
    git_sync_repository,
)
from src.shared.python.logging_pkg.logging_config import get_logger, setup_logging

setup_logging()
logger = get_logger(__name__)


def _apply_icon_optimizations(img: PILImage, size: int) -> PILImage:
    """Apply size-specific optimizations to an icon image.

    Args:
        img: Resized image.
        size: Target size in pixels.

    Returns:
        Optimized PIL Image.
    """
    if not (img is not None):
        raise ValueError("Image cannot be None")
    if not (size is not None):
        raise ValueError("size must be provided")
    if not isinstance(size, int):
        raise ValueError("size must be an integer")
    if not (size > 0):
        raise ValueError("size must be strictly positive")

    from PIL import ImageEnhance, ImageFilter

    if size <= 32:
        # Small icons need aggressive sharpening and contrast
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(1.2)
        img = img.filter(ImageFilter.UnsharpMask(radius=0.5, percent=200, threshold=0))
        img = img.filter(ImageFilter.SHARPEN)
    elif size <= 64:
        # Medium icons need moderate sharpening
        img = img.filter(ImageFilter.UnsharpMask(radius=0.8, percent=125, threshold=2))
    return img


def create_optimized_icon(source_path: pathlib.Path, output_path: pathlib.Path) -> bool:
    """Generate a Windows-optimized .ico file with correct mipmaps and sharpening.

    Orthogonality: Decouples image processing from file system management.
    """
    if not (source_path is not None):
        raise ValueError("Source path must not be None")
    if not (output_path is not None):
        raise ValueError("Output path must not be None")
    if not isinstance(source_path, pathlib.Path):
        raise ValueError("source_path must be a Path object")
    if not isinstance(output_path, pathlib.Path):
        raise ValueError("output_path must be a Path object")

    if not source_path.exists():
        logger.error(f"Source image not found: {source_path}")
        return False

    try:
        from PIL import Image
        from PIL.Image import Resampling

        img = Image.open(source_path)
        if img.mode != "RGBA":
            # Type ignore because PIL types can be complex
            img = img.convert("RGBA")  # type: ignore[assignment]

        sizes = [256, 128, 64, 48, 32, 24, 16]
        icon_images = []

        for size in sizes:
            resized = img.resize((size, size), Resampling.LANCZOS)
            optimized = _apply_icon_optimizations(resized, size)
            icon_images.append(optimized)

        # Sort by size descending (standard practice for ICO)
        icon_images.sort(key=lambda x: x.width, reverse=True)

        # Ensure output directory exists
        out_dir = output_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        icon_images[0].save(
            output_path,
            format="ICO",
            sizes=[(i.width, i.height) for i in icon_images],
            append_images=icon_images[1:],
        )

        logger.info(f"Generated optimized icon: {output_path}")
        return True

    except Exception as e:  # noqa: BLE001
        logger.exception(f"Failed to generate icon: {e}")
        return False


def create_shortcut_windows(
    target_script: str,
    working_dir: pathlib.Path,
    icon_path: pathlib.Path,
    description: str,
) -> bool:
    """Create a desktop shortcut using PowerShell interaction."""
    if not (target_script):
        raise ValueError("Target script must not be empty")
    if not (working_dir is not None):
        raise ValueError("Working directory must be provided")
    if not (icon_path is not None):
        raise ValueError("Icon path must be provided")
    if not isinstance(target_script, str):
        raise ValueError("target_script must be a string")
    if not isinstance(working_dir, pathlib.Path):
        raise ValueError("working_dir must be a Path object")
    if not isinstance(icon_path, pathlib.Path):
        raise ValueError("icon_path must be a Path object")
    if not isinstance(description, str):
        raise ValueError("description must be a string")

    python_exe = sys.executable

    # PowerShell script to create shortcut
    ps_script = f"""
    $WshShell = New-Object -comObject WScript.Shell
    $Desktop = [Environment]::GetFolderPath("Desktop")
    $ShortcutPath = Join-Path $Desktop "Golf Modeling Suite.lnk"
    $Shortcut = $WshShell.CreateShortcut($ShortcutPath)
    $Shortcut.TargetPath = '{python_exe}'
    $Shortcut.Arguments = '"{target_script}"'
    $Shortcut.WorkingDirectory = '{working_dir}'
    $Shortcut.IconLocation = '{icon_path}'
    $Shortcut.Description = '{description}'
    $Shortcut.Save()
    """

    try:
        subprocess.run(
            ["powershell", "-Command", ps_script],
            check=True,
            capture_output=True,
        )
        logger.info("Desktop shortcut created successfully.")
        return True
    except subprocess.CalledProcessError as e:
        err = e.stderr
        error_msg = err.decode("utf-8", errors="replace") if err else "Unknown error"
        logger.error(f"Failed to create shortcut: {e}\n{error_msg}")
        return False


def _find_source_image(repo_root: pathlib.Path) -> pathlib.Path | None:
    """Find the best available source image for icon generation."""
    asset_dir = repo_root / "src" / "launchers" / "assets"
    potential_sources = [
        asset_dir / "golf_logo.png",
        repo_root / "assets" / "branding" / "logo.png",
    ]
    for src in potential_sources:
        if src.exists():
            logger.info(f"Using source image: {src.name}")
            return src
    return None


def _resolve_shortcut_icon(repo_root: pathlib.Path) -> pathlib.Path:
    """Return the icon the desktop shortcut should use.

    The committed ICOs come from the SVG branding sources, so setup uses them
    as they are and never rewrites them.

    Postcondition: nothing under the tracked asset directory is written. The
    returned path may not exist when there is neither a shipped icon nor a
    usable source image.
    """
    asset_dir = repo_root / "src" / "launchers" / "assets"
    for name in ("golf_suite_unified.ico", "golf_logo.ico"):
        shipped = asset_dir / name
        if shipped.exists():
            logger.info(f"Using shipped icon: {shipped.name}")
            return shipped

    generated = repo_root / "build" / "icons" / "golf_suite_unified.ico"
    source = _find_source_image(repo_root)
    if source:
        create_optimized_icon(source, generated)
    return generated


def main() -> int:
    """Main setup procedure.

    Broken down to address God Function violation (Orthogonality).
    """
    logger.info("Initializing Golf Modeling Suite setup...")

    # 1. Sync repository
    git_sync_repository()

    # 2. Check dependencies
    if not check_python_dependencies(["PIL"], install_missing=True):
        return 1

    # 3. Resolve Paths
    repo_root = get_repo_root()
    target_launch_script = repo_root / "launch_golf_suite.py"

    # 4. Resolve Icon
    output_icon = _resolve_shortcut_icon(repo_root)

    # 5. Create Desktop Shortcut (Windows only)
    if platform.system() == "Windows":
        try:
            script_path = str(target_launch_script.relative_to(repo_root))
        except ValueError:
            script_path = str(target_launch_script)

        create_shortcut_windows(
            target_script=script_path,
            working_dir=repo_root,
            icon_path=output_icon if output_icon.exists() else pathlib.Path(""),
            description="Launch the Unified Golf Modeling Suite",
        )
    else:
        logger.info(f"Desktop integration for {platform.system()} not yet implemented.")

    logger.info("Setup complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
