"""Deterministic 1280x640 social-preview PNG generator (#16465).

Renders the checked-in LaTeX/mathtext source in
``social_preview_source.tex`` (next to this script) into
``social-preview-upstreamdrift.png``. Rendering depends only on the
checked-in source, the checked-in logo, and the bundled matplotlib
fonts, and the PNG is re-encoded through Pillow with no metadata, so
repeated runs in the same environment produce byte-identical output.

Usage:
    python assets/branding/generate_social_preview.py
    python assets/branding/generate_social_preview.py --output out.png
"""

from __future__ import annotations

import argparse
import io
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

WIDTH_PX = 1280
HEIGHT_PX = 640
DPI = 100
MAX_BYTES = 1_000_000
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = SCRIPT_DIR / "social_preview_source.tex"
DEFAULT_OUTPUT = SCRIPT_DIR / "social-preview-upstreamdrift.png"
LOGO_PATH = SCRIPT_DIR / "logo.png"

_REQUIRED_FIELDS = (
    "SocialPreviewTitle",
    "SocialPreviewSubtitle",
    "SocialPreviewTagline",
    "SocialPreviewMath",
)
_COMMAND_RE = re.compile(r"\\newcommand\{\\(?P<name>\w+)\}\{(?P<value>.*)\}")


@dataclass(frozen=True)
class SocialPreviewSpec:
    """Validated social-preview text content."""

    title: str
    subtitle: str
    tagline: str
    math_text: str


def _validate_spec(spec: SocialPreviewSpec) -> None:
    """Precondition: every field is non-empty; math is delimited."""
    for field_name, value in (
        ("title", spec.title),
        ("subtitle", spec.subtitle),
        ("tagline", spec.tagline),
        ("math_text", spec.math_text),
    ):
        if not value or not value.strip():
            msg = f"{field_name} must be non-empty"
            raise ValueError(msg)
    if not (spec.math_text.startswith("$") and spec.math_text.endswith("$")):
        msg = "math_text must be delimited by $...$"
        raise ValueError(msg)


def load_source(source_path: Path) -> SocialPreviewSpec:
    """Parse the checked-in LaTeX source into a validated spec.

    Raises:
        ValueError: if a required ``\\newcommand`` is missing or
            duplicated, or any extracted value is empty.
    """
    text = source_path.read_text(encoding="utf-8")
    values: dict[str, str] = {}
    for match in _COMMAND_RE.finditer(text):
        name = match.group("name")
        value = match.group("value").strip()
        if name in values:
            msg = f"duplicate SocialPreview command: {name}"
            raise ValueError(msg)
        values[name] = value
    missing = [name for name in _REQUIRED_FIELDS if name not in values]
    if missing:
        msg = f"missing SocialPreview commands: {', '.join(missing)}"
        raise ValueError(msg)
    spec = SocialPreviewSpec(
        title=values["SocialPreviewTitle"],
        subtitle=values["SocialPreviewSubtitle"],
        tagline=values["SocialPreviewTagline"],
        math_text=values["SocialPreviewMath"],
    )
    _validate_spec(spec)
    return spec


def _gradient() -> np.ndarray:
    """Vertical navy-to-deep-blue gradient matching the brand palette."""
    top = np.array([36, 80, 138], dtype=float) / 255.0  # #24508a
    bottom = np.array([18, 41, 75], dtype=float) / 255.0  # #12294b
    strip = np.linspace(0.0, 1.0, HEIGHT_PX)[:, None, None]
    image = top[None, None, :] * (1.0 - strip) + bottom[None, None, :] * strip
    return np.repeat(image, WIDTH_PX, axis=1)


def _render_fig(spec: SocialPreviewSpec) -> plt.Figure:
    fig = plt.figure(figsize=(WIDTH_PX / DPI, HEIGHT_PX / DPI), dpi=DPI)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, WIDTH_PX)
    ax.set_ylim(0, HEIGHT_PX)
    ax.axis("off")
    ax.imshow(
        _gradient(),
        extent=(0.0, float(WIDTH_PX), 0.0, float(HEIGHT_PX)),
        origin="upper",
        aspect="auto",
        zorder=0,
    )
    # Brand swing arc: a green curve under the text block.
    x = np.linspace(40, 760, 400)
    y = 120 + 36 * np.sin((x - 40) / 720.0 * np.pi)
    ax.plot(x, y, color="#2fbf71", lw=5, solid_capstyle="round")
    ax.text(
        64,
        470,
        spec.title,
        fontsize=64,
        fontweight="bold",
        color="white",
        va="center",
        ha="left",
    )
    ax.text(
        66,
        392,
        spec.subtitle,
        fontsize=27,
        color="#dbeafe",
        va="center",
        ha="left",
    )
    ax.text(
        66,
        332,
        spec.tagline,
        fontsize=16,
        color="#93c5fd",
        va="center",
        ha="left",
    )
    ax.text(
        66,
        262,
        spec.math_text,
        fontsize=24,
        color="white",
        va="center",
        ha="left",
    )
    if LOGO_PATH.is_file():
        inset = fig.add_axes((0.715, 0.27, 0.23, 0.46))
        inset.imshow(_logo_pixels())
        inset.patch.set_alpha(0.0)
        inset.axis("off")
    return fig


def _logo_pixels() -> np.ndarray:
    """Return the logo as RGBA pixels; its corners are already transparent."""
    with Image.open(LOGO_PATH) as opened:
        return np.asarray(opened.convert("RGBA"))


def render(spec: SocialPreviewSpec, destination: Path) -> Path:
    """Render ``spec`` to ``destination`` as an exact 1280x640 PNG.

    Postcondition: the written file is a 1280x640 PNG under 1 MB.
    """
    _validate_spec(spec)
    fig = _render_fig(spec)
    try:
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=DPI)
    finally:
        plt.close(fig)
    buffer.seek(0)
    with Image.open(buffer) as rendered:
        image = rendered.convert("RGB")
    if image.size != (WIDTH_PX, HEIGHT_PX):
        msg = f"rendered size {image.size} != {(WIDTH_PX, HEIGHT_PX)}"
        raise ValueError(msg)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG", optimize=True)
    size = destination.stat().st_size
    if size >= MAX_BYTES:
        msg = f"rendered PNG is {size} bytes, expected < {MAX_BYTES}"
        raise ValueError(msg)
    return destination


def main(argv: list[str] | None = None) -> int:
    """Generate the social-preview PNG from the checked-in source."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    spec = load_source(args.source)
    render(spec, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
