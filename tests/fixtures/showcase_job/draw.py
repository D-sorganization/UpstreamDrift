"""Synthetic stage: one flat frame in the colour from colour.txt."""

from __future__ import annotations

from pathlib import Path
import sys

from PIL import Image, ImageDraw


def main() -> None:
    out, job_dir = Path(sys.argv[1]), Path(sys.argv[2])
    suffix = sys.argv[3] if len(sys.argv) > 3 else ""
    colour = tuple(int(v) for v in (job_dir / "colour.txt").read_text().split())
    image = Image.new("RGB", (192, 128), colour)
    if suffix:
        ImageDraw.Draw(image).text((4, 4), "LIGHTWEIGHT PREVIEW", fill=(255, 190, 50))
    image.save(out / "frames" / f"00000{suffix}.png")


if __name__ == "__main__":
    main()
