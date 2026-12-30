"""Rebuild README loops from reviewed tour-average exports with FFmpeg.

Run python -m scripts.build_readme_showcase_assets SOURCE_DIRECTORY.
Keep originals outside the checkout. Review provenance and decoded frames
before adding a digest. A matching filename alone cannot establish consent.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

OUTPUT = Path(__file__).resolve().parents[1] / "assets/readme/showcase"
# December 29, 2026 exports. Filename, SHA-256, output stem, width, frame rate, PTS scale.
PREVIEWS = (
    (
        "01_Impact_and_Club_Parameters.mp4",
        "3b50eca914f18b2680b6778e54500d9815a28dc3b8501d5e35a10658157cf6d5",
        "impact",
        864,
        15,
        0.72,
    ),
    (
        "02_Ball_Flight_Clean_Tracer.mp4",
        "a46fb4ab6904f8fc830b0709fe3b2f7b8836e8d85439066295e4b03732294953",
        "swing",
        768,
        12,
        0.72,
    ),
    (
        "05_Ground_Reaction_Forces_and_CoP.mp4",
        "21e486f056f2af2da8cd080e77c6114c7c302168d7b6265335d94e6ddfda2f54",
        "ground-reaction",
        864,
        15,
        0.72,
    ),
    (
        "06_Joint_Torques_and_Kinematic_Sequence.mp4",
        "8ceb2520a9618abc359cda66341a1446a92b7f363528b621f62a8b6e07fd202e",
        "sequence",
        864,
        15,
        0.72,
    ),
    (
        "07_Tension_and_Compression_Shading.mp4",
        "12a882a4f1f89583e463aa7305140cd7bf322355b1e0357211b0cdf99d419976",
        "axial-loads",
        864,
        15,
        0.72,
    ),
    (
        "09_Shaft_Fitting_4Flex_Comparison.mp4",
        "28e2a19e2463887ae5e1e3012c9a6447b8134f854f957011c97e51f5fca21bee",
        "shaft-flex",
        832,
        12,
        0.60,
    ),
)


def build(source: Path) -> None:
    """Check the entire input set before replacing any published preview."""
    for filename, digest, *_ in PREVIEWS:
        with (source / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unreviewed source: {filename}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        palette = Path(tmp) / "palette.png"
        for filename, _, stem, width, fps, pts_scale in PREVIEWS:
            clip = [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source / filename),
            ]
            filters = f"setpts={pts_scale}*PTS,fps={fps},scale={width}:-2:flags=lanczos"
            subprocess.run(
                [*clip, "-vf", f"{filters},palettegen", str(palette)], check=True
            )
            preview_file = Path(tmp) / f"{stem}.webp"
            subprocess.run(
                [
                    *clip,
                    "-i",
                    str(palette),
                    "-filter_complex",
                    f"[0:v]{filters}[v];[v][1:v]paletteuse=dither=none",
                    "-c:v",
                    "libwebp_anim",
                    "-quality",
                    "62" if stem == "swing" else "76",
                    "-loop",
                    "0",
                    str(preview_file),
                ],
                check=True,
            )
            if preview_file.stat().st_size >= 2_500_000:
                raise ValueError(
                    f"Preview exceeds size budget: {stem} {preview_file.stat().st_size}"
                )
            preview_file.replace(OUTPUT / preview_file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    build(parser.parse_args().source)
