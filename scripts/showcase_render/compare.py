"""SSIM of rendered frames against goldens: full frame and worst tile (#18279).

python3 -m scripts.showcase_render.compare GOLDEN DIR --min-full F --min-tile T

Exit codes: 0 every frame passes, 1 a frame is below a threshold, 2 bad input.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from PIL import Image

WINDOW = 8
TILE = 64


@dataclass(frozen=True)
class Score:
    """Mean SSIM over the frame and over its worst tile (1.0 is identical)."""

    full: float
    worst_tile: float


def _luma(frame: np.ndarray) -> np.ndarray:
    return frame[..., :3].astype(np.float64) @ np.array([0.299, 0.587, 0.114])


def _box(values: np.ndarray) -> np.ndarray:
    """Mean of every ``WINDOW`` square, from an integral image."""
    total = np.pad(values, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    w = WINDOW
    return (total[w:, w:] - total[:-w, w:] - total[w:, :-w] + total[:-w, :-w]) / w**2


def ssim(golden: np.ndarray, other: np.ndarray) -> Score:
    """Score two ``(H, W, 3)`` frames. Precondition: same size, at least a window."""
    if golden.shape != other.shape or min(golden.shape[:2]) < WINDOW:
        raise ValueError(f"frame size differs: {golden.shape} and {other.shape}")
    a, b = _luma(golden), _luma(other)
    mean_a, mean_b = _box(a), _box(b)
    var_a = _box(a * a) - mean_a**2
    var_b = _box(b * b) - mean_b**2
    cov = _box(a * b) - mean_a * mean_b
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    top = (2 * mean_a * mean_b + c1) * (2 * cov + c2)
    values = top / ((mean_a**2 + mean_b**2 + c1) * (var_a + var_b + c2))
    height, width = values.shape
    tiles = [
        values[y : y + TILE, x : x + TILE].mean()
        for y in range(0, height, TILE)
        for x in range(0, width, TILE)
    ]
    return Score(float(values.mean()), float(min(tiles)))


def _read(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def compare_folders(golden: Path, other: Path) -> dict[str, Score]:
    """Score every golden PNG against the same relative path under ``other``.

    Raises ``FileNotFoundError`` for no goldens or a missing candidate frame.
    """
    names = sorted(p.relative_to(golden) for p in golden.rglob("*.png"))
    if not names:
        raise FileNotFoundError(f"no golden frames in {golden}")
    return {n.as_posix(): ssim(_read(golden / n), _read(other / n)) for n in names}


def main(argv: Sequence[str] | None = None) -> int:
    """Compare two folders; see the module docstring for exit codes."""
    parser = argparse.ArgumentParser(prog="showcase_compare")
    parser.add_argument("golden", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--min-full", type=float, required=True)
    parser.add_argument("--min-tile", type=float, required=True)
    args = parser.parse_args(argv)
    try:
        scores = compare_folders(args.golden, args.candidate)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    failed = 0
    for name, score in scores.items():
        bad = score.full < args.min_full or score.worst_tile < args.min_tile
        failed += bad
        verdict = "FAIL" if bad else "ok"
        print(f"{verdict} {name} full={score.full:.5f} tile={score.worst_tile:.5f}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
