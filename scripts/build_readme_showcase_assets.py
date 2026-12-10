"""Build the README forces/torques 60/40 split-pane GIF (#16467).

Composes only already-committed evidence, so the README asset stays
reproducible: the left 60% pane cycles frames of the committed
ground-support tracking playback GIF, and the right 40% pane holds the
committed GCV-19 forces-showcase impact frame (GRF, club-forces, and
clean tiles from ``scripts/render_forces_showcase.py``).

Run from the repository root:

    python -m scripts.build_readme_showcase_assets
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
LEFT_GIF = (
    ROOT
    / "docs/development/full_body_models/evidence/ground_support/tracking_playback.gif"
)
RIGHT_STILL = ROOT / "docs/development/evidence/gcv19_showcase_driver_impact.png"
OUT_GIF = ROOT / "assets/readme/forces_torques_split_pane.gif"

LEFT_FRACTION = 0.6
SIZE = (800, 480)
FRAME_STRIDE = 4
DURATION_MS = 120

# The GCV-19 impact strip is a 4-column by 3-row tile grid
# (columns: MuJoCo, Drake, Pinocchio, OpenSim; rows: grf, club_forces,
# clean). The right pane stacks the MuJoCo grf (joint-torque) tile over
# the MuJoCo club_forces tile so both overlays stay legible.
_GRID_COLS = 4
_GRID_ROWS = 3
_RIGHT_ROWS = (0, 1)


def compose_split_pane(
    left_frames: list[Image.Image],
    right: Image.Image,
    size: tuple[int, int] = SIZE,
) -> Image.Image:
    """Return one frame: left pane 60% wide, right pane the remaining 40%.

    Preconditions: at least one left frame and a positive size.
    Postcondition: the result is exactly ``size`` and the pane boundary
    sits at ``round(LEFT_FRACTION * width)``.
    """
    if not left_frames:
        raise ValueError("at least one left frame is required")
    width, height = size
    if width <= 0 or height <= 0:
        raise ValueError("size must be positive")
    split = round(LEFT_FRACTION * width)
    frame = Image.new("RGB", size)
    left = ImageOps.fit(left_frames[0].convert("RGB"), (split, height))
    frame.paste(left, (0, 0))
    right_pane = ImageOps.fit(right.convert("RGB"), (width - split, height))
    frame.paste(right_pane, (split, 0))
    return frame


def _right_pane(still: Image.Image) -> Image.Image:
    """Stack the MuJoCo grf tile over the MuJoCo club_forces tile."""
    width, height = still.size
    tile_w, tile_h = width // _GRID_COLS, height // _GRID_ROWS
    tiles = [
        still.crop((0, row * tile_h, tile_w, (row + 1) * tile_h)) for row in _RIGHT_ROWS
    ]
    stacked = Image.new("RGB", (tile_w, tile_h * len(tiles)))
    for index, tile in enumerate(tiles):
        stacked.paste(tile.convert("RGB"), (0, index * tile_h))
    return stacked


def _left_frames() -> list[Image.Image]:
    frames: list[Image.Image] = []
    with Image.open(LEFT_GIF) as gif:
        for index in range(0, gif.n_frames, FRAME_STRIDE):
            gif.seek(index)
            frames.append(gif.convert("RGB").copy())
    return frames


def main() -> None:
    """Compose the split-pane GIF from committed evidence and write it."""
    frames = _left_frames()
    with Image.open(RIGHT_STILL) as still:
        right = _right_pane(still.convert("RGB").copy())
    composed = [compose_split_pane([frame], right) for frame in frames]
    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    composed[0].save(
        OUT_GIF,
        save_all=True,
        append_images=composed[1:],
        duration=DURATION_MS,
        loop=0,
    )
    print(f"wrote {OUT_GIF} ({len(composed)} frames, {SIZE[0]}x{SIZE[1]})")


if __name__ == "__main__":
    main()
