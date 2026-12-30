"""Prepare a local C3D point capture for the offline SwingLab coaching viewer."""

import argparse
import math
from pathlib import Path

from src.shared.python.motion_capture.swinglab_parsers import (
    ParsedMocapTrajectory,
    parse_c3d_file,
)


def viewer_text(data: ParsedMocapTrajectory) -> str:
    """Return metre-scale RW3 position channels, retaining missing frames as gaps."""
    labels = data.marker_labels
    if len(set(labels)) != len(labels) or any(
        not name or name.strip() != name or "|" in name or not name.isprintable()
        for name in labels
    ):
        raise ValueError("Expected unique marker labels without separators")
    header = "\t".join(f"{name}|{axis}" for name in labels for axis in "XYZ")
    rows = [
        "\t".join(str(float(v)) if math.isfinite(v) else "" for v in frame.flat)
        for frame in data.positions_m
    ]
    return (
        "\n".join(
            [
                "[Units]",
                "m",
                "[Sample Rate]",
                str(data.sample_rate_hz),
                "[Data]",
                header,
                *rows,
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("capture", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    text = viewer_text(parse_c3d_file(args.capture, allowed_root=args.capture.parent))
    with args.output.open("x", encoding="utf-8") as out:
        out.write(text)
