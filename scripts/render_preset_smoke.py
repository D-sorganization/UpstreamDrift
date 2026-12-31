"""Measure a pinned synthetic raster on the nightly fleet-render lane (#17992)."""

import argparse
import hashlib
import json
import os
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from src.shared.python.fleet_render.qc import read_quarantine, write_receipt

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "src/config/render/presets/smoke-profile.json"
SCENE = PROFILE.with_name("smoke-scene.json")
WORKFLOW = "D-sorganization/UpstreamDrift/.github/workflows/render-preset-smoke.yml@refs/heads/main"
PRESET = "synthetic-raster"


def _frame(ball_x: int, bend: int) -> dict[str, Any]:
    """Rasterize the markers at 1 mm per pixel and measure the decoded rows."""
    width = 64
    image = bytearray(width * 16)
    image[12 * width + ball_x] = 255
    for y in range(11):
        image[y * width + 16 + round(bend * (5 - abs(y - 5)) / 5)] = 128
    rows = [image[i : i + width] for i in range(0, len(image), width)]
    x, y = next((row.index(255), i) for i, row in enumerate(rows) if 255 in row)
    chord = (rows[0].index(128) + rows[10].index(128)) / 2
    return {
        "ball_pos_m": [x / 1000, y / 1000, 0],
        "shaft_deflection_m": (rows[5].index(128) - chord) / 1000,
    }


def observe(commit: str, run_id: str) -> dict[str, Any]:
    """Render an independent sequence and record the bytes used for its locks."""
    scene = SCENE.read_bytes()
    frames = {name: _frame(*args) for name, args in json.loads(scene).items()}
    return {
        "preset_id": PRESET,
        "qc_profile": "raster-v1",
        "commit": commit,
        "run_id": run_id,
        "frame_count": len(frames),
        "keyframes": frames,
        "asset_locks": {"scene": hashlib.sha256(scene).hexdigest()},
        "dependency_locks": {
            "renderer": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        },
        "qc_visual": len({f["shaft_deflection_m"] for f in frames.values()}) > 1,
    }


def run(destination: Path, commit: str, today: date) -> bool:
    """Run local QC or a scheduled replay, retaining any earlier deadline."""
    profile = json.loads(PROFILE.read_bytes())
    if profile["preset_id"] != PRESET:
        raise ValueError("Unexpected smoke profile")
    scheduled = (
        os.getenv("GITHUB_EVENT_NAME") == "schedule"
        and os.getenv("GITHUB_WORKFLOW_REF") == WORKFLOW
        and os.getenv("GITHUB_SHA") == commit
    )
    deadline = read_quarantine(destination, PRESET)
    first = observe(commit, "initial")
    replay = observe(commit, "replay") if scheduled else None
    receipt = write_receipt(
        destination,
        profile,
        first,
        today=today,
        replay=replay,
        scheduled=scheduled,
        quarantine_until=deadline,
    )
    return receipt["status"] == "pass"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("commit")
    args = parser.parse_args()
    raise SystemExit(
        0 if run(args.destination, args.commit, datetime.now(UTC).date()) else 1
    )
