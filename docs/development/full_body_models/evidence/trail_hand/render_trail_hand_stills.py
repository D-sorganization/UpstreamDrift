#!/usr/bin/env python3
"""Before and after stills of the trail hand, three golf views (#15278).

From the repository root, headless (the two cases are posed at once)::

    PYTHONPATH=. python3 \\
        docs/development/full_body_models/evidence/trail_hand/render_trail_hand_stills.py

Each still has the hand before #15278 on the left and the shipped hand on the
right, at one scale; the lead hand is blue, the trail hand skin-coloured. The
measures of both go to the manifest beside them. All settings:
``scripts/config/trail_hand_stills.json``.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from src.shared.python.model_appearance.hand_backends import trail_hand_stills as stills
from src.shared.python.model_appearance.hand_backends.comparison import club_under_hand
from src.shared.python.model_appearance.hand_backends.preview import (
    render_shaded_scene_rgb,
)

ROOT = Path(__file__).resolve().parents[5]


def _posed(case: str) -> tuple[list, dict[str, float]]:
    """The meshes and colours of ``case``, hands first, and its measures."""
    colours = stills.load_stills_settings()["hand_rgb"]
    spec, pair = stills.build_case(case)
    hands = [(pair[side].mesh, tuple(rgb)) for side, rgb in colours.items()]
    measured = stills.trail_hand_measures(pair["lead"], pair["trail"])
    return [*hands, *club_under_hand(pair["lead"], spec)], {
        name: round(value, 3) for name, value in measured.items()
    }


def main() -> int:
    """Draw each view's before and after stills and record their measures."""
    cfg = stills.load_stills_settings()
    out = ROOT / cfg["output_dir"]
    with ProcessPoolExecutor(max_workers=len(stills.CASES)) as pool:
        posed = dict(zip(stills.CASES, pool.map(_posed, stills.CASES), strict=True))
    scenes = {case: scene for case, (scene, _) in posed.items()}
    measures = {case: measured for case, (_, measured) in posed.items()}
    # Both cases are framed on the same points, so they share scale and centre.
    focus = np.vstack([m.vertices for scene in scenes.values() for m, _ in scene[:2]])
    for view in cfg["views"]:
        turn = stills.grip_view_rotation(view, float(cfg["shaft_lie_deg"]))
        frames = [
            render_shaded_scene_rgb(
                scenes[case],
                focus_vertices=focus,
                view_rot=turn,
                width_px=int(cfg["frame_px"]),
                height_px=int(cfg["frame_px"]),
                target_fill=float(cfg["frame_fill"]),
            )
            for case in stills.CASES
        ]
        path = out / cfg["still_name"].format(view=view)
        Image.fromarray(np.hstack(frames)).save(path, optimize=True)
    report = {
        "issue": 15278,
        "views": cfg["views"],
        "measures": measures,
        "improved": stills.improvements(measures["before"], measures["after"]),
    }
    text = json.dumps(report, indent=2) + "\n"
    (out / cfg["manifest"]).write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
