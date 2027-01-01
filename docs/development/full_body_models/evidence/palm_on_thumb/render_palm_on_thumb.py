"""Stills and sections of the trail palm on the lead thumb (#15265, #15270).

From the repository root, headless::

    PYTHONPATH=. python3 \
        docs/development/full_body_models/evidence/palm_on_thumb/render_palm_on_thumb.py

The stills and sections show the same three poses from top to bottom.
The first turns the palm fold off, the second uses the shipped fold, and
the third uses the unfolded palm with the trial pads. The lead hand is red,
the trail hand blue and the grip black. Standard output contains the gaps,
wrap shares and numeric verdict for each pose.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from src.shared.python.model_appearance.hand_backends.comparison import (
    club_under_hand,
)
from src.shared.python.model_appearance.hand_backends.palm_wrap_receipt import (
    PalmWrapBounds,
    judge_palm_wrap,
    observe_palm_wrap,
)
from src.shared.python.model_appearance.hand_backends.preview import (
    render_shaded_scene_rgb,
)
from src.shared.python.model_appearance.hand_backends.qa import (
    load_hand_visual_quality,
    thumb_crown_gaps_m,
)
from src.shared.python.model_appearance.hand_backends.skinned_pair import (
    build_grip_hands,
)
from src.shared.python.model_appearance.hand_backends.skinned_settings import (
    default_settings,
)
from src.shared.python.model_appearance.skinned_club_hands import (
    owner_grip_spec,
)

OUT = Path(__file__).resolve().parent
_VIEWS = Path(__file__).with_name("palm_on_thumb_views.json")


def _cut(mesh, origin: np.ndarray, normal: np.ndarray) -> list[np.ndarray]:
    """Line segments where the plane through ``origin`` cuts ``mesh``."""
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    side = (v - origin) @ normal
    segments = []
    for tri in f[np.ptp(np.sign(side[f]), axis=1) > 0]:
        ends = [
            v[a] + side[a] / (side[a] - side[b]) * (v[b] - v[a])
            for a, b in zip(tri, np.roll(tri, -1), strict=True)
            if (side[a] > 0) != (side[b] > 0)
        ]
        if len(ends) == 2:
            segments.append(np.array(ends))
    return segments


def _sections(axes, pair, club, cfg, label: str) -> None:
    """Slice the actual grip meshes used for the stills, including their taper."""
    lead, trail = pair["lead"], pair["trail"]
    ids = lead.rest_asset.dominant_vertex_ids(("thumb_prox", "thumb_dist"))
    centre = lead.mesh.vertices[ids].mean(axis=0)
    out = np.array([centre[0], centre[1], 0.0]) / np.hypot(centre[0], centre[1])
    across = np.cross(np.array([0.0, 0.0, 1.0]), out)
    parts = [(mesh, "black") for mesh, _, _ in club]
    parts.extend([(lead.mesh, cfg["lead_rgb"]), (trail.mesh, cfg["trail_rgb"])])
    axes[0].set_ylabel(label)
    for ax, z in zip(axes[:-1], cfg["stations_mm"], strict=True):
        for mesh, colour in parts:
            for s in _cut(mesh, np.array([0, 0, 1e-3 * z]), np.array([0, 0, 1.0])):
                ax.plot(1e3 * s[:, 0], 1e3 * s[:, 1], c=colour)
        ax.set(xlim=cfg["cross_limits_mm"], ylim=cfg["cross_limits_mm"], aspect="equal")
        ax.set_title(f"Across the Grip at {z:+g} mm", fontsize=cfg["title_pt"])
    ax = axes[-1]
    for mesh, colour in parts:
        for s in _cut(mesh, np.zeros(3), across):
            ax.plot(1e3 * s[:, 2], 1e3 * (s @ out), c=colour)
    ax.set(xlim=cfg["long_limits_mm"], ylim=cfg["height_limits_mm"], aspect="equal")
    ax.set_title("Along the Grip Through the Lead Thumb", fontsize=cfg["title_pt"])


def _stills(pair, club, cfg, focus: np.ndarray) -> np.ndarray:
    """Keep the grip pointing down and the same framing across all three rows."""
    parts = [(pair[side].mesh, tuple(cfg[f"{side}_rgb"])) for side in ("lead", "trail")]
    frames = []
    for angle in np.radians(cfg["views_deg"]):
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[s, -c, 0], [0, 0, -1], [c, s, 0]])
        frames.append(
            render_shaded_scene_rgb(
                [*parts, *club],
                focus_vertices=focus,
                view_rot=rotation,
                width_px=cfg["frame_px"],
                height_px=cfg["frame_px"],
                target_fill=cfg["frame_fill"],
            )
        )
    return np.hstack(frames)


def main() -> int:
    """Render three poses and emit their measurements, including failed checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer-root", help="Deprecated. Rendering is built in.")
    if parser.parse_args().renderer_root:
        warnings.warn("--renderer-root is ignored", DeprecationWarning, stacklevel=2)
    cfg = json.loads(_VIEWS.read_text(encoding="utf-8"))
    quality: Mapping[str, Any] = load_hand_visual_quality()
    bounds = PalmWrapBounds.from_quality(quality)
    radius = float(quality["grip_radius_m"])
    owner = owner_grip_spec()
    folded = default_settings()
    unfolded = dataclasses.replace(
        folded,
        pair_palm_fold=dataclasses.replace(folded.pair_palm_fold, max_deg=0.0),
    )
    wide = dataclasses.replace(folded.palm_pad, **quality["thumb_wrap_trial_pad"])
    padded = dataclasses.replace(unfolded, pair_palm_wrap=wide)
    cases = (
        ("owner_unfolded", owner, unfolded),
        ("owner_palm_fold", owner, folded),
        ("owner_trial_pads", owner, padded),
    )
    pairs = [
        build_grip_hands(spec, grip_radius_m=radius, settings=settings)
        for _, spec, settings in cases
    ]
    focus = np.vstack([hand.mesh.vertices for pair in pairs for hand in pair.values()])
    figure = Figure(figsize=cfg["figure_inches"])
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(cases), len(cfg["stations_mm"]) + 1)
    rows, report = [], {}
    for row, ((name, spec, settings), pair) in enumerate(
        zip(cases, pairs, strict=True)
    ):
        club = club_under_hand(pair["lead"], spec)
        _sections(axes[row], pair, club, cfg, name.replace("_", " ").title())
        rows.append(_stills(pair, club, cfg, focus))
        observation = observe_palm_wrap(
            pair["lead"],
            pair["trail"],
            fold_max_deg=settings.pair_palm_fold.max_deg,
            quality=quality,
        )
        receipt = judge_palm_wrap(observation, bounds)
        gaps = thumb_crown_gaps_m(
            pair["lead"],
            pair["trail"],
            station_m=float(quality["thumb_channel_station_m"]),
            min_facing=float(quality["thumb_channel_crown_facing"]),
            min_station_vertices=quality["thumb_channel_min_station_vertices"],
        )
        frame = pair["trail"].frame_from_rest
        if frame is None:
            raise ValueError(f"missing trail-hand frame for {name}")
        report[name] = {
            "trail_cross_angle_deg": spec.trail.club_cross_angle_deg,
            "thumb_gaps_mm": [round(1e3 * float(g), 1) for g in gaps],
            "thumb_wrap_share": [round(share, 2) for share in receipt.wrap_shares],
            "trail_skin_off_bones_mm": round(1e3 * receipt.skin_shift_m, 1),
            "receipt": receipt.to_dict(),
            "trail_station_mm": round(1e3 * float(frame[2, 3]), 1),
        }
    figure.tight_layout()
    figure.savefig(OUT / "palm_on_thumb_sections.png", dpi=cfg["dpi"])
    Image.fromarray(np.vstack(rows)).save(OUT / "palm_on_thumb_stills.png")
    sys.stdout.write(json.dumps(report, indent=1, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
