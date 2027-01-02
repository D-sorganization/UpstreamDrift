"""Draw inertia-generating segment volumes over the model skeleton (UD #18524).

Inputs are local dynamics archives; the images are written next to nothing else
and no value from them is embedded in this script. Run from the repository root:

    python3 -m scripts.render_segment_volume_overlays ARCHIVE LABEL OUT [--segments JSON]
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.shared.python.momentum import volume_overlay as vo

logger = logging.getLogger(__name__)

EVENTS = ("address", "top", "impact")
VIEWS = ("face_on", "down_the_line")
TITLES = {"face_on": "Face-On", "down_the_line": "Down the Line"}
CHAINS = (
    ("root", "lumbar", "thoracic", "neck"),
    (
        "thoracic",
        "l_scapular",
        "l_shoulder",
        "l_elbow",
        "l_forearm_rotation",
        "l_wrist",
    ),
    (
        "thoracic",
        "r_scapular",
        "r_shoulder",
        "r_elbow",
        "r_forearm_rotation",
        "r_wrist",
    ),
    ("root", "l_hip", "l_knee", "l_ankle", "l_subtalar", "l_mtp"),
    ("root", "r_hip", "r_knee", "r_ankle", "r_subtalar", "r_mtp"),
)
CLUB = ("shaft_bend_1", "shaft_bend_2", "shaft_bend_3", "shaft_bend_4")
# Bodies drawn elsewhere: the hands come from the hand partition, the club as a line.
SKIPPED = {
    "hands_grip",
    "r_wrist_link",
    "shaft_1",
    "shaft_2",
    "shaft_3",
    "shaft_4_head",
}


def _colour(name: str) -> str:
    for key, colour in (
        ("talus", "#d62728"),
        ("heel", "#17a2b8"),
        ("toes", "#2ca02c"),
        ("thigh", "#1f77b4"),
        ("shank", "#4f9bd9"),
        ("pelvis", "#7b52ab"),
        ("trunk", "#c770c7"),
        ("lumbar", "#c770c7"),
        ("foot", "#17a2b8"),
        ("thorax", "#e39be3"),
        ("head", "#b0b0b0"),
        ("hand", "#f2c200"),
        ("forearm", "#ff9f43"),
    ):
        if key in name:
            return colour
    return "#e8590c"


def current_solids(data, frame: int) -> list[dict]:
    """Equivalent ellipsoids of the current model tensors at one frame."""
    rows = [
        (
            str(n),
            data["body_mass"][i],
            data["body_com"][frame, i],
            data["body_inertia"][frame, i],
        )
        for i, n in enumerate(data["body_names"])
        if str(n) not in SKIPPED
    ]
    for side in ("lead", "trail"):
        rows.append(
            (
                f"{side}_hand",
                data[f"{side}_hand_mass"],
                data[f"{side}_hand_com"][frame],
                data[f"{side}_hand_inertia"][frame],
            )
        )
    solids = []
    for name, mass, com, tensor in rows:
        semi, axes = vo.equivalent_ellipsoid(float(mass), tensor)
        solids.append(
            {
                "name": name,
                "mass": float(mass),
                "points": vo.ellipsoid_points(com, axes, semi),
                "size_mm": sorted(np.round(2000 * semi).astype(int), reverse=True),
            }
        )
    return solids


def skeleton(data, frame: int) -> list[np.ndarray]:
    """Joint-centre polylines of the avatar, plus the club."""
    index = {str(n): i for i, n in enumerate(data["joint_names"])}
    pos = data["joint_pos"][frame]
    lines = [pos[[index[n] for n in chain]] for chain in CHAINS]
    club = np.vstack(
        [
            data["hands_pos"][frame],
            pos[[index[n] for n in CLUB]],
            data["face_pos"][frame],
        ]
    )
    return [*lines, club]


def draw(ax, solids, lines, view: str, title: str) -> None:
    """Paint solids far to near, then the skeleton on top."""
    shapes = sorted(
        (vo.outline(s["points"], view) + (s["name"],) for s in solids),
        key=lambda t: t[1],
    )
    for order, (hull, _, name) in enumerate(shapes):
        colour, layer = _colour(name), 1 + order * 0.01
        ax.fill(hull[:, 0], hull[:, 1], color=colour, alpha=0.42, lw=0, zorder=layer)
        closed = np.vstack([hull, hull[:1]])
        ax.plot(closed[:, 0], closed[:, 1], color=colour, lw=1.1, zorder=layer)
    for line in lines:
        xy = vo.project(line, view)[0]
        ax.plot(xy[:, 0], xy[:, 1], "-o", color="white", lw=1.4, ms=2.5, zorder=5)
    ax.set_title(title, color="white", fontsize=13)
    ax.set_aspect("equal")
    ax.set_facecolor("#15181d")
    ax.autoscale_view()
    ax.tick_params(colors="#888888", labelsize=7)
    ax.grid(color="#333333", lw=0.4)


def _table(solids) -> str:
    rows = ["segment          kg    drawn size mm"]
    for s in solids:
        size = " x ".join(str(v) for v in s["size_mm"])
        rows.append(f"{s['name']:<15}{s['mass']:6.2f}  {size}")
    return "\n".join(rows)


def _figure(stamp: str, note: str, columns: int, width: float):
    fig, axes = plt.subplots(
        1, columns, figsize=(width, 10), facecolor="#15181d", squeeze=False
    )
    fig.text(
        0.5,
        0.975,
        stamp,
        ha="center",
        va="top",
        color="#ffd60a",
        fontsize=17,
        weight="bold",
    )
    fig.text(0.01, 0.01, note, ha="left", va="bottom", color="#bbbbbb", fontsize=9)
    return fig, axes[0]


def corrected_solids(
    data: Mapping[str, np.ndarray], frame: int, segment_set: dict
) -> list[dict]:
    """The corrected volume variant posed on the model skeleton at one frame."""
    names = [str(n) for n in data["joint_names"]]
    joints = dict(zip(names, data["joint_pos"][frame], strict=True))
    hands = {"l": data["lead_hand_com"][frame], "r": data["trail_hand_com"][frame]}
    head = data["body_com"][frame, [str(n) for n in data["body_names"]].index("head")]
    stations = {side: segment_set["foot_landmarks_m"][side][1] for side in "lr"}
    return vo.place_segments(segment_set["segments"], joints, hands, head, stations)


def render(archive: Path, golfer: str, out: Path, segments: Path | None) -> list[Path]:
    """Write one image per view and event plus a contact sheet."""
    data = np.load(archive)
    events = dict(
        zip((str(e) for e in data["ev_names"]), data["ev_frames"], strict=True)
    )
    if segments is None:
        solids_at = partial(current_solids, data)
        stamp = "CURRENT - PROVISIONAL INERTIA"
        note = (
            "Each shape is the uniform solid ellipsoid with the model body's own mass "
            "and inertia tensor. Hands exclude the grip piece."
        )
    else:
        segment_set = json.loads(segments.read_text(encoding="utf-8"))
        solids_at = partial(corrected_solids, data, segment_set=segment_set)
        stamp = "CORRECTED (VOLUME VARIANT) - PROVISIONAL, POPULATION-SCALED"
        note = (
            "Tapered elliptic solids from the corrected set (length, width, depth). "
            "Table-prior tensors are not drawn. Shoes not included."
        )
    note += " White: joint centres and club. Private; not validated."
    out.mkdir(parents=True, exist_ok=True)
    written = []
    sheet, panels = _figure(stamp, note, len(EVENTS) * len(VIEWS), 30)
    for e, event in enumerate(EVENTS):
        frame = int(round(float(events[event])))
        solids, lines = solids_at(frame), skeleton(data, frame)
        for v, view in enumerate(VIEWS):
            title = f"{golfer}: {TITLES[view]}, {event.title()}"
            fig, (ax, side) = _figure(stamp, note, 2, 13)
            draw(ax, solids, lines, view, title)
            side.axis("off")
            side.text(
                0,
                1,
                _table(solids),
                va="top",
                color="white",
                family="monospace",
                fontsize=9,
            )
            path = out / f"{golfer.lower().replace(' ', '_')}_{view}_{event}.png"
            fig.savefig(
                path, dpi=120, facecolor=fig.get_facecolor(), bbox_inches="tight"
            )
            plt.close(fig)
            written.append(path)
            draw(panels[e * len(VIEWS) + v], solids, lines, view, title)
    path = out / f"contact_sheet_{golfer.lower().replace(' ', '_')}.png"
    sheet.tight_layout(rect=(0, 0.03, 1, 0.95))
    sheet.savefig(path, dpi=90, facecolor=sheet.get_facecolor())
    plt.close(sheet)
    return [*written, path]


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="dynamics .npz with body tensors")
    parser.add_argument("golfer", help="label used in titles and file names")
    parser.add_argument("out", type=Path, help="output directory")
    parser.add_argument("--segments", type=Path, help="corrected segment set JSON")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for path in render(args.archive, args.golfer, args.out, args.segments):
        logger.info("%s", path)


if __name__ == "__main__":
    main()
