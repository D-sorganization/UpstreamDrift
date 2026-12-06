"""Evidence stills for procedural grip hands (#15141).

Lead and trail hands alone (palm, back, side) and a grip-region crop.

Run from the repo root::

    MPLBACKEND=Agg PYTHONPATH=.:src python3 \\
        docs/development/full_body_models/evidence/grip_hand_preview/render_grip_hand_evidence.py \\
        --out docs/development/full_body_models/evidence/grip_hand_preview --write-receipt

To bind an already rendered after receipt to its PNGs without re-rendering::

    python3 .../render_grip_hand_evidence.py --stamp-provenance \\
        --source-commit <40-char sha of the tree the PNGs were rendered from>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.shared.python.model_appearance.club_assembly import ClubAssembly
from src.shared.python.model_appearance.geometry import concat_meshes
from src.shared.python.model_appearance.grip_hand_mesh import build_grip_hand_mesh
from src.shared.python.model_appearance.grip_hands import (
    assembly_meshes_with_hands,
    grip_hand_frame,
    grip_radius_at,
)
from src.shared.python.model_appearance.grip_pose import DEFAULT_GRIP_POSE, Hand
from src.shared.python.model_appearance.grip_preview_matplotlib import (
    GripMeshPreviewStyle,
    add_mesh_preview,
    apply_equal_axis_limits,
    axis_half_widths,
    preview_figure_size,
)

_ROOT = Path(__file__).resolve().parents[4]
_VIEWS: dict[str, tuple[float, float]] = {
    "palm": (18.0, -90.0),
    "back": (18.0, 90.0),
    "side": (12.0, 0.0),
}


def _club() -> ClubAssembly:
    """Build the club cylinder used by the evidence render."""
    return ClubAssembly("iron7", 0.95, 0.25, 0.0065)


def _hand_in_club_frame(hand: Hand, club: ClubAssembly):
    """Place the hand mesh in the club frame."""
    radius = grip_radius_at(club, DEFAULT_GRIP_POSE.distance_below_butt_m(hand))
    baked = build_grip_hand_mesh(hand, grip_radius_m=radius, pose=DEFAULT_GRIP_POSE)
    frame = grip_hand_frame(club, hand, DEFAULT_GRIP_POSE)
    verts = (frame[:3, :3] @ baked.mesh.vertices.T).T + frame[:3, 3]
    return baked.mesh, verts, frame[:3, 3]


def _legacy_limits(ax, points: np.ndarray, centre: np.ndarray) -> None:
    """Pre-fix independent per-axis club limits (distorted, for before stills)."""
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    pad = 0.06
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_zlim(lo[2] - pad, hi[2] + pad)
    ax.set_box_aspect((1, 1, 1))


def _render_hand_view(
    hand: Hand,
    view: str,
    out: Path,
    *,
    legacy_camera: bool,
) -> dict[str, float]:
    """Render one hand view of the grip evidence."""
    club = _club()
    hand_mesh, hand_world, centre = _hand_in_club_frame(hand, club)
    elev, azim = _VIEWS[view]
    fig = plt.figure(figsize=(5.0, 5.0), dpi=140)
    ax = fig.add_subplot(111, projection="3d")
    style = GripMeshPreviewStyle()
    from src.shared.python.model_appearance.geometry import Mesh

    mesh = Mesh(hand_world, hand_mesh.faces)
    add_mesh_preview(ax, mesh, style=style)
    if legacy_camera:
        _legacy_limits(ax, hand_world, centre)
    else:
        half = apply_equal_axis_limits(ax, hand_world, centre=centre, style=style)
        fig.set_size_inches(*preview_figure_size(half, dpi=140))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_title(f"{hand.value} hand — {view}", fontsize=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    x, y, z = axis_half_widths(ax)
    return {
        "half_x_m": x,
        "half_y_m": y,
        "half_z_m": z,
        "equal_aspect": abs(x - y) < 1e-9 and abs(y - z) < 1e-9,
    }


def _render_grip_region(out: Path, *, legacy_camera: bool) -> dict[str, object]:
    """Render the grip-region close-up."""
    club = _club()
    parts = assembly_meshes_with_hands(club, DEFAULT_GRIP_POSE)
    mesh = concat_meshes(parts["lead_hand"], parts["trail_hand"], parts["grip"])
    verts = mesh.vertices
    centre = verts.mean(axis=0)
    fig = plt.figure(figsize=(5.5, 5.5), dpi=140)
    ax = fig.add_subplot(111, projection="3d")
    style = GripMeshPreviewStyle(base_rgb=(0.68, 0.55, 0.46))
    add_mesh_preview(ax, mesh, style=style)
    if legacy_camera:
        _legacy_limits(ax, verts, centre)
    else:
        apply_equal_axis_limits(ax, verts, centre=centre, style=style)
    ax.view_init(elev=15.0, azim=-62.0)
    ax.set_title("Grip region — lead + trail + rubber", fontsize=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    x, y, z = axis_half_widths(ax)
    return {
        "half_x_m": x,
        "half_y_m": y,
        "half_z_m": z,
        "equal_aspect": abs(x - y) < 1e-9 and abs(y - z) < 1e-9,
    }


def _png_sha256(path: Path) -> str:
    """Hex SHA-256 of one rendered evidence PNG."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _receipt_png_names(receipt: dict[str, Any]) -> list[str]:
    """Every evidence PNG named by a receipt section."""
    return list(receipt.get("stills", {})) + list(receipt.get("acceptance_views", {}))


def build_provenance(
    out_dir: Path, names: Iterable[str], source_commit: str
) -> dict[str, object]:
    """Provenance block binding evidence PNGs to the commit they came from."""
    return {
        "renderer": Path(__file__).name,
        "generated_from_commit": source_commit,
        "png_sha256": {name: _png_sha256(out_dir / name) for name in sorted(names)},
    }


def stamp_provenance(receipt_path: Path, *, source_commit: str) -> dict[str, object]:
    """Attach provenance to an existing receipt without re-rendering pixels."""
    receipt: dict[str, Any] = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["provenance"] = build_provenance(
        receipt_path.parent, _receipt_png_names(receipt), source_commit
    )
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _detect_source_commit() -> str:
    """HEAD of the checkout the render runs from, for provenance binding."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("git rev-parse HEAD failed; pass --source-commit explicitly")
    return result.stdout.strip()


def render_all(
    out_dir: Path, *, legacy_camera: bool, source_commit: str
) -> dict[str, object]:
    """Render every grip-hand evidence view."""
    tag = "before" if legacy_camera else "after"
    stills: dict[str, object] = {}
    for hand in (Hand.LEAD, Hand.TRAIL):
        for view in _VIEWS:
            name = f"{tag}_{hand.value}_{view}.png"
            path = out_dir / name
            meta = _render_hand_view(hand, view, path, legacy_camera=legacy_camera)
            stills[name] = meta
    grip_name = f"{tag}_grip_region.png"
    stills[grip_name] = _render_grip_region(
        out_dir / grip_name, legacy_camera=legacy_camera
    )
    receipt: dict[str, object] = {
        "tag": tag,
        "legacy_camera": legacy_camera,
        "stills": stills,
    }
    if not legacy_camera:
        receipt["acceptance_views"] = _render_acceptance_views(out_dir)
        receipt["provenance"] = build_provenance(
            out_dir, _receipt_png_names(receipt), source_commit
        )
    return receipt


def _render_acceptance_views(out_dir: Path) -> dict[str, object]:
    """Three fixed views at each visual hand roll, with club in every frame.

    These static appearance views do not establish physical contact or human
    visual approval. Save exact 1200-pixel squares rather than tight crops.
    """
    receipt: dict[str, object] = {}
    for roll in (-20, 0, 20):
        pose = replace(
            DEFAULT_GRIP_POSE, lead_roll_offset_deg=roll, trail_roll_offset_deg=roll
        )
        parts = assembly_meshes_with_hands(_club(), pose)
        hands = concat_meshes(parts["lead_hand"], parts["trail_hand"])
        points = hands.vertices
        for view, (elev, azim) in _VIEWS.items():
            fig = plt.figure(figsize=(8, 8), dpi=150)
            ax = fig.add_subplot(111, projection="3d")
            ax.set_position([0.04, 0.04, 0.92, 0.86])
            add_mesh_preview(ax, hands)
            add_mesh_preview(
                ax,
                parts["grip"],
                style=GripMeshPreviewStyle(base_rgb=(0.15, 0.17, 0.19)),
            )
            apply_equal_axis_limits(ax, points)
            ax.set_box_aspect((1, 1, 1), zoom=1.3)
            ax.view_init(elev=elev, azim=azim)
            ax.set_axis_off()
            ax.set_title(
                f"Grip Hands: {view.title()} View, Visual Roll {roll:+d} Degrees"
            )
            name = f"acceptance_{view}_roll_{roll:+d}.png"
            fig.savefig(out_dir / name, facecolor="white")
            x, y, z = axis_half_widths(ax)
            receipt[name] = {
                "pixels": [1200, 1200],
                "roll_deg": roll,
                "half_widths_m": [x, y, z],
                "club_present": True,
            }
            plt.close(fig)
    return receipt


def main() -> int:
    """Run the command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument(
        "--legacy-camera",
        action="store_true",
        help="Use pre-fix per-axis limits for before stills",
    )
    parser.add_argument("--write-receipt", action="store_true")
    parser.add_argument(
        "--source-commit",
        default=None,
        help="40-char commit the evidence binds to (default: HEAD of this checkout)",
    )
    parser.add_argument(
        "--stamp-provenance",
        action="store_true",
        help="Attach provenance to an existing receipt without re-rendering",
    )
    args = parser.parse_args()
    source_commit = args.source_commit or _detect_source_commit()
    receipt_name = (
        "render_stats_before.json" if args.legacy_camera else "render_stats_after.json"
    )
    if args.stamp_provenance:
        receipt = stamp_provenance(args.out / receipt_name, source_commit=source_commit)
    else:
        receipt = render_all(
            args.out, legacy_camera=args.legacy_camera, source_commit=source_commit
        )
        if args.write_receipt:
            (args.out / receipt_name).write_text(
                json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
            )
    sys.stdout.write(json.dumps(receipt, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
