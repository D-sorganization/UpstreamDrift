"""CLI flags for the 3D swing-plane overlay and hand-load split (#16057)."""

from __future__ import annotations

import argparse

from src.tools.native_viewer_export.hand_nullspace_feed import (
    NULLSPACE_LOADS,
    NULLSPACE_OBJECTIVES,
)


def _add_swing_plane_arguments(p: argparse.ArgumentParser) -> None:
    """Add the 3D FSP/ISP/MacKenzie overlay and least-cancellation hand-split
    options (#16057); kept out of :func:`_add_hand_force_arguments` for the
    function-lines budget."""
    p.add_argument(
        "--swing-plane-3d",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="draw the Kwon FSP quad, the per-state ISP disc and ribbon and the "
        "MacKenzie net-force arrow onto the 3D MuJoCo golfer itself, not as a "
        "side plot; needs MuJoCo for the clubhead path and Pinocchio for the "
        "club's Newton-Euler state (default: off) (#16057)",
    )
    p.add_argument(
        "--hand-nullspace",
        choices=("off", *NULLSPACE_LOADS),
        default="off",
        help="draw the hand-on-club split that cancels the least opposing force, "
        "solved from the strict Pinocchio ZTCF/ZVCF club load of the named part "
        "(total, ztcf or zvcf); fails closed without Pinocchio (default: off) (#16057)",
    )
    p.add_argument(
        "--hand-nullspace-objective",
        choices=NULLSPACE_OBJECTIVES,
        default="min_cancellation",
        help="which member of the hand-load null space to draw: the one that "
        "minimises the opposing-force cancellation, or the minimum squared "
        "force (alpha = 0) (default: min_cancellation) (#16057)",
    )
    p.add_argument(
        "--strict-wiring",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="abort before rendering unless the export really uses the skinned "
        "human grip, the skinned_hand_wrists revision, min_cancellation hand "
        "loads and the 3D swing-plane (ISP) overlay; nothing is inferred from "
        "defaults (default: off) (#16109)",
    )
