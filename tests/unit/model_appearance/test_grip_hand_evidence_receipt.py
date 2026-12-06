"""Grip-hand evidence receipt replay guard (#15141, PR #15142 review finding 1).

The committed render receipt once went stale against the final geometry because
nothing tied its recorded camera limits to the live renderer inputs. This guard
replays the receipt from source so any drift fails CI instead of review.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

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
    apply_equal_axis_limits,
    axis_half_widths,
)

pytestmark = pytest.mark.unit

_EVIDENCE_DIR = (
    Path(__file__).resolve().parents[3]
    / "docs"
    / "development"
    / "full_body_models"
    / "evidence"
    / "grip_hand_preview"
)
_RECEIPT = _EVIDENCE_DIR / "render_stats_after.json"
_STYLE = GripMeshPreviewStyle()
_CLUB = ClubAssembly("iron7", 0.95, 0.25, 0.0065)


def _receipt_stills() -> dict[str, Any]:
    """Load the committed stills section of the receipt."""
    receipt = json.loads(_RECEIPT.read_text(encoding="utf-8"))
    assert receipt["tag"] == "after"
    assert receipt["legacy_camera"] is False
    return dict(receipt["stills"])


def _limits_half(points: Any, centre: Any) -> float:
    """Return the equal-axis half-width the evidence script records."""
    fig = plt.figure()
    try:
        ax = fig.add_subplot(111, projection="3d")
        apply_equal_axis_limits(ax, points, centre=centre, style=_STYLE)
        x, y, z = axis_half_widths(ax)
        assert x == pytest.approx(y, abs=1e-12)
        assert y == pytest.approx(z, abs=1e-12)
        return x
    finally:
        plt.close(fig)


def _hand_world_vertices(hand: Hand) -> Any:
    """Place one baked hand mesh in the club frame."""
    radius = grip_radius_at(_CLUB, DEFAULT_GRIP_POSE.distance_below_butt_m(hand))
    baked = build_grip_hand_mesh(hand, grip_radius_m=radius, pose=DEFAULT_GRIP_POSE)
    frame = grip_hand_frame(_CLUB, hand, DEFAULT_GRIP_POSE)
    return (frame[:3, :3] @ baked.mesh.vertices.T).T + frame[:3, 3]


def test_after_stills_receipt_matches_live_geometry() -> None:
    """Guard: per-hand after stills equal recorded receipt limits."""
    stills = _receipt_stills()
    for hand in (Hand.LEAD, Hand.TRAIL):
        verts = _hand_world_vertices(hand)
        half = _limits_half(verts, verts.mean(axis=0))
        for view in ("palm", "back", "side"):
            recorded = stills[f"after_{hand.value}_{view}.png"]
            assert recorded["equal_aspect"] is True
            for key in ("half_x_m", "half_y_m", "half_z_m"):
                assert recorded[key] == pytest.approx(half, abs=1e-9), (
                    f"after_{hand.value}_{view}.png {key} is stale against "
                    "the live grip-hand geometry"
                )


def test_after_grip_region_receipt_matches_live_geometry() -> None:
    """Guard: grip-region close-up equals the recorded receipt limit."""
    parts = assembly_meshes_with_hands(_CLUB, DEFAULT_GRIP_POSE)
    mesh = concat_meshes(parts["lead_hand"], parts["trail_hand"], parts["grip"])
    verts = mesh.vertices
    half = _limits_half(verts, verts.mean(axis=0))
    recorded = _receipt_stills()["after_grip_region.png"]
    assert recorded["equal_aspect"] is True
    for key in ("half_x_m", "half_y_m", "half_z_m"):
        assert recorded[key] == pytest.approx(half, abs=1e-9), (
            f"after_grip_region.png {key} is stale against the live geometry"
        )


@pytest.mark.parametrize("roll", [-20, 0, 20])
def test_acceptance_views_receipt_matches_live_geometry(roll: int) -> None:
    """Guard: the nine acceptance stills equal the recorded receipt limits."""
    pose = replace(
        DEFAULT_GRIP_POSE, lead_roll_offset_deg=roll, trail_roll_offset_deg=roll
    )
    parts = assembly_meshes_with_hands(_CLUB, pose)
    hands = concat_meshes(parts["lead_hand"], parts["trail_hand"])
    half = _limits_half(hands.vertices, None)
    receipt = json.loads(_RECEIPT.read_text(encoding="utf-8"))
    for view in ("palm", "back", "side"):
        name = f"acceptance_{view}_roll_{roll:+d}.png"
        recorded = receipt["acceptance_views"][name]
        assert recorded["pixels"] == [1200, 1200]
        assert recorded["roll_deg"] == roll
        assert recorded["club_present"] is True
        for value in recorded["half_widths_m"]:
            assert value == pytest.approx(half, abs=1e-9), (
                f"{name} is stale against the live grip-hand geometry"
            )


def _load_evidence_script() -> Any:
    """Load the evidence render script from the docs tree by path."""
    spec = importlib.util.spec_from_file_location(
        "render_grip_hand_evidence", _EVIDENCE_DIR / "render_grip_hand_evidence.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_receipt_records_png_provenance() -> None:
    """Guard: the receipt names its source commit and binds every evidence PNG."""
    receipt = json.loads(_RECEIPT.read_text(encoding="utf-8"))
    provenance = receipt["provenance"]
    assert provenance["renderer"] == "render_grip_hand_evidence.py"
    assert re.fullmatch(r"[0-9a-f]{40}", provenance["generated_from_commit"])
    names = set(receipt["stills"]) | set(receipt["acceptance_views"])
    assert set(provenance["png_sha256"]) == names


def test_committed_pngs_match_receipt_digests() -> None:
    """Guard: committed evidence bytes hash to the recorded digests."""
    provenance = json.loads(_RECEIPT.read_text(encoding="utf-8"))["provenance"]
    for name, digest in provenance["png_sha256"].items():
        actual = hashlib.sha256((_EVIDENCE_DIR / name).read_bytes()).hexdigest()
        assert actual == digest, f"{name} no longer matches the evidence receipt"


def test_stamp_provenance_binds_receipt_png_bytes(tmp_path: Path) -> None:
    """The script can bind an existing receipt without re-rendering pixels."""
    script = _load_evidence_script()
    (tmp_path / "after_lead_palm.png").write_bytes(b"pixel-one")
    receipt_path = tmp_path / "render_stats_after.json"
    receipt_path.write_text(
        json.dumps(
            {
                "tag": "after",
                "stills": {"after_lead_palm.png": {}},
                "acceptance_views": {},
            }
        ),
        encoding="utf-8",
    )
    script.stamp_provenance(receipt_path, source_commit="f" * 40)
    stamped = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert stamped["provenance"]["generated_from_commit"] == "f" * 40
    assert (
        stamped["provenance"]["png_sha256"]["after_lead_palm.png"]
        == hashlib.sha256(b"pixel-one").hexdigest()
    )
