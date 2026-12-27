"""Lead, trail, and both-hands 1024px smooth Z-buffer roll evidence."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.shared.python.grip_spec import GripSpec, HandGripSpec
from src.shared.python.model_appearance.hand_backends.types import (
    HandSide,
    HandVisualResult,
)
from src.shared.python.model_appearance.hand_backends.golf_grip import load_golf_grip
from src.shared.python.model_appearance.hand_backends.posing import (
    tapered_grip_obstacle,
)
from src.shared.python.model_appearance.hand_backends.qa import load_hand_visual_quality
from src.shared.python.model_appearance.hand_backends.skinned_human import (
    default_settings,
)
from src.shared.python.model_appearance.hand_backends.skinned_pair import (
    build_grip_hands,
)
from src.shared.python.model_appearance.skinned_club_hands import (
    owner_grip_spec,
    seat_settings,
    trail_seat,
)
from src.shared.python.model_appearance.hand_backends.preview import (
    render_shaded_scene_rgb,
    skin_tone_rgb,
    view_rotation,
)
from src.shared.python.model_appearance.hand_backends.comparison import (
    build_for_comparison,
    build_pair_for_comparison,
    club_under_hand,
)
from src.shared.python.model_appearance.hand_backends.procedural_settings import (
    DEFAULT_HAND_VISUAL_SETTINGS,
    DEFAULT_VISUAL_GRIP_RADIUS_M,
)

_LOG = logging.getLogger(__name__)
ROLLS = (-20.0, 0.0, 20.0)
VIEWS = ("palm", "back", "side")
ROLES: tuple[HandSide, ...] = ("lead", "trail")
SIZE_SKIN_VARIANTS = (
    ("small", 0.88, "skin_1"),
    ("base", 1.0, "skin_7"),
    ("large", 1.15, "skin_tan"),
)


def _spec(roll_deg: float) -> GripSpec:
    """Return a legacy grip spec rolled by ``roll_deg``."""
    return GripSpec.legacy(
        lead=HandGripSpec(shaft_roll_deg=roll_deg),
        trail=HandGripSpec(shaft_roll_deg=-0.5 * roll_deg),
    )


def _stamp_badge(img: Image.Image, text: str) -> Image.Image:
    """Draw ``text`` into the corner of ``img``."""
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)
    draw.rectangle([16, 16, 16 + len(text) * 12 + 24, 54], fill=(28, 34, 46))
    draw.text((28, 22), text, fill=(245, 247, 250), font=font)
    return img


def _hand_fill_fraction(
    focus_verts: np.ndarray, rot: np.ndarray, target_fill: float
) -> float:
    """Camera distance that fills ``target_fill`` of the frame with the hand."""
    cam = focus_verts @ rot.T
    du = float(cam[:, 0].max() - cam[:, 0].min())
    dv = float(cam[:, 1].max() - cam[:, 1].min())
    return round(max(du, dv) / max(max(du, dv) / target_fill, 1e-9), 4)


@dataclass(frozen=True)
class _RollRenderJob:
    """Output location and framing shared by every roll-strip frame."""

    output_dir: Path
    backend_id: str
    panel_px: int
    fill: float


def _render_view(
    job: _RollRenderJob,
    drawables: list[Any],
    focus: np.ndarray,
    view: str,
    label: str,
) -> Image.Image:
    """Rasterise one named view of a roll-strip job."""
    rgb = render_shaded_scene_rgb(
        drawables,
        focus_vertices=focus,
        view_rot=view_rotation(view),
        width_px=job.panel_px,
        height_px=job.panel_px,
        target_fill=job.fill,
    )
    return _stamp_badge(Image.fromarray(rgb), label)


def _save_frame(
    job: _RollRenderJob,
    img: Image.Image,
    name: str,
    focus: np.ndarray,
    fill_view: str,
) -> dict[str, Any]:
    """Write one rendered frame and return its record."""
    out = job.output_dir / name
    img.save(out)
    _LOG.info("Wrote %s", out)
    return {
        "file": out.name,
        "width": img.width,
        "height": img.height,
        "hand_fill": _hand_fill_fraction(focus, view_rotation(fill_view), job.fill),
        "club_in_frame": True,
    }


def _render_strip_and_iso(
    job: _RollRenderJob,
    drawables: list[Any],
    focus: np.ndarray,
    roll: float,
    tag: str,
    strip_tag: str,
) -> list[dict[str, Any]]:
    """Palm/back/side strip plus an iso frame; returns their receipts."""
    bid = job.backend_id
    strip = Image.new("RGB", (job.panel_px * len(VIEWS), job.panel_px), (244, 246, 249))
    for idx, view in enumerate(VIEWS):
        panel = _render_view(
            job, drawables, focus, view, f"{bid} · {tag} · {view} ({roll:+.0f}°)"
        )
        strip.paste(panel, (idx * job.panel_px, 0))
    strip_receipt = _save_frame(
        job, strip, f"{bid}_{strip_tag}_roll_{roll:+.0f}.png", focus, "palm"
    )
    iso_img = _render_view(
        job, drawables, focus, "iso", f"{bid} · {tag} · iso ({roll:+.0f}°)"
    )
    iso_receipt = _save_frame(
        job, iso_img, f"{bid}_{tag}_iso_roll_{roll:+.0f}.png", focus, "iso"
    )
    return [strip_receipt, iso_receipt]


def render_roll_strip(output_dir: Path, backend_id: str = "procedural_skin") -> None:
    """Render shaft-roll evidence frames for ``backend_id``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = DEFAULT_HAND_VISUAL_SETTINGS
    job = _RollRenderJob(
        output_dir=output_dir,
        backend_id=backend_id,
        panel_px=max(1024, settings.render_frame_px),
        fill=settings.render_frame_fill,
    )
    receipts: list[dict[str, Any]] = []

    for roll in ROLLS:
        spec = _spec(roll)
        for role in ROLES:
            vis = build_for_comparison(
                backend_id,
                spec,
                role,
                grip_radius_m=DEFAULT_VISUAL_GRIP_RADIUS_M,
                settings=settings,
            )
            mesh = vis.mesh
            color = skin_tone_rgb(settings.skin_material_for_role(role))
            drawables = [(mesh, color, 0.09), *club_under_hand(vis, spec)]
            receipts += _render_strip_and_iso(
                job, drawables, mesh.vertices, roll, role, role
            )

        lead, trail_mesh = build_pair_for_comparison(
            backend_id,
            spec,
            grip_radius_m=DEFAULT_VISUAL_GRIP_RADIUS_M,
            settings=settings,
        )
        pair = {"lead": lead.mesh, "trail": trail_mesh}
        both_drawables = [
            (mesh, skin_tone_rgb(settings.skin_material_for_role(role)), 0.09)
            for role, mesh in pair.items()
        ]
        both_drawables.extend(club_under_hand(lead, spec))
        both_verts = [mesh.vertices for mesh in pair.values()]
        receipts += _render_strip_and_iso(
            job, both_drawables, np.vstack(both_verts), roll, "both", "both_hands"
        )

    receipt_path = output_dir / f"{backend_id}_render_stats.json"
    receipt_path.write_text(
        json.dumps(
            {
                "backend_id": backend_id,
                "panel_px": job.panel_px,
                "target_fill": job.fill,
                "frames": receipts,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def render_size_skin_variants(
    output_dir: Path, backend_id: str = "procedural_skin"
) -> Path:
    """Contact sheet: hand size (0.88x / 1x / 1.15x) and skin tone per row.

    All panels share the large hand's framing so the size change stays visible.
    """
    base = _spec(0.0)
    rows: list[tuple[str, str, list[Any]]] = []
    for tag, scale, skin in SIZE_SKIN_VARIANTS:
        size = base.hand_size
        spec = replace(
            base,
            hand_size=replace(
                size, length_m=size.length_m * scale, breadth_m=size.breadth_m * scale
            ),
        )
        hands = [
            build_for_comparison(
                backend_id,
                spec,
                role,
                grip_radius_m=DEFAULT_VISUAL_GRIP_RADIUS_M,
                settings=DEFAULT_HAND_VISUAL_SETTINGS,
            )
            for role in ROLES
        ]
        rows.append((tag, skin, hands))
    panel_px = 512
    sheet = Image.new("RGB", (panel_px * 2 * len(ROLES), panel_px * len(rows)))
    for r, (tag, skin, hands) in enumerate(rows):
        for m, (role, hand) in enumerate(zip(ROLES, hands, strict=True)):
            club = club_under_hand(hand, base)
            for v, view in enumerate(("palm", "iso")):
                rgb = render_shaded_scene_rgb(
                    [(hand.mesh, skin_tone_rgb(skin), 0.09), *club],
                    focus_vertices=rows[-1][2][m].mesh.vertices,
                    view_rot=view_rotation(view),
                    width_px=panel_px,
                    height_px=panel_px,
                    target_fill=0.6,
                )
                panel = _stamp_badge(
                    Image.fromarray(rgb), f"{tag} · {role} · {view} · {skin}"
                )
                sheet.paste(panel, ((2 * m + v) * panel_px, r * panel_px))
    out = output_dir / f"{backend_id}_size_skin_variants.png"
    sheet.save(out)
    _LOG.info("Wrote %s", out)
    return out


def capped_clearances(pair: dict[str, HandVisualResult]) -> dict[str, float]:
    """Measure both skins in the lead frame against one carried cap, in metres.

    Refuse different grip surfaces and any vertex deeper than the configured
    tolerance. These are vertex gaps, not a contact or dynamics certificate.
    """
    lead = pair["lead"]
    profile, station = lead.grip_profile, lead.grip_below_butt_m
    if profile is None or station is None or profile.butt_cap_flare_m <= 0:
        raise ValueError("expected a shared capped grip")
    obstacle = tapered_grip_obstacle(profile, lead.grip_radius_m, station)
    quality: dict[str, Any] = load_hand_visual_quality()
    tolerance = float(quality["penetration_tolerance_m"])
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid penetration tolerance")
    gaps: dict[str, float] = {}
    for side in ROLES:
        hand = pair[side]
        if (
            hand.side != side
            or hand.grip_profile != profile
            or hand.grip_below_butt_m is None
            or not math.isclose(hand.grip_below_butt_m, station)
            or not math.isclose(hand.grip_radius_m, lead.grip_radius_m)
        ):
            raise ValueError(f"{side} does not use the shared capped grip")
        gap = float(obstacle(hand.mesh.vertices).min())
        if not math.isfinite(gap) or gap < -tolerance:
            raise ValueError(f"{side} grip penetration exceeds tolerance: {gap} m gap")
        gaps[side] = gap
    return gaps


def render_capped_pair(output_dir: Path, *, legacy: bool = False) -> None:
    """Render the coupled skinned pair with the butt cap enabled for this run."""
    output_dir.mkdir(parents=True, exist_ok=True)
    visual = DEFAULT_HAND_VISUAL_SETTINGS
    job = _RollRenderJob(
        output_dir,
        "legacy_capped_pair" if legacy else "capped_pair",
        max(1024, visual.render_frame_px),
        visual.render_frame_fill,
    )
    quality: dict[str, Any] = load_hand_visual_quality()
    radius = DEFAULT_VISUAL_GRIP_RADIUS_M if legacy else float(quality["grip_radius_m"])
    profile = load_golf_grip().to_tapered_profile()
    base = default_settings() if legacy else seat_settings(trail_seat())
    settings = replace(base, grip_profile=profile)
    poses = []
    for roll in (0.0,) if legacy else ROLLS:
        spec = GripSpec.legacy() if legacy else owner_grip_spec(roll)
        pair = build_grip_hands(spec, grip_radius_m=radius, settings=settings)
        gaps = capped_clearances(pair)
        lead = pair["lead"]
        if (
            lead.grip_profile != profile
            or lead.grip_radius_m != radius
            or lead.grip_below_butt_m != spec.lead_below_butt_m
        ):
            raise ValueError("capped pair does not match the requested grip")
        drawables = [(pair[side].mesh, pair[side].skin_rgb, 0.09) for side in ROLES]
        drawables.extend(club_under_hand(lead, spec))
        focus = np.vstack([pair[side].mesh.vertices for side in ROLES])
        frames = _render_strip_and_iso(
            job, drawables, focus, roll, "both", "both_hands"
        )
        poses.append(
            {
                "roll_deg": roll,
                "min_clearance_m": gaps,
                "below_butt_m": lead.grip_below_butt_m,
                "radius_m": lead.grip_radius_m,
                "frames": frames,
            }
        )
    report = {
        "profile": asdict(profile),
        "penetration_tolerance_m": quality["penetration_tolerance_m"],
        "poses": poses,
    }
    (output_dir / f"{job.backend_id}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and render the roll-strip evidence."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/development/full_body_models/evidence/hand_backends"),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--backend", default="procedural_skin")
    mode.add_argument(
        "--capped-pair",
        action="store_true",
        help="Render only the coupled skinned pair on the capped grip.",
    )
    mode.add_argument(
        "--legacy-capped-pair",
        action="store_true",
        help="Reproduce the neutral legacy pair on the capped visual grip (#15185).",
    )
    args = parser.parse_args(argv)
    if args.capped_pair or args.legacy_capped_pair:
        render_capped_pair(args.output_dir, legacy=args.legacy_capped_pair)
        return 0
    render_roll_strip(args.output_dir, args.backend)
    render_size_skin_variants(args.output_dir, args.backend)
    return 0


if __name__ == "__main__":
    sys.exit(main())
