"""Tripwires: the Tiger render path must consume the shared facing seam (Refs #16073).

The FIX-NEEDED relay (run-c2449524399d) measured that the mirror-free
compositor and the facing gate lived in modules no production renderer used.
The gate-evidence *behaviour* is pinned purely in
``test_tiger_broadcast_facing.py``; these guards only prove the render script
is still wired to those seams and never draws a manual, mirror-capable
overlay with raw cv2 primitives again. Skips cleanly where cv2/mujoco are
absent (Windows lane hosts), which is why the behavioural pins are elsewhere.

The keyframe guards below pin the issue's other acceptance clause: the
delivery visual QC needs five named keyframes (address, top, early downswing,
impact, follow-through) actually extracted, not four ad-hoc phase peaks.
"""

from __future__ import annotations

import importlib
import inspect

import pytest

from src.shared.python.shadow_tracker import tiger_trajectory_fitter as ttf

pytestmark = pytest.mark.unit


def _module():
    try:
        import cv2  # noqa: F401

        import mujoco  # noqa: F401
    except (ImportError, OSError) as exc:
        pytest.skip(f"render deps unavailable: {exc}")
    return importlib.import_module("scripts.render_tiger_2000_comparison")


def test_overlay_stills_composite_through_the_shared_compositor() -> None:
    """The compositor must stay in the render path; manual cv2 drawing must not."""
    source = inspect.getsource(_module().render_stills)
    assert "tor.composite_aligned_broadcast_overlay(" in source
    assert "cv2.line" not in source
    assert "cv2.circle" not in source


def test_facing_gate_returns_post_flip_remeasured_evidence() -> None:
    """apply_facing_gate must re-measure facing after the flip via the seam."""
    module = _module()
    gate_src = inspect.getsource(module.apply_facing_gate)
    assert "gate_facing_evidence" in gate_src
    assert "model_facing_after_gate=after" in gate_src


def test_session_refuses_to_ship_an_unverified_gate() -> None:
    """A gate inconsistent with its own flip must abort before writing receipts."""
    session_src = inspect.getsource(_module().render_session)
    assert "gate_consistent" in session_src
    assert "post_gate_verified" in session_src
    assert "raise RuntimeError" in session_src


# --- Five-keyframe visual QC extraction (Refs #16073 acceptance criteria) -----

# Hands rise to a top at frame 5, descend to impact at frame 12, then release.
_SWING = (
    600.0,
    600.0,
    590.0,
    580.0,
    560.0,
    400.0,
    440.0,
    480.0,
    520.0,
    600.0,
    680.0,
    760.0,
    900.0,
    700.0,
    600.0,
    500.0,
    450.0,
    420.0,
    400.0,
    380.0,
)


def _rows(mod, hands_y_px) -> list[dict]:
    """Observation-shaped rows whose wrist-sum screen height drives the peaks.

    Image y grows downward, so the smallest wrist-sum height is the top of the
    backswing and the largest is impact.
    """
    out = []
    for i, total in enumerate(hands_y_px):
        half = total / 2.0 / mod.HEIGHT
        out.append(
            {
                "frame": {"frame_id": f"f{i:03d}"},
                "image": f"f{i:03d}.png",
                "observation": {
                    "status": "detected",
                    "confidence": 0.9,
                    "landmarks": {
                        "left_wrist": {"x": 0.5, "y": half},
                        "right_wrist": {"x": 0.52, "y": half},
                    },
                },
            }
        )
    return out


def test_visual_qc_keyframes_are_the_five_mandated_names() -> None:
    """The gate names five keyframes; a four-peak sheet cannot satisfy it."""
    mod = _module()
    assert mod.VISUAL_QC_KEYFRAMES == (
        "address",
        "top",
        "early_downswing",
        "impact",
        "follow_through",
    )
    _, stills = mod.derive_phases(_rows(mod, _SWING))
    assert tuple(stills) == mod.VISUAL_QC_KEYFRAMES


def test_keyframe_frames_are_five_distinct_increasing_frames() -> None:
    """Each keyframe must be its own frame, in swing order, early-downswing inside."""
    mod = _module()
    _, stills = mod.derive_phases(_rows(mod, _SWING))
    picked = list(stills.values())
    assert len(picked) == 5, f"five keyframes required, got {stills}"
    assert len(set(picked)) == len(picked), f"duplicate keyframe frames: {stills}"
    assert picked == sorted(picked), f"keyframes out of swing order: {stills}"
    assert picked[1] < picked[2] < picked[3], (
        f"early downswing must sit between top and impact: {stills}"
    )


def test_derive_phases_fails_closed_on_colliding_keyframes() -> None:
    """A clip whose top is frame 0 cannot yield five distinct frames.

    Shipping a five-keyframe QC sheet whose cells are really four (or three)
    frames certifies the count and not the coverage, so it must refuse.
    """
    mod = _module()
    collapsed = (
        300.0,
        500.0,
        520.0,
        540.0,
        560.0,
        600.0,
        650.0,
        700.0,
        750.0,
        800.0,
        850.0,
        880.0,
        900.0,
        700.0,
        600.0,
        500.0,
        450.0,
        420.0,
        400.0,
        380.0,
    )
    with pytest.raises(ValueError, match="distinct"):
        mod.derive_phases(_rows(mod, collapsed))


def test_derived_phase_labels_are_accepted_by_the_fitter() -> None:
    """Keyframe relabeling must not push a frame outside the fitter vocabulary.

    The per-frame phase labels are solver inputs, so an unsupported label
    would change the fit rather than only the still selection.
    """
    mod = _module()
    rows = _rows(mod, _SWING)
    phases, _ = mod.derive_phases(rows)
    ttf.FitterObservationInput(
        "A_only",
        tuple(r["frame"]["frame_id"] for r in rows),
        tuple(phases),
        tuple(tuple(0.0 for _ in range(12)) for _ in rows),
    )


def test_keyframe_names_reach_the_written_stills_and_receipt() -> None:
    """Outputs must be named by keyframe, and the receipt must declare the set."""
    mod = _module()
    stills_src = inspect.getsource(mod.render_stills)
    assert "for name, i in swing.stills.items()" in stills_src
    assert "tiger_2000_overlay_{name}.png" in stills_src
    assert "visual_qc_keyframes" in inspect.getsource(mod.build_receipt)
