"""Tripwires: the Tiger render path must consume the shared facing seam (Refs #16073).

The FIX-NEEDED relay (run-c2449524399d) measured that the mirror-free
compositor and the facing gate lived in modules no production renderer used.
The gate-evidence *behaviour* is pinned purely in
``test_tiger_broadcast_facing.py``; these guards only prove the render script
is still wired to those seams and never draws a manual, mirror-capable
overlay with raw cv2 primitives again. Skips cleanly where cv2/mujoco are
absent (Windows lane hosts), which is why the behavioural pins are elsewhere.
"""

from __future__ import annotations

import importlib
import inspect

import pytest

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
