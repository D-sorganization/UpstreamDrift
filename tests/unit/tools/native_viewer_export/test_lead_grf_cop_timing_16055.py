"""Lead-side GRF/CoP timing evidence for ``driver_v2_bundle.npz`` (#16055 defect 2).

Issue #16055 reports that exported frames show no lead-side pressure shift around
impact.  These tests pin both halves of that finding, measured on the committed
bundle through the real display path (``build_overlay_feed`` ->
``biomechanics.ground_reaction``):

* the display path is faithful -- the net wrench's centre of pressure is the
  load-weighted centroid of the two foot wrenches at every double-support frame;
* the demo motion, not the exporter, is deficient -- through the whole downswing
  the trail foot carries the load and the net centre of pressure stays
  trail-side; a lead-side shift only appears after the face's closest pass.

The timing group is a tripwire in the same spirit as the #16067 tee-height guard:
regenerating this bundle (the #14727 face-prior refit, or a GRF-aware matching
target) must re-verify these numbers instead of silently claiming a lead-side
shift that the motion never delivered.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.shared.python.biomechanics.ground_reaction import COP_MIN_FZ_N
from src.tools.native_viewer_export.core import load_swing_input
from src.tools.native_viewer_export.overlay import build_overlay_feed

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
BUNDLE_PATH = (
    REPO_ROOT
    / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)

#: The face centre's closest pass to the address ball, measured in the #16055
#: record (comment 7260053391) on this bundle.  The bundle carries no impact
#: provenance, so the window bounds below are stated against this instant.
DELIVERY_S = 1.327

#: Fraction of total vertical load above which the stance counts as lead-dominant.
_LEAD_DOMINANT_FRACTION = 0.5
#: Worst load-weighted-centroid mismatch measured over the whole swing, in m;
#: the residual is the shear term that ``ground_reaction`` documents for the net
#: CoP, so the bound is an explicit allowance, not a fitted tolerance.
_CENTROID_TOL_M = 1.0e-4


@pytest.fixture(scope="module")
def feed():
    """The real overlay feed built from the committed driver_v2 bundle."""
    if not BUNDLE_PATH.exists():
        pytest.skip(f"Missing real bundle fixture: {BUNDLE_PATH}")
    pytest.importorskip("mujoco")
    swing = load_swing_input(BUNDLE_PATH, swing="driver_v2", club="driver")
    overlay_feed, _ = build_overlay_feed(swing, "mujoco")
    return overlay_feed, float(swing.bundle.dt_s)


def _wrench(frame, label: str):
    return next((w for w in frame.wrenches if w.label == label), None)


def _vertical(wrench) -> float:
    if wrench is None or wrench.force_n is None:
        return 0.0
    return float(wrench.force_n[2])


def _samples(feed, start_s: float, stop_s: float, step_ms: int = 10):
    """Yield ``(time_s, lead_wrench, trail_wrench, net_wrench)`` on a time grid."""
    overlay_feed, dt = feed
    for ms in range(round(start_s * 1000), round(stop_s * 1000) + 1, step_ms):
        frame = overlay_feed.frame_at(round(ms / 1000.0 / dt))
        yield (
            float(frame.time_s),
            _wrench(frame, "contact:grf_left"),
            _wrench(frame, "contact:grf_right"),
            _wrench(frame, "contact:grf_net"),
        )


def test_net_cop_is_the_load_weighted_foot_centroid(feed) -> None:
    """The export's net CoP must sit between the feet at their load-weighted centre."""
    checked = 0
    for time_s, left, right, net in _samples(feed, 0.0, 1.65):
        if left is None or right is None or net is None:
            continue
        lead_n, trail_n = _vertical(left), _vertical(right)
        if lead_n + trail_n <= 0.0:
            continue
        weighted = (
            lead_n * np.asarray(left.point_m, dtype=float)
            + trail_n * np.asarray(right.point_m, dtype=float)
        ) / (lead_n + trail_n)
        point = np.asarray(net.point_m, dtype=float)
        assert np.linalg.norm(point - weighted) <= _CENTROID_TOL_M, (
            f"net CoP {point} != load-weighted foot centroid {weighted} at {time_s}s"
        )
        lo, hi = sorted((float(left.point_m[1]), float(right.point_m[1])))
        assert lo - 1e-9 <= float(point[1]) <= hi + 1e-9, (
            f"net CoP leaves the feet at {time_s}s"
        )
        checked += 1
    assert checked >= 30, (
        f"only {checked} double-support frames checked -- vacuous guard"
    )


def test_downswing_keeps_the_load_on_the_trail_foot_through_delivery(feed) -> None:
    """At delivery the demo swing still carries the lead foot, so no lead shift exists."""
    windows = list(_samples(feed, DELIVERY_S - 0.09, DELIVERY_S + 0.03))
    assert windows, "no frames sampled in the downswing window"
    for time_s, left, right, net in windows:
        lead_n, trail_n = _vertical(left), _vertical(right)
        total = lead_n + trail_n
        assert total > 0.0, f"no ground contact at {time_s}s"
        assert lead_n / total <= 0.35, (
            f"lead fraction {lead_n / total:.3f} at {time_s}s"
        )
        assert net is not None and float(net.point_m[1]) >= 0.10, (
            f"net CoP moved lead-side ({float(net.point_m[1]):.4f}) at {time_s}s"
        )
    at_delivery = _wrench(
        feed[0].frame_at(round(DELIVERY_S / feed[1])), "contact:grf_left"
    )
    assert at_delivery is None or _vertical(at_delivery) < COP_MIN_FZ_N, (
        "the lead foot is loaded at the closest pass -- re-verify this bundle"
    )


def test_lead_side_pressure_shift_arrives_only_after_delivery(feed) -> None:
    """The lead-side shift the issue asks for happens after, never before, delivery."""
    for time_s, left, right, _net in _samples(
        feed, DELIVERY_S - 0.30, DELIVERY_S + 0.04
    ):
        lead_n, trail_n = _vertical(left), _vertical(right)
        total = lead_n + trail_n
        if total <= 0.0:
            continue
        assert lead_n / total <= _LEAD_DOMINANT_FRACTION, (
            f"lead-dominant frame before delivery at {time_s}s ({lead_n / total:.3f})"
        )
    settled_time = DELIVERY_S + 0.073
    overlay_feed, dt = feed
    frame = overlay_feed.frame_at(round(settled_time / dt))
    left = _wrench(frame, "contact:grf_left")
    right = _wrench(frame, "contact:grf_right")
    net = _wrench(frame, "contact:grf_net")
    assert left is not None and right is not None and net is not None
    lead_n, trail_n = _vertical(left), _vertical(right)
    assert lead_n / (lead_n + trail_n) >= 0.75, "lead foot not reloaded after delivery"
    assert float(net.point_m[1]) <= -0.12, (
        "net CoP did not shift lead-side after delivery"
    )
