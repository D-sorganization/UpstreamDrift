"""Early-downswing lead-side weight shift on the best-match swing (#16055).

``driver_v2_bundle.npz`` keeps the load on the trail foot through the whole
downswing (lead foot airborne at the pass). The GRF overlay is honest about
that motion, so :func:`weight_shift.shift_weight` retargets the motion: the
pelvis moves lead-ward and down, the legs keep the feet planted and press
the lead foot.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.unit

BUNDLE = Path(__file__).resolve().parents[4] / (
    "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)


@pytest.fixture(scope="module")
def shifted():
    """The committed swing and its weight-shifted copy."""
    pytest.importorskip("mujoco")
    if not BUNDLE.is_file():
        pytest.skip("demo bundle not present")
    from src.tools.native_viewer_export.core import load_swing_input
    from src.tools.native_viewer_export.weight_shift import shift_weight

    swing = load_swing_input(BUNDLE, swing="driver_v2", club="driver")
    return swing, shift_weight(swing)


def _loads(swing, t_s: float) -> tuple[float, float, float]:
    """Lead (left) and trail vertical load and the net CoP ``y`` at ``t_s``."""
    from src.engines.physics_engines.mujoco.python.overlay_source import (
        MujocoOverlaySource,
    )

    i = round(t_s / swing.bundle.dt_s)
    names = swing.bundle.coordinate_order
    v = swing.v if swing.v is not None else swing.bundle.reference_v
    samples = MujocoOverlaySource(swing.bundle.spec_bytes).evaluate_contact_samples(
        dict(zip(names, map(float, swing.q[i]), strict=True)),
        dict(zip(names, map(float, v[i]), strict=True)),
    )
    fz = {n: float(s.normal_force_n[2]) for n, s in samples.items()}
    lead = sum(f for n, f in fz.items() if n.endswith("_l"))
    trail = sum(f for n, f in fz.items() if n.endswith("_r"))
    cop = sum(fz[n] * float(s.contact_point_m[1]) for n, s in samples.items())
    return lead, trail, cop / (lead + trail)


def test_lead_foot_takes_the_load_from_early_downswing_to_the_pass(shifted):
    """Lead share >= 0.55 and the net CoP lead-side (feet at y -0.20, +0.28)."""
    _, moved = shifted
    for t_s in (1.22, 1.26, 1.30, 1.32):
        lead, trail, cop_y = _loads(moved, t_s)
        assert lead / (lead + trail) >= 0.55, (t_s, lead, trail)
        assert cop_y < 0.04, (t_s, cop_y)


def test_total_load_is_kept_and_only_root_and_legs_move(shifted):
    """The summed foot load stays the swing's own; arms and trunk are untouched."""
    from src.tools.native_viewer_export.weight_shift import shift_weight

    swing, moved = shifted
    for t_s in (1.15, 1.25, 1.30):
        assert sum(_loads(moved, t_s)[:2]) == pytest.approx(
            sum(_loads(swing, t_s)[:2]), rel=0.2
        )
    names = swing.bundle.coordinate_order
    lower = [
        i
        for i, n in enumerate(names)
        if n.startswith("Translation") or n.endswith(("_l", "_r"))
    ]
    other = [i for i in range(len(names)) if i not in lower]
    assert np.array_equal(moved.q[:, other], swing.q[:, other])
    assert np.array_equal(moved.q[:1100], swing.q[:1100])  # top is at ~1.10 s
    assert moved.v is not None and np.isfinite(moved.v).all()
    assert shift_weight(moved) is moved  # export and overlay share one shift
