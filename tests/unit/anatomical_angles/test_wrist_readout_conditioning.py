"""Conditioning flag for the wrist read-out near large deviation (#18545).

Follow-up to #18396. Synthetic data only. The ISB ZXY read-out amplifies its
first and third angles by about ``1 / cos(ulnar)`` (2x at 60 deg), so the
read-out carries a per-frame conditioning flag and never clamps or smooths.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts import plot_swing_wrist_readout as plot_mod
from src.shared.python.anatomical_angles import swing_wrist_readout as swr
from src.shared.python.anatomical_angles.wrist import (
    ILL_CONDITIONED_ULNAR_DEG,
    conditioning_amplification,
    ill_conditioned_frames,
    wrist_angles,
)
from src.shared.python.biomechanics.joint_conventions import AnatomicalFrame
from src.shared.python.motion_matching.arm_mirror import mirror_document_arm

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
SPEC_REL = (
    "docs/development/full_body_models/evidence/ground_support/"
    "anthro_driver_seeds/full_body_spec_hipcal_scaled.json"
)
RECEIPT = "receipts/fit/synthetic-18545.json"
#: Ulnar sweep rate of the synthetic read-outs (deg per frame); 60/1.3 is not an
#: integer, so no frame sits on the 60 deg flag boundary.
ULNAR_RATE_DEG = 1.3
#: Largest per-frame step of the constant-rate synthetic rotation (deg).
STEP_BOUND_DEG = ULNAR_RATE_DEG + 1e-6
#: First frame of the synthetic sweep with ulnar deviation above 60 deg.
FIRST_FLAGGED = 47
#: Number of frames in the synthetic sweep: ulnar 0..75.4 deg.
SWEEP_FRAMES = 59
#: Cross-talk target from #18396; not yet met, order change decided under #18392.
CROSSTALK_TARGET_DEG = 0.5
_SERIES = ("flexion_deg", "ulnar_deg", "pronation_deg")


def _span_extent(patch: Any) -> tuple[float, float]:
    """Return the x-extent ``(lo, hi)`` of an ``axvspan`` patch."""
    if hasattr(patch, "get_x") and hasattr(patch, "get_width"):
        return float(patch.get_x()), float(patch.get_x() + patch.get_width())
    xs = np.asarray(patch.get_xy(), dtype=float)[:, 0]
    return float(xs.min()), float(xs.max())


def _flagged_spans(ax: Any) -> list[tuple[float, float]]:
    spans = (p for p in ax.patches if p.get_gid() == plot_mod.ILL_CONDITIONED_GID)
    return sorted(_span_extent(p) for p in spans)


def _spec() -> dict[str, Any]:
    doc = json.loads((ROOT / SPEC_REL).read_text(encoding="utf-8"))
    mirror_document_arm(doc)
    return doc


def _q(spec: dict[str, Any], frames: list[dict[str, float]]) -> np.ndarray:
    order = spec["coordinate_order"]
    out = np.zeros((len(frames), len(order)), dtype=float)
    for row, frame in enumerate(frames):
        for name, deg in frame.items():
            out[row, order.index(name)] = np.deg2rad(deg)
    return out


def _constant_rate_zxy_wrist(n_frames: int = SWEEP_FRAMES) -> tuple[np.ndarray, Any]:
    """Synthetic constant-rate rotation: ulnar 0..75.4 deg with flexion and axial moving."""
    rows = np.array(
        [[2.0 + 0.5 * i, ULNAR_RATE_DEG * i, -4.0 + 0.25 * i] for i in range(n_frames)]
    )
    rel = Rotation.from_euler("ZXY", np.deg2rad(rows)).as_matrix()
    radius = AnatomicalFrame(np.eye(3), np.zeros(3), "synthetic-18545")
    hand = AnatomicalFrame(rel, np.zeros((n_frames, 3)), "synthetic-18545")
    return rows, wrist_angles(radius, hand, "R", receipt_path=RECEIPT)


def test_conditioning_amplification_is_inverse_cosine_and_flag_starts_at_60_deg() -> (
    None
):
    ulnar = np.deg2rad(np.array([0.0, 30.0, 60.0, 75.0, 89.0]))
    snap = ulnar.copy()
    amp = conditioning_amplification(ulnar)
    np.testing.assert_allclose(amp, 1.0 / np.cos(ulnar), rtol=1e-12)
    assert amp[0] == pytest.approx(1.0)
    assert amp[2] == pytest.approx(2.0)
    assert amp[3] == pytest.approx(1.0 / np.cos(np.deg2rad(75.0)), rel=1e-12)
    assert np.array_equal(ulnar, snap)
    assert float(ILL_CONDITIONED_ULNAR_DEG) == 60.0
    assert ill_conditioned_frames(ulnar).tolist() == [False, False, True, True, True]
    # Non-finite ulnar deviation is flagged, never treated as well-conditioned.
    nonfinite = np.array([np.nan, np.inf, -np.inf])
    assert ill_conditioned_frames(nonfinite).tolist() == [True, True, True]
    # Boundary: just below 60 deg is well-conditioned; exactly 60 deg is flagged.
    edge = np.deg2rad([ILL_CONDITIONED_ULNAR_DEG - 1e-6, ILL_CONDITIONED_ULNAR_DEG])
    assert ill_conditioned_frames(edge).tolist() == [False, True]
    for bad in (0.0, -10.0, 90.5, float("nan")):
        with pytest.raises(ValueError, match="limit_deg"):
            ill_conditioned_frames(np.array([0.1]), limit_deg=bad)


def test_constant_rate_sweep_through_ulnar_75_flags_large_deviation_without_clamping() -> (
    None
):
    rows, out = _constant_rate_zxy_wrist()
    got = np.column_stack(
        [out.flexion_deg, out.ulnar_deviation_deg, out.axial_rotation_deg]
    )
    flagged = out.ill_conditioned
    assert flagged.dtype == np.bool_ and flagged.shape == (len(rows),)
    assert np.array_equal(
        flagged, np.abs(out.ulnar_deviation_deg) >= ILL_CONDITIONED_ULNAR_DEG
    )
    assert not flagged[:FIRST_FLAGGED].any() and flagged[FIRST_FLAGGED:].all()
    assert got[[0, -1], 1] == pytest.approx(
        [0.0, ULNAR_RATE_DEG * (SWEEP_FRAMES - 1)], abs=1e-9
    )
    assert out.ulnar_deviation_deg[-1] > 75.0

    # Every step whose frames are both well-conditioned stays bounded.
    steps = np.abs(np.diff(got, axis=0))
    both_clean = ~(flagged[:-1] | flagged[1:])
    assert both_clean.any()
    assert float(steps[both_clean].max()) <= STEP_BOUND_DEG

    # Never clamps or smooths: flagged frames report the exact synthetic angles,
    # including the constant ulnar rate that continues past 75 deg.
    np.testing.assert_allclose(got, rows, atol=1e-9)
    tail = np.diff(got[FIRST_FLAGGED - 1 :], axis=0)
    expected_tail = np.tile([0.5, ULNAR_RATE_DEG, 0.25], (len(tail), 1))
    np.testing.assert_allclose(tail, expected_tail, atol=1e-9)
    assert float(steps.max()) <= STEP_BOUND_DEG


def test_model_order_sweep_from_large_deviation_flags_every_amplified_step() -> None:
    spec = _spec()
    # Flexion joint at a constant 1 deg/frame with the wrist held at 70 deg
    # ulnar deviation: the read-out amplifies each step ~2.9x (1/cos(70 deg)).
    frames = [{"LWInputX": -70.0, "LWInputY": -float(i)} for i in range(31)]
    readout = swr.swing_wrist_readout(spec, _q(spec, frames))
    lead = readout.lead
    assert lead.ulnar_deg[0] == pytest.approx(70.0, abs=1e-6)
    flagged = lead.ill_conditioned
    assert flagged is not None and flagged.shape == (31,)
    assert np.array_equal(flagged, np.abs(lead.ulnar_deg) >= ILL_CONDITIONED_ULNAR_DEG)
    assert flagged[:23].all() and not flagged[24:].any()
    assert readout.ill_conditioned.tolist() == flagged.tolist()
    assert readout.trail.ill_conditioned is not None
    assert not readout.trail.ill_conditioned.any()

    # The amplified steps are reported unmodified, and every step above the
    # nominal 1 deg/frame bound touches a flagged frame.
    steps = np.abs(np.diff(lead.flexion_deg))
    assert steps[0] > 2.5
    amplified = steps > 1.5
    assert amplified.any() and (flagged[:-1][amplified] | flagged[1:][amplified]).all()
    clean = ~(flagged[:-1] | flagged[1:])
    assert float(steps[clean].max()) < 1.5
    # Not clamped: the flexion read-out ends far beyond the 30 deg joint travel.
    assert lead.flexion_deg[-1] > 50.0


@pytest.mark.parametrize(
    ("base", "coordinate", "expected_delta"),
    [
        # Base flexion +30 deg, ulnar joint +30 deg: ulnar reads -25.659 deg.
        ({"LWInputY": -30.0}, "LWInputX", (3.690, -25.659, 0.0)),
        # Base extension 30 deg, ulnar joint +30 deg.
        ({"LWInputY": 30.0}, "LWInputX", (-3.690, -25.659, 0.0)),
        # Base ulnar +30 deg, flexion joint +30 deg: flexion reads -33.690 deg.
        ({"LWInputX": -30.0}, "LWInputY", (-33.690, -4.341, 0.0)),
        # Base ulnar -30 deg, flexion joint +30 deg.
        ({"LWInputX": 30.0}, "LWInputY", (-33.690, 4.341, 0.0)),
        # Combined non-neutral pose (flexion +30, ulnar +30), one axis at a time.
        ({"LWInputY": -30.0, "LWInputX": -30.0}, "LWInputX", (-3.690, -25.659, 0.0)),
        ({"LWInputY": -30.0, "LWInputX": -30.0}, "LWInputY", (-33.690, 4.341, 0.0)),
    ],
)
def test_single_axis_30_deg_from_non_neutral_pose_records_cross_talk(
    base: dict[str, float],
    coordinate: str,
    expected_delta: tuple[float, float, float],
) -> None:
    """Record non-neutral cross-talk against the #18396 target (< 0.5 deg).

    The model wrist chain is ordered deviation then flexion, unlike the ISB
    read-out order. Closing the gap needs a sequence or joint-order change
    decided under #18392; #18545 only records the measured gap.
    """
    spec = _spec()
    stepped = dict(base)
    stepped[coordinate] = stepped.get(coordinate, 0.0) + 30.0
    before = swr.swing_wrist_readout(spec, _q(spec, [base])).lead
    after = swr.swing_wrist_readout(spec, _q(spec, [stepped])).lead
    delta = np.array(
        [float(getattr(after, key)[0] - getattr(before, key)[0]) for key in _SERIES]
    )
    np.testing.assert_allclose(delta, expected_delta, atol=1e-3)
    target = 1 if coordinate == "LWInputX" else 0
    crosstalk = float(np.max(np.abs(np.delete(delta, target))))
    assert crosstalk > CROSSTALK_TARGET_DEG
    assert not before.ill_conditioned.any() and not after.ill_conditioned.any()


def _ulnar_sweep_readout(*, address_frame: int = 0) -> swr.SwingWristReadout:
    spec = _spec()
    frames = [{"LWInputX": -ULNAR_RATE_DEG * i} for i in range(SWEEP_FRAMES)]
    cfg = swr.SwingWristReadoutSettings(address_frame=address_frame)
    return swr.swing_wrist_readout(spec, _q(spec, frames), settings=cfg)


def test_readout_flag_is_serialized_and_preserved_through_conversion() -> None:
    address = SWEEP_FRAMES - 4
    readout = _ulnar_sweep_readout(address_frame=address)
    flagged = readout.lead.ill_conditioned
    assert flagged is not None and flagged.shape == (SWEEP_FRAMES,)
    assert np.array_equal(flagged, np.abs(readout.lead.ulnar_deg) >= 60.0)
    assert not flagged[:FIRST_FLAGGED].any() and flagged[FIRST_FLAGGED:].all()
    assert not readout.trail.ill_conditioned.any()

    decoded = json.loads(json.dumps(readout.as_mapping(), allow_nan=False))
    flags = decoded["lead"]["ill_conditioned"]
    assert flags[FIRST_FLAGGED - 1] is False
    assert flags[FIRST_FLAGGED] is True
    assert decoded["trail"]["ill_conditioned"][-1] is False

    # Address-zeroed AMM shifts displayed ulnar below 60 deg; the flag travels on.
    converted = swr.convert_swing_wrist_readout(
        readout, "amm", zero_reference="address"
    )
    assert np.array_equal(converted.lead.ill_conditioned, flagged)
    last = SWEEP_FRAMES - 1
    expected = readout.lead.ulnar_deg[last] - readout.lead.ulnar_deg[address]
    assert converted.lead.ulnar_deg[last] == pytest.approx(expected, abs=1e-9)
    assert abs(float(converted.lead.ulnar_deg[last])) < 60.0


def test_plot_marks_flagged_frames_and_keeps_readout_values() -> None:
    readout = _ulnar_sweep_readout()
    last = SWEEP_FRAMES - 1
    assert readout.lead.ulnar_deg[last] == pytest.approx(
        ULNAR_RATE_DEG * last, abs=1e-6
    )
    np.testing.assert_allclose(
        np.diff(readout.lead.ulnar_deg), ULNAR_RATE_DEG, atol=1e-6
    )
    expected_span = (FIRST_FLAGGED - 0.5, last + 0.5)

    for fig, rows in (
        (plot_mod.build_readout_figure(readout), 3),
        (plot_mod.build_comparison_figure({"synthetic": readout}), 3),
    ):
        try:
            assert len(fig.axes) == rows
            for ax in fig.axes:
                assert _flagged_spans(ax) == pytest.approx([expected_span])
            labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
            assert plot_mod.ILL_CONDITIONED_LABEL in labels
        finally:
            plot_mod.plt.close(fig)


def test_plot_marks_each_disjoint_flagged_run_and_skips_clean_readouts() -> None:
    spec = _spec()
    # Ulnar read-out: +65 (flagged), +50 (clean), +70 (flagged).
    q_traj = _q(spec, [{"LWInputX": -65.0}, {"LWInputX": -50.0}, {"LWInputX": -70.0}])
    readout = swr.swing_wrist_readout(spec, q_traj)
    assert readout.lead.ill_conditioned.tolist() == [True, False, True]
    fig = plot_mod.build_readout_figure(readout)
    try:
        for ax in fig.axes:
            assert _flagged_spans(ax) == pytest.approx([(-0.5, 0.5), (1.5, 2.5)])
    finally:
        plot_mod.plt.close(fig)

    clean = swr.swing_wrist_readout(spec, np.zeros((3, len(spec["coordinate_order"]))))
    assert not clean.ill_conditioned.any()
    fig = plot_mod.build_readout_figure(clean)
    try:
        for ax in fig.axes:
            assert _flagged_spans(ax) == []
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert plot_mod.ILL_CONDITIONED_LABEL not in labels
    finally:
        plot_mod.plt.close(fig)
