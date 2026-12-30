"""TDD tests for Wrist-IMU Sidecar and AMM 3D wrist-angle conventions (#17834)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts import plot_swing_wrist_readout as plot_mod
from src.shared.python.anatomical_angles import swing_wrist_readout as swr

pytestmark = pytest.mark.unit


def _ro(off: float = 0.0) -> swr.SwingWristReadout:
    a = np.array([10.0, 22.0, -8.0, -14.0]) + off
    b = np.array([-5.0, -18.0, 6.0, 12.0]) + off
    c = np.array([4.0, -12.0, 16.0, 28.0]) + off
    obs = swr.MODEL_JOINT_OBSERVABILITY
    lead = swr.SideWristReadout("lead", "L", a, b, c, a - a[0], b - b[0], c - c[0], obs)
    trail = swr.SideWristReadout(
        "trail", "R", -a, -b, -c, -a + a[0], -b + b[0], -c + c[0], obs
    )
    t = np.arange(4) * 0.05
    return swr.SwingWristReadout(lead, trail, np.arange(4), t, "L", "R", 0, obs)


@pytest.mark.parametrize(
    ("key", "signs", "tokens"),
    [
        ("isb", (1.0, 1.0, 1.0), ("Flexion", "Ulnar", "Pronation")),
        ("wrist_imu_sidecar", (-1.0, -1.0, 1.0), ("Extension", "Radial", "CCW")),
        ("amm", (-1.0, 1.0, 1.0), ("Extension", "Ulnar", "Pronation")),
    ],
)
def test_convention_registry_signs_and_labels(
    key: str, signs: tuple[float, float, float], tokens: tuple[str, str, str]
) -> None:
    p = swr.resolve_wrist_convention(key)
    assert p.convention == swr.WristAngleConvention(key) and p.signs == signs
    for ax, tok in zip(p.axes, tokens, strict=True):
        assert tok in ax.positive_label and "(+)" in ax.ylabel and "(-)" in ax.ylabel


def test_conversion_sign_flips_rates_address_zeroing_and_round_trip() -> None:
    f, u, p = (
        np.array([10.0, 20.0, -15.0]),
        np.array([-8.0, 12.0, 4.0]),
        np.array([5.0, -10.0, 25.0]),
    )
    rf, ru, rp = (
        np.array([100.0, -50.0, 25.0]),
        np.array([-80.0, 40.0, 10.0]),
        np.array([60.0, 120.0, -90.0]),
    )
    snap = tuple(x.copy() for x in (f, u, p, rf, ru, rp))
    hm = swr.convert_wrist_angles(
        f,
        u,
        p,
        source="isb",
        target="wrist_imu_sidecar",
        zero_reference="address",
        flexion_rate_deg_s=rf,
        ulnar_rate_deg_s=ru,
        pronation_rate_deg_s=rp,
    )
    assert np.allclose(hm["flexion_deg"], [0.0, -10.0, 25.0])
    assert np.allclose(hm["ulnar_deg"], [0.0, -20.0, -12.0])
    assert np.allclose(hm["pronation_deg"], [0.0, -15.0, 20.0])
    assert np.allclose(hm["flexion_rate_deg_s"], -rf)
    assert np.allclose(hm["ulnar_rate_deg_s"], -ru)
    assert np.allclose(hm["pronation_rate_deg_s"], rp)
    assert all(
        np.array_equal(x, y) for x, y in zip((f, u, p, rf, ru, rp), snap, strict=True)
    )

    amm = swr.convert_wrist_angles(
        hm["flexion_deg"],
        hm["ulnar_deg"],
        hm["pronation_deg"],
        source="wrist_imu_sidecar",
        target="amm",
        flexion_rate_deg_s=hm["flexion_rate_deg_s"],
        ulnar_rate_deg_s=hm["ulnar_rate_deg_s"],
        pronation_rate_deg_s=hm["pronation_rate_deg_s"],
        source_zero_reference="address",
        zero_reference="neutral",
        address_offset_isb_deg=hm["address_offset_isb_deg"],
    )
    assert np.allclose(amm["flexion_deg"], -f) and np.allclose(amm["ulnar_deg"], u)
    assert np.allclose(amm["flexion_rate_deg_s"], -rf)
    back = swr.convert_wrist_angles(
        amm["flexion_deg"],
        amm["ulnar_deg"],
        amm["pronation_deg"],
        source="amm",
        target="isb",
        flexion_rate_deg_s=amm["flexion_rate_deg_s"],
        ulnar_rate_deg_s=amm["ulnar_rate_deg_s"],
        pronation_rate_deg_s=amm["pronation_rate_deg_s"],
    )
    for k, exp in zip(
        swr._ANGLE_KEYS + swr._RATE_KEYS, (f, u, p, rf, ru, rp), strict=True
    ):
        assert np.allclose(back[k], exp)

    ro = _ro()
    hm_ro = swr.convert_swing_wrist_readout(
        ro, "wrist_imu_sidecar", zero_reference="address"
    )
    assert hm_ro.lead.flexion_deg[0] == pytest.approx(0.0)
    assert hm_ro.lead.flexion_rate_deg_s is not None
    restored = swr.convert_swing_wrist_readout(hm_ro, "isb", zero_reference="neutral")
    assert np.allclose(restored.lead.flexion_deg, ro.lead.flexion_deg)
    assert np.allclose(restored.trail.ulnar_deg, ro.trail.ulnar_deg)


def test_conversion_rejects_invalid_inputs() -> None:
    ok = np.array([0.0, 10.0])
    with pytest.raises(ValueError, match="convention"):
        swr.resolve_wrist_convention("unknown")
    with pytest.raises(ValueError, match="zero_reference"):
        swr.resolve_zero_reference("impact")
    with pytest.raises(TypeError, match="bool"):
        swr.convert_wrist_angles([True, False], ok, ok)
    with pytest.raises(TypeError, match="bool"):
        swr.convert_wrist_angles(ok, ok, ok, address_frame=True)  # type: ignore[arg-type]
    for bad, msg in (
        ([0.0, np.nan], "finite"),
        ([0.0, np.inf], "finite"),
        ([0.0, 500.0], "range"),
    ):
        with pytest.raises(ValueError, match=msg):
            swr.convert_wrist_angles(bad, ok, ok)
    with pytest.raises(ValueError, match="address_frame"):
        swr.convert_wrist_angles(ok, ok, ok, zero_reference="address", address_frame=5)
    with pytest.raises(ValueError, match="length"):
        swr.convert_wrist_angles(ok, np.array([1.0]), ok)
    with pytest.raises(ValueError, match="address_offset_isb_deg"):
        swr.convert_wrist_angles(ok, ok, ok, source_zero_reference="address")


def test_conversion_request_object_and_legacy_kwargs_agree() -> None:
    f, u, p = (np.array([10.0, 20.0]), np.array([-8.0, 12.0]), np.array([5.0, -10.0]))
    req = swr.WristConversionRequest(
        source="isb", target="wrist_imu_sidecar", zero_reference="address"
    )
    via_req = swr.convert_wrist_angles(f, u, p, req)
    via_kwargs = swr.convert_wrist_angles(
        f, u, p, source="isb", target="wrist_imu_sidecar", zero_reference="address"
    )
    for key in ("flexion_deg", "ulnar_deg", "pronation_deg"):
        assert np.allclose(via_req[key], via_kwargs[key])
    with pytest.raises(TypeError, match="request"):
        swr.convert_wrist_angles(f, u, p, req, source="amm")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="unexpected"):
        swr.convert_wrist_angles(f, u, p, bogus=True)  # type: ignore[call-arg]
    with pytest.raises((TypeError, ValueError)):
        swr.WristConversionRequest(
            source="isb", target="wrist_imu_sidecar", address_frame=True
        )  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rates"):
        swr.WristConversionRequest(
            source="isb",
            target="isb",
            rates=(np.array([1.0]),),  # type: ignore[arg-type]
        )


def test_wrist_imu_sidecar_plot_comparison_and_synchronized_export(
    tmp_path: Path,
) -> None:
    p1, p2 = _ro(0.0), _ro(5.0)
    cfg = plot_mod.PlotSettings(
        convention="wrist_imu_sidecar", zero_reference="address"
    )
    fig = plot_mod.build_readout_figure(p1, plot_settings=cfg)
    try:
        assert "Extension (Cup)" in fig.axes[0].get_ylabel()
        assert "Radial (Cock)" in fig.axes[1].get_ylabel()
        assert "CCW (Pronation)" in fig.axes[2].get_ylabel()
        ll, tl = fig.axes[0].lines[1], fig.axes[0].lines[2]
        assert (ll.get_linestyle(), tl.get_linestyle()) == ("-", "--")
        assert (ll.get_color(), tl.get_color()) == ("#0d9488", "#7c3aed")
        lo, hi = fig.axes[0].get_ylim()
        assert lo <= min(ll.get_ydata().min(), tl.get_ydata().min())
        assert hi >= max(ll.get_ydata().max(), tl.get_ydata().max())
    finally:
        plot_mod.plt.close(fig)

    out_cmp = plot_mod.plot_wrist_comparison(
        {"A": p1, "B": p2}, tmp_path / "c.png", plot_settings=cfg
    )
    assert out_cmp.is_file()
    frames: list[np.ndarray] = [
        np.full((64, 80, 3), 40 * (i + 1), dtype=np.uint8) for i in range(4)
    ]
    out = plot_mod.export_synchronized_wrist_video(
        p1, frames, tmp_path / "s.gif", plot_settings=cfg, fps=10.0
    )
    with Image.open(out) as img:
        assert getattr(img, "n_frames", 1) == 4 and img.width > 80
    with pytest.raises(ValueError, match="match"):
        plot_mod.export_synchronized_wrist_video(p1, frames[:2], tmp_path / "b.gif")
    with pytest.raises(TypeError, match="bool"):
        plot_mod.export_synchronized_wrist_video(
            p1, frames, tmp_path / "b2.gif", fps=True
        )  # type: ignore[arg-type]


def test_plot_wrist_comparison_mixed_time_base_uses_frame_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with_time = _ro(0.0)
    base = _ro(5.0)
    without_time = swr.SwingWristReadout(
        base.lead,
        base.trail,
        base.frame_index.copy(),
        None,
        base.lead_side,
        base.trail_side,
        base.address_frame,
        base.observability,
    )
    captured_axes: list[plot_mod.plt.Axes] = []
    captured_x: list[tuple[str, np.ndarray]] = []
    orig_init = plot_mod._init_wrist_axes
    orig_plot = plot_mod._plot_pair

    def _spy_init(
        p: swr.WristConventionPreset, cfg: plot_mod.PlotSettings, title: str
    ) -> tuple[plot_mod.plt.Figure, list[plot_mod.plt.Axes]]:
        fig, axes = orig_init(p, cfg, title)
        captured_axes.extend(axes)
        return fig, axes

    def _spy_plot(
        axes: list[plot_mod.plt.Axes],
        p: swr.WristConventionPreset,
        x: np.ndarray,
        ro: swr.SwingWristReadout,
        styles: tuple[str, str, str, str],
        lbls: tuple[str, str],
        lw: float,
    ) -> None:
        captured_x.append((lbls[0], np.asarray(x, dtype=float).copy()))
        orig_plot(axes, p, x, ro, styles, lbls, lw)

    monkeypatch.setattr(plot_mod, "_init_wrist_axes", _spy_init)
    monkeypatch.setattr(plot_mod, "_plot_pair", _spy_plot)

    plot_mod.plot_wrist_comparison(
        {"WithTime": with_time, "NoTime": without_time},
        tmp_path / "mixed.png",
    )
    assert len(captured_x) == 2
    for _, x_vals in captured_x:
        assert np.array_equal(x_vals, np.arange(4, dtype=float))
    assert captured_axes[-1].get_xlabel() == "Frame Index"

    captured_axes.clear()
    captured_x.clear()
    plot_mod.plot_wrist_comparison(
        {"A": with_time, "B": _ro(2.0)}, tmp_path / "both_time.png"
    )
    assert len(captured_x) == 2
    for _, x_vals in captured_x:
        assert np.allclose(x_vals, with_time.time_s)  # type: ignore[arg-type]
    assert captured_axes[-1].get_xlabel() == "Time (s)"


def test_readout_conversion_propagates_nan_and_rejects_inf_or_nan_address() -> None:
    obs = swr.MODEL_JOINT_OBSERVABILITY
    lead_f = np.array([10.0, np.nan, -8.0, -14.0])
    lead_u = np.array([-5.0, -18.0, 6.0, 12.0])
    lead_p = np.array([4.0, np.nan, 16.0, 28.0])
    lead = swr.SideWristReadout(
        "lead",
        "L",
        lead_f,
        lead_u,
        lead_p,
        lead_f - lead_f[0],
        lead_u - lead_u[0],
        lead_p - lead_p[0],
        obs,
    )
    trail = swr.SideWristReadout(
        "trail",
        "R",
        -lead_f,
        -lead_u,
        -lead_p,
        -lead_f + lead_f[0],
        -lead_u + lead_u[0],
        -lead_p + lead_p[0],
        obs,
    )
    ro = swr.SwingWristReadout(
        lead, trail, np.arange(4), np.arange(4) * 0.05, "L", "R", 0, obs
    )

    sidecar = swr.convert_swing_wrist_readout(
        ro, "wrist_imu_sidecar", zero_reference="address"
    )
    assert np.isnan(sidecar.lead.flexion_deg[1])
    assert np.isnan(sidecar.lead.pronation_deg[1])
    assert sidecar.lead.flexion_deg[0] == pytest.approx(0.0)
    assert sidecar.lead.flexion_deg[2] == pytest.approx(18.0)

    amm = swr.convert_swing_wrist_readout(ro, "amm", zero_reference="neutral")
    assert np.isnan(amm.lead.flexion_deg[1])
    assert amm.lead.flexion_deg[2] == pytest.approx(8.0)

    restored = swr.convert_swing_wrist_readout(sidecar, "isb", zero_reference="neutral")
    assert np.isnan(restored.lead.flexion_deg[1])
    assert np.allclose(restored.lead.flexion_deg, lead_f, equal_nan=True)

    inf_lead = swr.SideWristReadout(
        "lead",
        "L",
        np.array([10.0, np.inf, 0.0, 1.0]),
        lead_u,
        lead_p,
        lead_u,
        lead_u,
        lead_p,
        obs,
    )
    inf_ro = swr.SwingWristReadout(
        inf_lead, trail, np.arange(4), None, "L", "R", 0, obs
    )
    with pytest.raises(ValueError, match="infinite"):
        swr.convert_swing_wrist_readout(inf_ro, "amm")

    nan_addr_lead = swr.SideWristReadout(
        "lead",
        "L",
        np.array([np.nan, 10.0, 0.0, 1.0]),
        lead_u,
        lead_p,
        lead_u,
        lead_u,
        lead_p,
        obs,
    )
    nan_addr_ro = swr.SwingWristReadout(
        nan_addr_lead, trail, np.arange(4), None, "L", "R", 0, obs
    )
    with pytest.raises(ValueError, match="address_frame=0"):
        swr.convert_swing_wrist_readout(
            nan_addr_ro, "wrist_imu_sidecar", zero_reference="address"
        )
    neutral_nan_addr = swr.convert_swing_wrist_readout(
        nan_addr_ro, "amm", zero_reference="neutral"
    )
    assert np.isnan(neutral_nan_addr.lead.flexion_deg[0])
