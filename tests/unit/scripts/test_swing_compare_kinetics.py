"""Synthetic-data tests for the swing-versus-reference kinetics packages."""
# fmt: off

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from scripts.swing_compare_kinetics import __main__ as cli
from scripts.swing_compare_kinetics import render
from scripts.swing_compare_kinetics.packages import (
    PACKAGES,
    _integral,
    upper_lower_momentum,
)
from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.swing_comparison.kinetics_pair import (
    REQUIRED,
    Swing,
    align,
    sample,
)

pytestmark = pytest.mark.unit
BODIES = ["pelvis", "lumbar_trunk", "thorax", "l_upper_arm", "l_thigh", "hands_grip"]
JOINTS = ["root", "lumbar", "thoracic", "l_shoulder", "r_shoulder", "l_hip", "r_hip",
          "l_wrist", "l_elbow"]


def synthetic(frames: int = 60, rate: float = 100.0) -> dict[str, np.ndarray]:
    """A made-up moving figure in the dynamics-file layout."""
    rng = np.random.default_rng(1)
    t = np.arange(frames) / rate
    wave = np.stack([np.cos(3 * t), np.sin(3 * t), 0 * t], 1)

    def track(*count: int) -> np.ndarray:
        moved = wave.reshape((frames,) + (1,) * len(count) + (3,))
        return rng.normal(size=(1, *count, 3)) + 0.2 * moved

    events = np.array([0.1, 0.4, 0.5, 0.7, 0.9, 1.0]) * (frames - 1)
    out = {key: track() for key in REQUIRED}
    out |= {key: track(len(BODIES)) for key in ("body_com", "body_vcom", "body_omega", "body_pos")}
    out |= {key: track(len(JOINTS)) for key in ("joint_pos", "joint_F", "joint_M")}
    out |= {
        "t": t, "ev_frames": events, "last_trusted": np.array(int(events[4]) - 2),
        "ev_names": np.array(["address", "top", "transition", "delivery", "impact", "finish"]),
        "total_mass": np.array(80.0), "fsp_normal": np.array([0.6, 0.0, 0.8]),
        "body_names": np.array(BODIES), "joint_names": np.array(JOINTS),
        "body_parent": np.array([-1, 0, 1, 2, 0, 3]), "body_mass": np.full(6, 5.0),
        "body_inertia": np.tile(np.eye(3), (frames, 6, 1, 1)),
        "joint_power": track(len(JOINTS))[..., 0],
        "fit_residual_F": np.zeros((frames, 3)),
    }
    return out


def test_alignment_matches_events_between_rates() -> None:
    a = Swing(synthetic(101, 100.0), "A", 1.8)
    b = Swing(synthetic(201, 200.0), "B", 1.9)
    frames_a, frames_b, clock = align(a, b, samples=50)
    assert frames_a[0] == pytest.approx(a.event("address"))
    assert frames_b[0] == pytest.approx(b.event("address"))
    assert frames_a[-1] <= a.data["last_trusted"] + 1e-9
    assert frames_b[-1] <= b.data["last_trusted"] + 1e-9
    assert np.all(np.diff(clock) > 0)


def test_upper_and_lower_momentum_sum_to_whole() -> None:
    d = synthetic()
    upper, lower = upper_lower_momentum(Swing(d, "A", 1.8))
    offset = d["body_com"] - d["sys_com"][:, None]
    velocity = d["body_vcom"] - d["sys_vcom"][:, None]
    whole = d["body_omega"] + np.cross(offset, 5.0 * velocity)
    np.testing.assert_allclose(upper + lower, whole.sum(1))


def test_every_channel_yields_one_value_per_frame() -> None:
    swing = Swing(synthetic(), "A", 1.8)
    for package in PACKAGES:
        for channel in package.channels:
            assert channel.values(swing).shape == (60,), channel.label


@pytest.mark.parametrize("drop, height", [("grip_F", 1.8), ("", 0.0)])
def test_swing_rejects_bad_input(drop: str, height: float) -> None:
    arrays = synthetic()
    arrays.pop(drop, None)
    with pytest.raises(ValueError, match=drop or "height"):
        Swing(arrays, "A", height)


def test_residual_over_limit_is_flagged_per_frame() -> None:
    arrays = synthetic()
    arrays["fit_residual_F"] = np.zeros((60, 3))
    arrays["fit_residual_F"][40:, 0] = 51.0
    flagged = Swing(arrays, "A", 1.8).over_limit()
    assert flagged.sum() == 20 and not flagged[:40].any()
    assert not Swing(synthetic(), "A", 1.8).over_limit().any()
    arrays["fit_residual_F"][0, 0] = np.nan
    with pytest.raises(ValueError, match="residual"):
        Swing(arrays, "A", 1.8).over_limit()


def test_integral_is_zero_at_a_fractional_top() -> None:
    arrays = synthetic()
    arrays["grip_F"] = np.tile([1.0, 0.0, 0.0], (60, 1))
    swing = Swing(arrays, "A", 1.8)
    top = swing.event("top")
    assert top % 1 == pytest.approx(0.6)
    channel = next(p for p in PACKAGES if p.key == "K04").channels[2]
    impulse = channel.values(swing)
    # Channel is a magnitude: 0.6 of a 10 ms step before top, 0.4 after.
    np.testing.assert_allclose(impulse[[23, 24]], [0.006, 0.004])
    signed = _integral(arrays["grip_F"], swing)
    assert sample(signed, np.array([top]))[0, 0] == pytest.approx(0.0)


def test_cli_builds_video_and_tables(tmp_path: Path) -> None:
    pytest.importorskip("imageio_ffmpeg")
    loads = {"fit_residual_F": np.full((60, 3), 99.0)}
    np.savez(tmp_path / "a.npz", **(synthetic() | loads))
    np.savez(tmp_path / "b.npz", **synthetic(80, 120.0))
    out = tmp_path / "out"
    argv = [str(tmp_path / "a.npz"), str(tmp_path / "b.npz"), "--out", str(out)]
    argv += ["--heights", "1.8", "1.9", "--samples", "4", "--only", "K01"]
    assert cli.main([*argv, "--limit", "Synthetic data"]) == 0
    assert next(out.glob("K01_*.mp4")).stat().st_size > 0
    assert "normalised" in (out / "summary.csv").read_text(encoding="utf-8")
    assert "Synthetic data" in (out / "SUMMARY.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("case", ["marked", "untrusted", "unknown", "all_invalid"])
def test_summary_reports_maxima_over_valid_samples_only(case: str) -> None:
    clean = synthetic() | {
        "fit_residual_F": np.zeros((60, 3)),
        "last_trusted": np.array(50),
    }
    residual = np.zeros((60, 3))
    changes: dict[str, np.ndarray] = {"fit_residual_F": residual}
    if case == "marked":
        residual[30:, 0] = 99.0
    elif case == "untrusted":
        changes["last_trusted"] = np.array(30)
    elif case == "unknown":
        residual[30:, 0] = np.nan
    else:
        residual[:, 0] = 99.0
    grip = np.tile([1.0, 0.0, 0.0], (60, 1))
    grip[31:] *= 100.0
    swings = (
        Swing(clean | changes | {"grip_F": grip}, "A", 1.8),
        Swing(clean | {"grip_F": np.zeros((60, 3))}, "B", 1.8),
    )
    frames = np.array([10.0, 20.0, 40.0])
    if case == "unknown":  # no residual evidence: refuse rather than report
        with pytest.raises(ValueError, match="residual"):
            cli._rows(swings, (frames, frames), frames / 100)
        return
    rows = cli._rows(swings, (frames, frames), frames / 100)
    found = {r["kind"]: r for r in rows if r["channel"] == "Net force on club"}
    for kind, scale in (("absolute", 1.0), ("normalised", 80.0 * GRAVITY_M_S2)):
        row = found[kind]
        assert row["swing_peak"] == pytest.approx(100.0 / scale)
        if case == "all_invalid":
            assert row["valid_samples"] == 0
            for key in ("swing_peak", "reference_peak", "largest_difference"):
                assert row[f"valid_{key}"] == "unavailable"
            assert row["valid_at_reference_time_s"] == "unavailable"
        else:
            assert row["valid_samples"] == 2
            assert row["valid_swing_peak"] == pytest.approx(1.0 / scale)
            assert row["valid_largest_difference"] == pytest.approx(1.0 / scale)
            assert row["valid_reference_peak"] == 0.0
            assert row["valid_at_reference_time_s"] == pytest.approx(0.1)

_EXTREMA_KEYS = (
    "swing_peak", "reference_peak", "largest_difference", "at_reference_time_s",
    "valid_swing_peak", "valid_reference_peak", "valid_largest_difference",
    "valid_at_reference_time_s",
)
_NONFINITE = (np.nan, np.inf, -np.inf)


@pytest.mark.parametrize("bad", _NONFINITE)
def test_summary_excludes_nonfinite_channel_samples(bad: float) -> None:
    clean = synthetic() | {
        "fit_residual_F": np.zeros((60, 3)),
        "last_trusted": np.array(50),
    }
    grip_a = np.tile([1.0, 0.0, 0.0], (60, 1))
    grip_b = np.tile([2.0, 0.0, 0.0], (60, 1))
    grip_a[20, 0] = bad
    grip_b[20, 0] = bad
    swings = (
        Swing(clean | {"grip_F": grip_a}, "A", 1.8),
        Swing(clean | {"grip_F": grip_b}, "B", 1.8),
    )
    frames = np.array([10.0, 20.0, 40.0])
    rows = cli._rows(swings, (frames, frames), frames / 100)
    found = {r["kind"]: r for r in rows if r["channel"] == "Net force on club"}
    for kind, scale in (("absolute", 1.0), ("normalised", 80.0 * GRAVITY_M_S2)):
        row = found[kind]
        assert row["valid_samples"] == 2
        assert row["valid_swing_peak"] == pytest.approx(1.0 / scale)
        assert row["valid_reference_peak"] == pytest.approx(2.0 / scale)
        for key in _EXTREMA_KEYS:
            assert np.isfinite(row[key]), key


@pytest.mark.parametrize("bad", _NONFINITE)
def test_summary_reports_unavailable_when_channel_is_never_finite(bad: float) -> None:
    clean = synthetic() | {
        "fit_residual_F": np.zeros((60, 3)),
        "last_trusted": np.array(50),
    }
    grip = np.full((60, 3), bad)
    swings = (
        Swing(clean | {"grip_F": grip}, "A", 1.8),
        Swing(clean | {"grip_F": grip.copy()}, "B", 1.8),
    )
    frames = np.array([10.0, 20.0, 40.0])
    rows = cli._rows(swings, (frames, frames), frames / 100)
    affected = [r for r in rows if r["channel"] == "Net force on club"]
    assert len(affected) == 2
    for row in affected:
        assert row["valid_samples"] == 0
        for key in _EXTREMA_KEYS:
            assert row[key] == "unavailable", key
    unaffected = [r for r in rows if r["package"] == "K00"]
    assert unaffected
    for row in unaffected:
        assert row["valid_samples"] == 3
        for key in _EXTREMA_KEYS:
            assert np.isfinite(row[key]), key


@pytest.mark.parametrize("mass", [0.0, -80.0, np.nan, np.inf])
def test_cli_refuses_invalid_mass_before_writing_outputs(
    tmp_path: Path, mass: float
) -> None:
    np.savez(tmp_path / "a.npz", **(synthetic() | {"total_mass": np.array(mass)}))
    np.savez(tmp_path / "b.npz", **synthetic(80, 120.0))
    out = tmp_path / "out"
    argv = [str(tmp_path / "a.npz"), str(tmp_path / "b.npz"), "--out", str(out)]
    argv += ["--heights", "1.8", "1.9", "--samples", "4", "--only", "K00"]
    with pytest.raises(ValueError, match="mass"):
        cli.main(argv)
    assert not out.exists()


def test_cli_summary_never_writes_nonfinite_values(tmp_path: Path) -> None:
    pytest.importorskip("imageio_ffmpeg")
    arrays = synthetic()
    arrays["grip_F"] = arrays["grip_F"].copy()
    arrays["grip_F"][5, 0] = np.nan
    np.savez(tmp_path / "a.npz", **arrays)
    np.savez(tmp_path / "b.npz", **synthetic(80, 120.0))
    out = tmp_path / "out"
    argv = [str(tmp_path / "a.npz"), str(tmp_path / "b.npz"), "--out", str(out)]
    argv += ["--heights", "1.8", "1.9", "--samples", "4", "--only", "K00"]
    assert cli.main(argv) == 0
    assert next(out.glob("K00_*.mp4")).stat().st_size > 0
    with (out / "summary.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for value in row.values():
            assert value.lower() not in {"nan", "inf", "-inf", "infinity", "-infinity"}
    k00 = [r for r in rows if r["package"] == "K00"]
    assert k00
    for row in k00:
        assert int(row["valid_samples"]) == 4
        for key in _EXTREMA_KEYS:
            assert np.isfinite(float(row[key])), key


def test_shading_marks_nonfinite_channel_samples() -> None:
    arrays = synthetic() | {"last_trusted": np.array(50)}
    arrays["grip_F"] = arrays["grip_F"].copy()
    arrays["grip_F"][20, 0] = np.nan
    swing = Swing(arrays, "A", 1.8)
    frames = np.array([10.0, 20.0, 30.0])
    rejected = [False, True, False]
    for axis in _plotted(swing, frames, "K04", 0):
        paths = [p for c in axis.collections for p in c.get_paths()]
        inside = [[any(p.contains_point((x + step, 0.5)) for p in paths)
                   for x in range(len(frames))] for step in (-0.25, 0.25)]
        inside[0][0], inside[1][-1] = inside[1][0], inside[0][-1]
        shaded = [left and right for left, right in zip(*inside, strict=True)]
        assert shaded == rejected


def _plotted(swing: Swing, frames: np.ndarray, key: str, channel: int) -> list:
    """Absolute and normalised axes of one channel, drawn by the renderer."""
    package = next(p for p in PACKAGES if p.key == key)
    figure = plt.figure()
    grid = figure.add_gridspec(len(package.channels), 4)
    time = np.arange(len(frames), dtype=float)
    render._traces(figure, grid, package, (swing, swing), (frames, frames), time)
    plt.close(figure)
    return figure.axes[2 * channel : 2 * channel + 2]


def test_impulse_plots_and_tables_are_zero_at_a_fractional_top() -> None:
    arrays = synthetic()
    arrays["grip_F"] = np.tile([1.0, 0.0, 0.0], (60, 1))
    swing = Swing(arrays, "A", 1.8)
    frames = np.array([swing.event("top")])  # frame 23.6
    rows = cli._rows((swing, swing), (frames, frames), frames / 100)
    found = [r for r in rows if r["channel"] == "Impulse from top"]
    assert [r["kind"] for r in found] == ["absolute", "normalised"]
    for row in found:
        assert row["swing_peak"] == pytest.approx(0.0, abs=1e-12)
        assert row["valid_swing_peak"] == pytest.approx(0.0, abs=1e-12)
    for axis in _plotted(swing, frames, "K04", 2):
        assert axis.lines[0].get_ydata()[0] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("bad", _NONFINITE)
def test_arrows_scale_uses_finite_samples_only(bad: float) -> None:
    frames = np.linspace(5.9, 51.0, 12)
    package = next(p for p in PACKAGES if p.key == "K04")
    clean = synthetic() | {"last_trusted": np.array(50)}
    broken = clean | {"grip_F": np.array(clean["grip_F"], dtype=float)}
    broken["grip_F"][5, 0] = bad
    swings = (Swing(broken, "A", 1.8), Swing(clean, "B", 1.8))
    clocks = (frames, frames)
    tails, tips, peak = render._arrows(package, swings, clocks)
    vectors = [sample(s.data["grip_F"], f) for s, f in zip(swings, clocks, strict=True)]
    norms = np.array([np.linalg.norm(v, axis=1) for v in vectors])
    finite = np.isfinite(norms)
    assert finite.any() and not finite.all()
    assert isinstance(peak, float) and np.isfinite(peak)
    assert peak == pytest.approx(norms[finite].max())
    for tail, tip, vector, ok in zip(tails, tips, vectors, finite, strict=True):
        drawn = ok & np.isfinite(tail).all(1)
        assert int(drawn.sum()) >= len(frames) - 1
        for k in range(len(frames)):
            if drawn[k]:
                expected = tail[k] + 0.9 * vector[k] / max(peak, 1e-9)
                np.testing.assert_allclose(tip[k], expected)
            else:
                assert not np.isfinite(tip[k]).any()


@pytest.mark.parametrize("bad", _NONFINITE)
def test_arrows_report_unavailable_when_no_vector_is_finite(bad: float) -> None:
    frames = np.linspace(5.9, 51.0, 12)
    package = next(p for p in PACKAGES if p.key == "K04")
    grip = np.full((60, 3), bad)
    swings = (
        Swing(synthetic() | {"grip_F": grip}, "A", 1.8),
        Swing(synthetic() | {"grip_F": grip.copy()}, "B", 1.8),
    )
    _tails, tips, peak = render._arrows(package, swings, (frames, frames))
    assert peak is None
    assert not any(np.isfinite(tip).any() for tip in tips)
    caption = render._arrow_caption(peak)
    assert caption == "Arrow: unavailable (no finite load sample)"
    assert "nan" not in caption.lower() and "inf" not in caption.lower()


def test_arrow_caption_states_finite_peak() -> None:
    assert render._arrow_caption(987.6) == "Arrow: 0.9 m = 988 N (same for both)"


@pytest.mark.parametrize("bad", _NONFINITE)
def test_cli_renders_arrow_package_with_one_nonfinite_load_sample(
    tmp_path: Path, bad: float
) -> None:
    pytest.importorskip("imageio_ffmpeg")
    arrays = synthetic()
    arrays["grip_F"] = np.array(arrays["grip_F"], dtype=float)
    arrays["grip_F"][5, 0] = bad
    np.savez(tmp_path / "a.npz", **arrays)
    np.savez(tmp_path / "b.npz", **synthetic(80, 120.0))
    out = tmp_path / "out"
    argv = [str(tmp_path / "a.npz"), str(tmp_path / "b.npz"), "--out", str(out)]
    argv += ["--heights", "1.8", "1.9", "--samples", "12", "--only", "K04"]
    assert cli.main(argv) == 0
    assert next(out.glob("K04_*.mp4")).stat().st_size > 0
    with (out / "summary.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    for row in rows:
        for value in row.values():
            assert value.lower() not in {"nan", "inf", "-inf", "infinity", "-infinity"}


def test_cli_renders_arrow_package_when_no_load_sample_is_finite(tmp_path: Path) -> None:
    pytest.importorskip("imageio_ffmpeg")
    arrays = synthetic() | {"grip_F": np.full((60, 3), np.nan)}
    np.savez(tmp_path / "a.npz", **arrays)
    np.savez(tmp_path / "b.npz", **synthetic(80, 120.0))
    out = tmp_path / "out"
    argv = [str(tmp_path / "a.npz"), str(tmp_path / "b.npz"), "--out", str(out)]
    argv += ["--heights", "1.8", "1.9", "--samples", "12", "--only", "K04"]
    assert cli.main(argv) == 0
    assert next(out.glob("K04_*.mp4")).stat().st_size > 0


def _bounded_skeleton() -> dict[str, np.ndarray]:
    """Synthetic arrays whose bone x and y are the frame index, z = 0."""
    arrays = synthetic() | {"last_trusted": np.array(50)}
    body_pos = np.zeros_like(arrays["body_pos"], dtype=float)
    body_pos[:, :, 0] = np.arange(60)[:, None]
    body_pos[:, :, 1] = np.arange(60)[:, None]
    return arrays | {
        "body_pos": body_pos,
        "hands_pos": np.zeros((60, 3)),
        "face_pos": np.zeros((60, 3)),
    }


def _figure_limits(swings: tuple[Swing, Swing], frames: np.ndarray) -> list[tuple]:
    figure = plt.figure()
    grid = figure.add_gridspec(1, 2)
    bones = [render._bones(s, frames) for s in swings]
    render._figures(figure, grid, bones)
    limits = [(axis.get_xlim(), axis.get_ylim()) for axis in figure.axes]
    plt.close(figure)
    return limits


@pytest.mark.parametrize("bad", _NONFINITE)
def test_figure_limits_ignore_nonfinite_bone_samples(bad: float) -> None:
    frames = np.array([5.9, 10.0, 20.0, 30.0])
    clean = _bounded_skeleton()
    # Sampled x and y: club 0; skeleton 5.9, 10, 20, 30. z is zero everywhere.
    full = [((-30.2, 0.2), (-0.1, 0.3)), ((-0.2, 30.2), (-0.1, 0.3))]
    without_30 = [((-20.2, 0.2), (-0.1, 0.3)), ((-0.2, 20.2), (-0.1, 0.3))]

    def limits_with(frame: int | None) -> list:
        broken = clean | {"body_pos": clean["body_pos"].copy()}
        if frame is not None:
            broken["body_pos"][frame, :, :2] = bad
        swing = Swing(broken, "A", 1.8)
        return _figure_limits((swing, swing), frames)

    for case, expected in ((None, full), (20, full), (30, without_30)):
        for got, (xlim, ylim) in zip(limits_with(case), expected, strict=True):
            assert got[0] == pytest.approx(xlim)
            assert got[1] == pytest.approx(ylim)


def test_figure_limits_fall_back_when_no_bone_sample_is_finite() -> None:
    frames = np.array([5.9, 10.0, 20.0, 30.0])
    clean = _bounded_skeleton()
    broken = clean | {
        "body_pos": np.full_like(clean["body_pos"], np.nan),
        "hands_pos": np.full((60, 3), np.nan),
        "face_pos": np.full((60, 3), np.nan),
    }
    swing = Swing(broken, "A", 1.8)
    for xlim, ylim in _figure_limits((swing, swing), frames):
        assert xlim == (-1.0, 1.0) and ylim == (-1.0, 1.0)


@pytest.mark.parametrize(
    "frames, rejected",
    [
        ([29.0, 30.25, 30.5, 30.75, 32.0], [False, True, True, True, False]),
        ([10.0, 20.0, 31.0, 40.0], [False, False, True, False]),
        ([10.0, 20.0, 40.0, 31.0], [False, False, False, True]),
    ],
)
def test_shading_marks_every_sample_the_summary_rejects(
    frames: list[float], rejected: list[bool]
) -> None:
    arrays = synthetic() | {"last_trusted": np.array(50)}
    arrays["fit_residual_F"][31, 0] = 51.0
    swing = Swing(arrays, "A", 1.8)
    assert (~swing.valid(np.array(frames))).tolist() == rejected
    for axis in _plotted(swing, np.array(frames), "K04", 0):
        paths = [p for c in axis.collections for p in c.get_paths()]
        inside = [[any(p.contains_point((x + step, 0.5)) for p in paths)
                   for x in range(len(frames))] for step in (-0.25, 0.25)]
        # The outermost samples only have an inward half-interval.
        inside[0][0], inside[1][-1] = inside[1][0], inside[0][-1]
        shaded = [left and right for left, right in zip(*inside, strict=True)]
        assert shaded == rejected
