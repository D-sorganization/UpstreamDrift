"""Same-player landmark statistics and mixed optical inputs (#17939)."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from src.motion_capture.swinglab_viewer.swing_variability import (
    Trial,
    compare,
    read_trial,
)

pytestmark = pytest.mark.unit


def swing(values: Sequence[float | None], step: int = 1, player: str = "A") -> Trial:
    return Trial(
        player=player,
        pins=list(range(0, 10 * step, step)),
        curves={"angle": list(values)},
    )


def test_align_before_sample_sd_and_estimate_noise_on_native_frames() -> None:
    a = swing(list(range(10)))
    b = swing((2 + np.arange(19) / 2).tolist(), 2)
    result = compare([a, b])
    curve = result["metrics"]["angle"]
    np.testing.assert_allclose(curve["mean"], np.linspace(1, 10, 91))
    np.testing.assert_allclose(curve["sd"], np.sqrt(2))
    assert curve["noise"] == pytest.approx(0, abs=1e-12)
    noisy = swing([(-1) ** i for i in range(10)])
    repeated = compare([noisy, noisy])["metrics"]["angle"]
    assert repeated["noise"] == pytest.approx(48 / 35)
    assert repeated["sd"] == [0] * 91


def test_rank_ties_by_landmark_and_name_without_bridging_gaps() -> None:
    a, b = swing([0] * 10), swing([0] * 10)
    for trial, value in [(a, -2), (b, 2)]:
        trial.curves["angle"][2:5] = [value, np.nan, value]
        trial.curves["alpha"] = trial.curves["angle"].copy()
    result = compare([b, a])
    assert json.dumps(result, allow_nan=False)
    assert result["metrics"]["angle"]["sd"][21:40] == [None] * 19
    top = result["hotspots"][:4]
    assert [(v["pin"], v["metric"]) for v in top] == [
        (3, "alpha"),
        (3, "angle"),
        (5, "alpha"),
        (5, "angle"),
    ]
    assert top[0]["cv"] is None and top[0]["range"] == 4
    assert top[0]["sd"] == pytest.approx(np.sqrt(8))


def test_fail_closed_on_mixed_players_bad_landmarks_or_wrong_lengths() -> None:
    a = swing([0] * 10)
    for other in [[], [swing([1] * 10, player="B")], [swing([1] * 9)]]:
        with pytest.raises(ValueError):
            compare([a, *other])
    with pytest.raises(ValueError):
        compare([a, swing([1] * 10).model_copy(update={"pins": [1] * 10})])


def test_mixed_rw3_c3d_speed_and_extra_curves(tmp_path: Path) -> None:
    ezc3d = pytest.importorskip("ezc3d")
    c = ezc3d.c3d()
    c["parameters"]["POINT"]["RATE"]["value"] = [100.0]
    c["parameters"]["POINT"]["LABELS"]["value"] = ["Club"]
    c["parameters"]["POINT"]["UNITS"]["value"] = ["mm"]
    points = np.ones((4, 1, 10))
    points[0, 0] = np.arange(10) * 30
    c["data"]["points"] = points
    c.write(str(tmp_path / "two.c3d"))
    (tmp_path / "one.rw3").write_text(
        "[Units]\ncms\n[Sample Rate]\n100\n[Samples]\n10\n[Items]\n1\n[Subitems]\n9\n[Data]\n"
        + "\t".join(
            f"Club|{axis}"
            for axis in ["X", "Y", "Z", "Xx", "Xy", "Xz", "Yx", "Yy", "Yz"]
        )
        + "\n"
        + "".join(f"{i}\t0\t0\t1\t0\t0\t0\t1\t0\n" for i in range(10))
    )
    trials = []
    for name in ("one.rw3", "two.c3d"):
        spec = tmp_path / f"{name}.json"
        spec.write_text(
            json.dumps(
                {
                    "capture": name,
                    "player": "private",
                    "pins": list(range(10)),
                    "curves": {"FE (deg)": [5] * 10},
                }
            )
        )
        trials.append(read_trial(spec))
    result = compare(trials)
    assert "private" not in json.dumps(result)
    np.testing.assert_allclose(result["metrics"]["Club speed (m/s)"]["mean"], 2)
    assert result["metrics"]["FE (deg)"]["mean"] == [5] * 91


def test_omit_missing_trials_but_keep_the_effective_sample_count() -> None:
    a, b, c = (swing([k] * 10) for k in (1, 3, 5))
    c.curves["angle"][4] = None
    metric = compare([a, b, c])["metrics"]["angle"]
    assert metric["count"][40] == 2 and metric["count"][50] == 3
    assert metric["mean"][40] == 2 and metric["mean"][50] == 3
    assert metric["sd"][40] == pytest.approx(np.sqrt(2))


def test_duplicate_files_and_unreadable_metric_names_are_refused() -> None:
    a = swing([0] * 10)
    a.source = Path("duplicate.rw3")
    with pytest.raises(ValueError, match="distinct"):
        compare([a, a])
    a.source = None
    a.curves[" "] = [0.0] * 10
    with pytest.raises(ValueError, match="metric"):
        compare([a, a])


@pytest.mark.parametrize("factor", [1e-200, 1e200])
def test_unit_scale_cannot_erase_or_inflate_hotspots(factor: float) -> None:
    profile = compare([swing([factor] * 10), swing([2 * factor] * 10)])
    row = profile["hotspots"][0]
    assert row["sd"] / factor == pytest.approx(np.sqrt(0.5))
    assert row["score"] == pytest.approx(1 / np.sqrt(5))
    assert row["cv"] == pytest.approx(np.sqrt(2) / 3)
    assert json.dumps(profile, allow_nan=False)


@pytest.mark.parametrize("factor", [1e-200, 1e200])
def test_pooled_noise_tracks_the_metric_scale_with_gaps(factor: float) -> None:
    alternating = swing([(-1) ** i * factor for i in range(10)])
    missing = swing([None] * 10)
    profile = compare([alternating, missing])
    metric = profile["metrics"]["angle"]
    assert metric["noise"] / factor == pytest.approx(48 / 35)
    assert metric["mean"] == [None] * 91
    assert not profile["hotspots"]
    assert json.dumps(profile, allow_nan=False)


def test_trial_order_cannot_break_landmark_ties() -> None:
    a, b, c = [swing([x] * 10) for x in (0.1, 0.2, -0.3)]
    forward = compare([a, b, c])
    assert forward == compare([c, b, a])
    assert [row["pin"] for row in forward["hotspots"]] == list(range(1, 11))


def test_unrepresentable_range_is_rejected_before_export() -> None:
    with pytest.raises(ValueError, match="representable"):
        compare([swing([1e308] * 10), swing([-1e308] * 10)])


def test_nonfinite_native_residual_is_not_treated_as_a_missing_window() -> None:
    trial = swing([(-1) ** i * 1.5e308 for i in range(10)])
    with pytest.raises(ValueError, match="representable"):
        compare([trial, trial])


def test_representable_interpolation_does_not_create_gaps() -> None:
    # Adjacent opposite signs have an unrepresentable difference, but
    # interpolation is a convex combination. Missing values stay missing.
    trial = swing([1e308, -1e308, None, None, *([0.0] * 6)])
    curve = compare([trial, trial])["metrics"]["angle"]
    assert curve["count"][:11] == [2] * 11
    assert curve["mean"][5] == 0
    assert curve["mean"][11:40] == [None] * 29


def test_unrepresentable_cv_is_refused() -> None:
    with pytest.raises(ValueError, match="representable"):
        compare([swing([x] * 10) for x in (1e100, -1e100, 1e-300)])
