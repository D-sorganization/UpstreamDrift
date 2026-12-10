"""Tests for DTW motion-matched comparison and per-site RMSE heatmap (#16464)."""

from __future__ import annotations

import numpy as np
import pytest
from src.shared.python.motion_matching.dtw_comparison import (
    compare_motion_matched,
    dtw_align,
    render_rmse_heatmap,
)

pytestmark = pytest.mark.unit


def _two_site_series(n: int = 8) -> np.ndarray:
    """Two sites (S=2) moving on distinct smooth paths, shape (n, 2, 3)."""
    t = np.linspace(0.0, 1.0, n)
    site_a = np.column_stack([t, 0.5 * t**2, np.zeros(n)])
    site_b = np.column_stack([np.zeros(n), t, 0.25 * np.sin(2 * np.pi * t)])
    return np.stack([site_a, site_b], axis=1)


def test_dtw_align_identical_series_zero_cost() -> None:
    ref = np.array([[0.0], [1.0], [2.0]])
    out = dtw_align(ref, ref.copy())
    assert out.total_cost == pytest.approx(0.0)
    assert out.reference_index == (0, 1, 2)
    assert out.candidate_index == (0, 1, 2)


def test_dtw_align_known_path() -> None:
    ref = np.array([[0.0], [1.0], [2.0]])
    cand = np.array([[0.0], [0.1], [1.0], [2.0]])
    out = dtw_align(ref, cand)
    assert out.reference_index[0] == 0
    assert out.reference_index[-1] == 2
    assert out.candidate_index[0] == 0
    assert out.candidate_index[-1] == 3
    assert out.mean_cost == pytest.approx(out.total_cost / len(out.reference_index))
    # Monotone non-decreasing along both axes.
    assert all(
        a <= b
        for a, b in zip(out.reference_index, out.reference_index[1:], strict=False)
    )
    assert all(
        a <= b
        for a, b in zip(out.candidate_index, out.candidate_index[1:], strict=False)
    )


def test_dtw_align_rejects_empty() -> None:
    with pytest.raises(ValueError, match="at least 1 frame"):
        dtw_align(np.zeros((0, 3)), np.zeros((3, 3)))


def test_dtw_align_rejects_non_finite() -> None:
    bad = np.array([[0.0], [np.nan]])
    with pytest.raises(ValueError, match="finite"):
        dtw_align(bad, bad.copy())


def test_dtw_align_rejects_feature_mismatch() -> None:
    with pytest.raises(ValueError, match="feature"):
        dtw_align(np.zeros((3, 2)), np.zeros((3, 4)))


def test_dtw_align_band_unreachable_rejected() -> None:
    ref = np.zeros((10, 1))
    cand = np.zeros((3, 1))
    with pytest.raises(ValueError, match="band"):
        dtw_align(ref, cand, band=0)


def test_compare_exact_repeat_zero_rmse() -> None:
    ref = _two_site_series()
    cand = ref.copy()
    result = compare_motion_matched(ref, cand, ["hip", "clubhead"])
    assert result.overall_dtw_rmse_m == pytest.approx(0.0)
    assert result.overall_sample_rmse_m == pytest.approx(0.0)
    assert [s.site for s in result.per_site] == ["hip", "clubhead"]
    assert all(s.dtw_aligned_rmse_m == pytest.approx(0.0) for s in result.per_site)


def test_compare_dtw_improves_on_shifted_candidate() -> None:
    ref = _two_site_series(12)
    # Candidate repeats every frame twice then drops duplicates is complex;
    # instead delay by one frame (first frame held), same length.
    cand = np.vstack([ref[:1], ref[:-1]])
    result = compare_motion_matched(ref, cand, ["hip", "clubhead"])
    assert result.overall_sample_rmse_m is not None
    assert result.overall_sample_rmse_m > 0.0
    assert result.overall_dtw_rmse_m <= result.overall_sample_rmse_m


def test_compare_unequal_lengths_sample_rmse_none() -> None:
    ref = _two_site_series(8)
    cand = _two_site_series(5)
    result = compare_motion_matched(ref, cand, ["hip", "clubhead"])
    assert result.overall_sample_rmse_m is None
    assert all(s.sample_aligned_rmse_m is None for s in result.per_site)
    assert result.overall_dtw_rmse_m >= 0.0


def test_compare_site_error_matrix_shape_and_values() -> None:
    ref = _two_site_series(6)
    cand = ref + 0.01  # uniform 10 mm offset on every coordinate
    result = compare_motion_matched(ref, cand, ["hip", "clubhead"])
    matrix = result.site_error_matrix_m
    assert matrix.shape == (2, len(result.alignment.reference_index))
    # Per-site Euclidean error of a uniform (0.01, 0.01, 0.01) offset.
    assert matrix == pytest.approx(np.full_like(matrix, 0.01 * np.sqrt(3.0)))


def test_compare_rejects_site_name_mismatch() -> None:
    ref = _two_site_series(4)
    with pytest.raises(ValueError, match="site_names"):
        compare_motion_matched(ref, ref.copy(), ["only-one"])


def test_compare_rejects_mismatched_sites() -> None:
    with pytest.raises(ValueError, match="site"):
        compare_motion_matched(_two_site_series(4), _two_site_series(4)[:, :1], ["a"])


def test_compare_rejects_duplicate_site_names() -> None:
    ref = _two_site_series(4)
    with pytest.raises(ValueError, match="unique"):
        compare_motion_matched(ref, ref.copy(), ["hip", "hip"])


def test_render_rmse_heatmap_returns_figure() -> None:
    plt_mod = pytest.importorskip("matplotlib")
    plt_mod.use("Agg")
    pyplot = pytest.importorskip("matplotlib.pyplot")
    ref = _two_site_series(6)
    result = compare_motion_matched(ref, ref + 0.02, ["hip", "clubhead"])
    fig = render_rmse_heatmap(result)
    try:
        assert len(fig.axes) >= 1
    finally:
        pyplot.close(fig)
