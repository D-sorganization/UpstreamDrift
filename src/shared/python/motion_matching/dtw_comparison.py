"""Motion-matched comparison: DTW alignment and per-site RMSE heatmap (#16464).

Part 5/5 of the Motion Datasets series (parent epics #16344/#16430). Given a
reference trajectory and a candidate (simulated or retargeted) trajectory over
the same named sites, align them with dynamic time warping (DTW) so timing
differences do not dominate the score, then report per-site RMSE before
(sample-aligned) and after (DTW-aligned) warping, plus the per-site error
matrix behind the heatmap view.

Units are SI throughout: positions in metres, frames are samples (the sample
 clocks of the two inputs may differ; DTW aligns by sample index, not time).

Public API:
    DtwAlignment             -- frozen warping path plus costs.
    dtw_align                -- compute the DTW path between two trajectories.
    SiteRmse                 -- per-site RMSE pair (sample / DTW-aligned).
    MotionMatchedComparison  -- full comparison result.
    compare_motion_matched   -- DTW-align two (T, S, 3) site trajectories.
    render_rmse_heatmap      -- per-site error heatmap figure.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = [
    "DtwAlignment",
    "MotionMatchedComparison",
    "SiteRmse",
    "compare_motion_matched",
    "dtw_align",
    "render_rmse_heatmap",
]


@dataclass(frozen=True)
class DtwAlignment:
    """DTW warping path: paired sample indices and accumulated local cost."""

    reference_index: tuple[int, ...]
    candidate_index: tuple[int, ...]
    total_cost: float
    mean_cost: float


@dataclass(frozen=True)
class SiteRmse:
    """Per-site RMSE in metres, sample-aligned and DTW-aligned."""

    site: str
    sample_aligned_rmse_m: float | None
    dtw_aligned_rmse_m: float


@dataclass(frozen=True, eq=False)
class MotionMatchedComparison:
    """Motion-matched comparison over named 3D sites."""

    sites: tuple[str, ...]
    per_site: tuple[SiteRmse, ...]
    overall_sample_rmse_m: float | None
    overall_dtw_rmse_m: float
    alignment: DtwAlignment
    site_error_matrix_m: np.ndarray = field(repr=False)


def _as_finite_2d(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D (frames, features), got shape {arr.shape}")
    if arr.shape[0] < 1:
        raise ValueError(f"{name} must contain at least 1 frame, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _band_allows(i: int, j: int, n: int, m: int, band: int | None) -> bool:
    if band is None:
        return True
    if n == 1 or m == 1:
        return abs(i - j) <= band
    scaled_j = j * (n - 1) / (m - 1)
    return abs(i - scaled_j) <= band


def dtw_align(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    band: int | None = None,
) -> DtwAlignment:
    """Align two trajectories by DTW with Euclidean local cost.

    Args:
        reference: ``(N, D)`` reference frames.
        candidate: ``(M, D)`` candidate frames.
        band: Optional Sakoe-Chiba band width in scaled sample-index units;
            pairs further off the diagonal warp are forbidden.

    Raises:
        ValueError: On empty or non-finite input, feature-dimension mismatch,
            a negative band, or when the band admits no complete path.
    """
    if band is not None and band < 0:
        raise ValueError(f"band must be >= 0, got {band}")
    ref = _as_finite_2d(reference, "reference")
    cand = _as_finite_2d(candidate, "candidate")
    if ref.shape[1] != cand.shape[1]:
        raise ValueError(
            "reference and candidate feature dimensions must match, "
            f"got {ref.shape[1]} and {cand.shape[1]}"
        )
    n, m = ref.shape[0], cand.shape[0]
    # Local cost matrix (Euclidean distance between frames).
    diff = ref[:, None, :] - cand[None, :, :]
    local = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))

    accumulated = np.full((n, m), np.inf)
    for i in range(n):
        for j in range(m):
            if not _band_allows(i, j, n, m, band):
                continue
            if i == 0 and j == 0:
                accumulated[i, j] = local[i, j]
                continue
            predecessors = [
                accumulated[i - 1, j] if i > 0 else np.inf,
                accumulated[i, j - 1] if j > 0 else np.inf,
                accumulated[i - 1, j - 1] if i > 0 and j > 0 else np.inf,
            ]
            accumulated[i, j] = local[i, j] + min(predecessors)
    if not np.isfinite(accumulated[n - 1, m - 1]):
        raise ValueError(f"no DTW path within band={band} for lengths {n} and {m}")

    ref_path: list[int] = []
    cand_path: list[int] = []
    i, j = n - 1, m - 1
    while True:
        ref_path.append(i)
        cand_path.append(j)
        if i == 0 and j == 0:
            break
        options = (
            (accumulated[i - 1, j - 1], i - 1, j - 1) if i > 0 and j > 0 else None,
            (accumulated[i - 1, j], i - 1, j) if i > 0 else None,
            (accumulated[i, j - 1], i, j - 1) if j > 0 else None,
        )
        best = min(
            (opt for opt in options if opt is not None),
            key=lambda opt: opt[0],
        )
        _, i, j = best
    ref_path.reverse()
    cand_path.reverse()
    total = float(accumulated[n - 1, m - 1])
    return DtwAlignment(
        reference_index=tuple(ref_path),
        candidate_index=tuple(cand_path),
        total_cost=total,
        mean_cost=total / len(ref_path),
    )


def _validate_sites(
    reference: np.ndarray,
    candidate: np.ndarray,
    site_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    ref = np.asarray(reference, dtype=float)
    cand = np.asarray(candidate, dtype=float)
    if ref.ndim != 3 or ref.shape[2] != 3:
        raise ValueError(
            f"reference must have shape (frames, sites, 3), got {ref.shape}"
        )
    if cand.ndim != 3 or cand.shape[2] != 3:
        raise ValueError(
            f"candidate must have shape (frames, sites, 3), got {cand.shape}"
        )
    if ref.shape[1] != cand.shape[1]:
        raise ValueError(
            "reference and candidate site counts must match, "
            f"got {ref.shape[1]} and {cand.shape[1]}"
        )
    sites = tuple(site_names)
    if len(sites) != ref.shape[1]:
        raise ValueError(
            f"site_names must name every site: {len(sites)} names for {ref.shape[1]} sites"
        )
    if len(set(sites)) != len(sites):
        raise ValueError("site_names must be unique")
    if any(not name for name in sites):
        raise ValueError("site_names must be non-empty strings")
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(cand))):
        raise ValueError("reference and candidate must contain only finite values")
    if ref.shape[0] < 1 or cand.shape[0] < 1:
        raise ValueError("reference and candidate must contain at least 1 frame")
    return ref, cand, sites


def compare_motion_matched(
    reference: np.ndarray,
    candidate: np.ndarray,
    site_names: Sequence[str],
    *,
    band: int | None = None,
) -> MotionMatchedComparison:
    """DTW-align two site trajectories and score per-site RMSE.

    Args:
        reference: ``(N, S, 3)`` reference site positions in metres.
        candidate: ``(M, S, 3)`` candidate site positions in metres.
        site_names: Name per site, in axis-1 order.
        band: Optional DTW band forwarded to :func:`dtw_align`.

    Returns:
        Comparison with per-site RMSE (sample-aligned ``None`` when the frame
        counts differ), the DTW path, and the ``(S, path_length)`` per-site
        Euclidean error matrix used by :func:`render_rmse_heatmap`.
    """
    ref, cand, sites = _validate_sites(reference, candidate, site_names)
    n_sites = ref.shape[1]
    flat_ref = ref.reshape(ref.shape[0], n_sites * 3)
    flat_cand = cand.reshape(cand.shape[0], n_sites * 3)
    alignment = dtw_align(flat_ref, flat_cand, band=band)

    ref_idx = np.array(alignment.reference_index)
    cand_idx = np.array(alignment.candidate_index)
    paired_diff = ref[ref_idx] - cand[cand_idx]  # (path, S, 3)
    site_errors = np.linalg.norm(paired_diff, axis=2)  # (path, S)
    matrix = site_errors.T.copy()

    same_length = ref.shape[0] == cand.shape[0]
    per_site: list[SiteRmse] = []
    for s, name in enumerate(sites):
        dtw_rmse = float(np.sqrt(np.mean(site_errors[:, s] ** 2)))
        sample_rmse = None
        if same_length:
            sample_rmse = float(
                np.sqrt(np.mean(np.sum((ref[:, s] - cand[:, s]) ** 2, axis=1)))
            )
        per_site.append(
            SiteRmse(
                site=name,
                sample_aligned_rmse_m=sample_rmse,
                dtw_aligned_rmse_m=dtw_rmse,
            )
        )
    overall_dtw = float(np.sqrt(np.mean(site_errors**2)))
    overall_sample = None
    if same_length:
        overall_sample = float(np.sqrt(np.mean(np.sum((ref - cand) ** 2, axis=2))))
    return MotionMatchedComparison(
        sites=sites,
        per_site=tuple(per_site),
        overall_sample_rmse_m=overall_sample,
        overall_dtw_rmse_m=overall_dtw,
        alignment=alignment,
        site_error_matrix_m=matrix,
    )


def render_rmse_heatmap(
    comparison: MotionMatchedComparison,
    *,
    title: str | None = None,
) -> Figure:
    """Render the per-site DTW-aligned error heatmap (sites x warped frame).

    Raises:
        ImportError: If matplotlib is not installed.
    """
    import matplotlib.pyplot as plt

    matrix = comparison.site_error_matrix_m
    fig, ax = plt.subplots(figsize=(8, max(2.0, 0.6 * len(comparison.sites) + 1.2)))
    image = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(comparison.sites)), list(comparison.sites))
    ax.set_xlabel("Warped Frame Pair")
    ax.set_ylabel("Site")
    ax.set_title(title or "Per-Site RMSE Heatmap (DTW-Aligned)")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Euclidean Error (m)")
    fig.tight_layout()
    return fig
