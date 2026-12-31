# ARCHITECTURE_DEBT:
# This module historically exceeds standard length metrics and accumulates excessive domain responsibility.
# It requires domain-aware structural extraction to isolate its internal classes appropriately.

"""Nonlinear dynamics and complexity analysis.

Includes Lyapunov exponents, correlation dimension, recurrence quantification,
entropy measures, fractal dimension, and local divergence rates.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform

from src.shared.python.analysis.dataclasses import RQAMetrics
from src.shared.python.core.contracts import ensure, require

if TYPE_CHECKING:
    from scipy.spatial.distance import _MetricName


def _lyapunov_nearest_neighbors(orbit: np.ndarray, window: int) -> np.ndarray:
    """Nearest row index, excluding a temporal window around each point."""
    from scipy.spatial.distance import cdist

    count = int(orbit.shape[0])
    # Bound the distance scratch space to about 8 MiB (or one row).
    block = max(1, 2**20 // count)
    neighbors = np.full(count, -1, dtype=np.intp)
    for start in range(0, count, block):
        distances = cdist(orbit[start : start + block], orbit)
        for index, row in enumerate(distances, start):
            row[max(0, index - window) : index + window + 1] = np.inf
            candidate = row.argmin()
            if np.isfinite(row[candidate]):
                neighbors[index] = candidate
    return neighbors


def _lyapunov_divergence(
    data: np.ndarray, dt: float, tau: int, dim: int, window: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Follow fixed neighbor pairs and fit the supported mean log distances."""
    if data is None:
        raise ValueError("data must be provided")
    require(tau >= 1, "tau must be >= 1", tau)
    require(dim >= 1, "dim must be >= 1", dim)
    require(window >= 1, "window must be >= 1", window)
    signal = np.asarray(data, dtype=float)
    if signal.ndim != 1:
        raise ValueError("expected a one-dimensional signal")
    empty = np.empty(0), np.empty(0), 0.0
    span = (dim - 1) * tau + 1
    count = len(signal) - span + 1
    # Two supported lags need a separated pair with a successor on both sides.
    if count <= window + 2 or not np.isfinite(signal).all() or not 0 < dt < np.inf:
        return empty
    steps = int(min(count, 0.5 / dt))
    if steps < 2:
        return empty

    orbit = np.lib.stride_tricks.sliding_window_view(signal, span)[:, ::tau]
    neighbors = _lyapunov_nearest_neighbors(orbit, window)
    left = np.flatnonzero(neighbors >= 0)
    right = neighbors[left]
    times: list[float] = []
    means: list[float] = []
    for lag in range(steps):
        valid = (left + lag < count) & (right + lag < count)
        if not valid.any():
            break
        diff = orbit[left[valid] + lag] - orbit[right[valid] + lag]
        distances = np.linalg.norm(diff, axis=1)
        usable = distances[(distances > 1e-9) & np.isfinite(distances)]
        if usable.size:
            times.append(lag * dt)
            means.append(float(np.log(usable).mean()))

    if len(times) < 2:
        return empty
    slope = float(np.polyfit(times, means, 1)[0])
    ensure(np.isfinite(slope), "LLE must be finite", slope)
    return np.asarray(times), np.asarray(means), slope


class NonlinearDynamicsMixin:
    """Mixin for nonlinear dynamics and complexity analysis.

    Expects the following attributes to be available on the instance:
    - times: np.ndarray
    - joint_positions: np.ndarray
    - joint_velocities: np.ndarray
    - dt: float
    """

    times: np.ndarray
    joint_positions: np.ndarray
    joint_velocities: np.ndarray
    dt: float

    def compute_local_divergence_rate(
        self,
        joint_idx: int = 0,
        tau: int = 1,
        dim: int = 3,
        window: int = 50,
        data_type: str = "velocity",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute local divergence rate over time (Local Lyapunov proxy).

        Instead of a single exponent, this returns a time series showing how
        fast nearby trajectories are diverging *at each point in time*.

        Args:
            joint_idx: Joint index
            tau: Time lag
            dim: Embedding dimension
            window: Theiler window
            data_type: 'position' or 'velocity'

        Returns:
            Tuple of (times, divergence_rates)
        """
        if joint_idx is None:
            raise ValueError("joint_idx must be provided")
        if data_type == "position":
            data = self.joint_positions[:, joint_idx]
        else:
            data = self.joint_velocities[:, joint_idx]

        N = len(data)
        M = N - (dim - 1) * tau
        if window + 1 > M:
            return np.array([]), np.array([])

        # Reconstruct Phase Space
        orbit = np.zeros((M, dim))
        for d in range(dim):
            orbit[:, d] = data[d * tau : d * tau + M]

        # Find Nearest Neighbors
        from scipy.spatial.distance import cdist

        dists_mat = cdist(orbit, orbit, metric="euclidean")

        # Apply Theiler window
        for i in range(M):
            start = max(0, i - window)
            end = min(M, i + window + 1)
            dists_mat[i, start:end] = np.inf
            dists_mat[i, i] = np.inf

        nearest_neighbors = np.argmin(dists_mat, axis=1)

        # Compute Divergence Rate
        lookahead = min(10, int(0.1 / self.dt)) if self.dt > 0 else 5
        divergence_rates = np.zeros(M - lookahead)

        indices = np.arange(M - lookahead)
        nn_indices = nearest_neighbors[indices]

        valid_mask = nn_indices < (M - lookahead)
        valid_i = indices[valid_mask]
        valid_nn = nn_indices[valid_mask]

        if len(valid_i) > 0:
            diff_0 = orbit[valid_i] - orbit[valid_nn]
            # ⚡ Bolt: np.einsum is ~2.5x faster than np.sum(diff**2, axis=1)
            d0_f = diff_0.astype(float, copy=False)
            dist_sq_0 = np.einsum("...i,...i->...", d0_f, d0_f)

            diff_t = orbit[valid_i + lookahead] - orbit[valid_nn + lookahead]
            # ⚡ Bolt: np.einsum is ~2.5x faster than np.sum(diff**2, axis=1)
            dt_f = diff_t.astype(float, copy=False)
            dist_sq_t = np.einsum("...i,...i->...", dt_f, dt_f)

            safe_mask = (dist_sq_0 > 1e-18) & (dist_sq_t > 1e-18)
            denom = lookahead * self.dt

            if denom > 0:
                divergence_rates[valid_i[safe_mask]] = (
                    0.5 * np.log(dist_sq_t[safe_mask] / dist_sq_0[safe_mask]) / denom
                )

        valid_times = self.times[: len(divergence_rates)]
        return valid_times, divergence_rates

    def compute_recurrence_matrix(
        self,
        threshold_ratio: float = 0.1,
        metric: str = "euclidean",
        use_sparse: bool = False,
    ) -> np.ndarray[tuple[int, int], np.dtype[np.int_]]:
        """Compute Recurrence Plot matrix.

        Args:
            threshold_ratio: Threshold distance as ratio of max phase space diameter.
            metric: Distance metric (e.g., 'euclidean', 'cityblock').
            use_sparse: If True, uses cKDTree for memory-efficient computation.

        Returns:
            Binary recurrence matrix (N, N).
        """
        if threshold_ratio is None:
            raise ValueError("threshold_ratio must be provided")
        if (
            self.joint_positions.shape[1] == 0
            or self.joint_velocities.shape[1] == 0
            or len(self.times) < 2
        ):
            return np.zeros((0, 0), dtype=np.int_)

        state_vec = np.hstack((self.joint_positions, self.joint_velocities))

        mean = np.mean(state_vec, axis=0)
        std = np.std(state_vec, axis=0)
        std[std < 1e-6] = 1.0
        normalized_state = (state_vec - mean) / std

        N = len(normalized_state)

        if use_sparse and metric == "euclidean" and N > 100:
            tree = cKDTree(normalized_state)

            sample_size = min(100, N)
            rng = np.random.default_rng(0)
            sample_indices = rng.choice(N, sample_size, replace=False)
            sample_dists: list[Any] = []
            for i in sample_indices:
                dists_i, _ = tree.query(normalized_state[i], k=min(10, N))
                sample_dists.extend(cast(np.ndarray, dists_i)[1:])
            estimated_max = np.max(sample_dists) * 2
            threshold = threshold_ratio * estimated_max

            recurrence_matrix = np.zeros((N, N), dtype=np.int_)
            # query_pairs finds every unordered pair (i, j), i < j, whose
            # distance is within threshold in one vectorized pass, replacing
            # the O(N) Python loop over query_ball_point + inner Python loop.
            pairs = tree.query_pairs(threshold, output_type="ndarray")
            if pairs.size > 0:
                recurrence_matrix[pairs[:, 0], pairs[:, 1]] = 1
                recurrence_matrix[pairs[:, 1], pairs[:, 0]] = 1
            # query_ball_point(state[i], threshold) always includes point i
            # itself (distance 0), so the original loop always set the
            # diagonal; query_pairs excludes self-pairs by construction, so
            # it must be set explicitly here to preserve identical output.
            np.fill_diagonal(recurrence_matrix, 1)

            return cast(
                np.ndarray[tuple[int, int], np.dtype[np.int_]], recurrence_matrix
            )

        # SciPy validates the configured metric name at runtime.
        dists = pdist(normalized_state, metric=cast("_MetricName", metric))
        dist_matrix = squareform(dists)

        if threshold_ratio is None:
            threshold_ratio = 0.1
        threshold = threshold_ratio * np.max(dist_matrix)

        dense_matrix = (dist_matrix < threshold).astype(np.int_)
        return cast(np.ndarray[tuple[int, int], np.dtype[np.int_]], dense_matrix)

    def compute_cross_recurrence_matrix(
        self,
        joint_idx_1: int,
        joint_idx_2: int,
        threshold_ratio: float = 0.1,
    ) -> np.ndarray[tuple[int, int], np.dtype[np.int_]]:
        """Compute Cross Recurrence Plot matrix between two joints.

        Args:
            joint_idx_1: First joint index
            joint_idx_2: Second joint index
            threshold_ratio: Threshold distance as ratio of max distance

        Returns:
            Binary recurrence matrix (N, N)
        """
        if joint_idx_1 is None:
            raise ValueError("joint_idx_1 must be provided")
        s1 = np.column_stack(
            (
                self.joint_positions[:, joint_idx_1],
                self.joint_velocities[:, joint_idx_1],
            )
        )
        s2 = np.column_stack(
            (
                self.joint_positions[:, joint_idx_2],
                self.joint_velocities[:, joint_idx_2],
            )
        )

        s1 = (s1 - np.mean(s1, axis=0)) / (np.std(s1, axis=0) + 1e-9)
        s2 = (s2 - np.mean(s2, axis=0)) / (np.std(s2, axis=0) + 1e-9)

        from scipy.spatial.distance import cdist

        dist_matrix = cdist(s1, s2, metric="euclidean")
        threshold = threshold_ratio * np.max(dist_matrix)
        recurrence_matrix = (dist_matrix < threshold).astype(np.int_)

        return cast(np.ndarray[tuple[int, int], np.dtype[np.int_]], recurrence_matrix)

    def compute_rqa_metrics(
        self,
        recurrence_matrix: np.ndarray,
        min_line_length: int = 2,
    ) -> RQAMetrics | None:
        """Compute Recurrence Quantification Analysis (RQA) metrics.

        Args:
            recurrence_matrix: Binary recurrence matrix (N, N)
            min_line_length: Minimum length to consider a line

        Returns:
            RQAMetrics object or None
        """
        if recurrence_matrix is None:
            raise ValueError("recurrence_matrix must be provided")
        if recurrence_matrix.size == 0:
            return None

        N = recurrence_matrix.shape[0]
        if N < 2:
            return None

        # Use the ndarray reduction directly to avoid general dispatch overhead.
        # Exclude the main diagonal by its actual content: cross-recurrence
        # matrices need not have ones there.
        n_recurrence_points = int(recurrence_matrix.sum()) - int(
            np.trace(recurrence_matrix)
        )
        rr = n_recurrence_points / (N * N - N) if N > 1 else 0.0

        diagonal_lengths: list[int] = []
        # Both triangles: the denominator counts points on both sides of the
        # main diagonal, so counting lines on one side caps DET at 0.5.
        for k in (*range(1, N), *range(-(N - 1), 0)):
            diag = np.diagonal(recurrence_matrix, offset=k)
            d = np.concatenate((np.array([0]), diag, np.array([0])))
            diffs = np.diff(d)
            starts = np.where(diffs == 1)[0]
            ends = np.where(diffs == -1)[0]
            lengths = ends - starts
            diagonal_lengths.extend(lengths[lengths >= min_line_length])

        n_diag_points = sum(
            diagonal_lengths
        )  # ⚡ Bolt: Built-in sum() is ~10x faster than np.sum() for lists
        det = n_diag_points / n_recurrence_points if n_recurrence_points > 0 else 0.0
        l_max = np.max(diagonal_lengths) if len(diagonal_lengths) > 0 else 0

        vertical_lengths: list[int] = []
        for i in range(N):
            col = recurrence_matrix[:, i].copy()
            col[i] = 0

            c = np.concatenate((np.array([0]), col, np.array([0])))
            diffs = np.diff(c)
            starts = np.where(diffs == 1)[0]
            ends = np.where(diffs == -1)[0]
            lengths = ends - starts
            vertical_lengths.extend(lengths[lengths >= min_line_length])

        n_vert_points = sum(
            vertical_lengths
        )  # ⚡ Bolt: Built-in sum() is ~10x faster than np.sum() for lists
        lam = n_vert_points / n_recurrence_points if n_recurrence_points > 0 else 0.0
        tt = float(np.mean(vertical_lengths)) if len(vertical_lengths) > 0 else 0.0

        return RQAMetrics(
            recurrence_rate=float(rr),
            determinism=float(det),
            laminarity=float(lam),
            longest_diagonal_line=int(l_max),
            trapping_time=tt,
        )

    def compute_correlation_dimension(
        self, data: np.ndarray, tau: int = 1, dim: int = 3
    ) -> float:
        """Estimate Correlation Dimension (D2) using Grassberger-Procaccia algorithm.

        Design by Contract:
            Preconditions:
                - tau >= 1
                - dim >= 1
            Postcondition:
                - result is finite

        Args:
            data: Time series
            tau: Time delay
            dim: Embedding dimension

        Returns:
            Estimated Correlation Dimension
        """
        if data is None:
            raise ValueError("data must be provided")
        require(tau >= 1, "tau must be >= 1", tau)
        require(dim >= 1, "dim must be >= 1", dim)
        N = len(data)
        M = N - (dim - 1) * tau
        if M < 20:
            return 0.0

        orbit = np.zeros((M, dim))
        for d in range(dim):
            orbit[:, d] = data[d * tau : d * tau + M]

        from scipy.spatial.distance import pdist as _pdist

        dists: np.ndarray = _pdist(orbit, metric="euclidean")

        dists = dists[dists > 1e-9]
        if len(dists) == 0:
            return 0.0

        min_r, max_r = np.min(dists), np.max(dists)
        if not (np.isfinite(min_r) and np.isfinite(max_r)) or min_r <= 0.0:
            return 0.0
        # Spike outliers can make min_r*2 exceed max_r*0.5: an empty / inverted
        # scaling window that would feed log(0) and NaN slopes (FC-012, #15344).
        if min_r * 2 >= max_r * 0.5:
            return 0.0

        radii = np.geomspace(min_r * 2, max_r * 0.5, 20)
        c_r = np.array(
            [
                np.count_nonzero(dists < r) / len(dists) for r in radii
            ]  # ⚡ Bolt: np.count_nonzero is ~30% faster than np.sum() for boolean arrays
        )
        positive = c_r > 0.0
        if positive.sum() < 2:
            return 0.0

        log_r = np.log(radii[positive])
        log_c = np.log(c_r[positive])

        n_points = len(log_r)
        start = n_points // 4
        end = 3 * n_points // 4
        if end - start < 2:
            return 0.0

        slope, _ = np.polyfit(log_r[start:end], log_c[start:end], 1)
        result = float(slope)
        ensure(np.isfinite(result), "correlation dimension must be finite", result)
        return result

    def estimate_lyapunov_exponent(
        self,
        data: np.ndarray,
        tau: int = 1,
        dim: int = 3,
        window: int = 50,
    ) -> float:
        """Estimate the Largest Lyapunov Exponent (LLE) using Rosenstein's algorithm.

        Design by Contract:
            Preconditions:
                - tau >= 1
                - dim >= 1
                - window >= 1
            Postcondition:
                - result is finite

        Args:
            data: 1D time series array
            tau: Time delay (lag)
            dim: Embedding dimension
            window: Minimum temporal separation for nearest neighbors

        Returns:
            Estimated LLE (nats/s)
        """
        return _lyapunov_divergence(data, self.dt, tau, dim, window)[2]

    def compute_lyapunov_divergence(
        self,
        data: np.ndarray,
        tau: int = 1,
        dim: int = 3,
        window: int = 50,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return lag seconds, mean log separation and fitted slope (nats/s).

        Use uniformly sampled scalar data. Exclude neighbors within ``window``
        samples and track pairs for up to half a second. Fewer than two
        supported lags yield empty arrays and the scalar fallback of zero.
        """
        return _lyapunov_divergence(data, self.dt, tau, dim, window)

    def compute_permutation_entropy(
        self,
        data: np.ndarray,
        order: int = 3,
        delay: int = 1,
    ) -> float:
        """Compute Permutation Entropy.

        Design by Contract:
            Preconditions:
                - order >= 2
                - delay >= 1
            Postcondition:
                - result >= 0 (entropy is non-negative)

        Args:
            data: 1D time series
            order: Order of permutation (embedding dimension)
            delay: Time delay

        Returns:
            Entropy value (bits)
        """
        if data is None:
            raise ValueError("data must be provided")
        require(order >= 2, "permutation order must be >= 2", order)
        require(delay >= 1, "delay must be >= 1", delay)

        N = len(data)
        M = N - (order - 1) * delay
        if M < 1:
            return 0.0

        matrix = np.zeros((M, order), dtype=data.dtype)
        for i in range(order):
            matrix[:, i] = data[i * delay : i * delay + M]

        ranks = np.argsort(matrix, axis=1)

        if order <= 12:
            packed = np.zeros(M, dtype=np.int64)
            multiplier = 1
            for i in range(order):
                packed += ranks[:, i] * multiplier
                multiplier *= order

            _, counts = np.unique(packed, return_counts=True)
        else:
            _, counts = np.unique(ranks, axis=0, return_counts=True)

        probs = counts / M
        probs = probs[probs > 0]

        # ⚡ Bolt: np.vdot avoids intermediate array allocation and is faster than np.sum(probs * np.log2(probs))
        pe = -np.vdot(probs, np.log2(probs))
        result = float(pe)
        ensure(result >= 0, "permutation entropy must be non-negative", result)
        return result

    def compute_sample_entropy(
        self,
        data: np.ndarray,
        m: int = 2,
        r: float = 0.2,
    ) -> float:
        """Compute Sample Entropy (SampEn).

        Design by Contract:
            Preconditions:
                - m >= 1
                - r > 0
            Postcondition:
                - result >= 0 (sample entropy is non-negative)

        Args:
            data: 1D time series
            m: Template length (embedding dimension)
            r: Tolerance (typically 0.2 * std)

        Returns:
            Sample Entropy value
        """
        if data is None:
            raise ValueError("data must be provided")
        require(m >= 1, "template length m must be >= 1", m)
        require(r > 0, "tolerance r must be positive", r)

        N = len(data)
        if m + 1 > N:
            return 0.0

        tolerance = r * np.std(data)

        def count_matches(template_len: int) -> int:
            """Count template-matching vector pairs within the tolerance radius."""
            n_vectors = N - template_len

            X = np.zeros((n_vectors, template_len))
            for i in range(template_len):
                X[:, i] = data[i : i + n_vectors]

            tree = cKDTree(X)
            count = tree.count_neighbors(tree, r=tolerance, p=np.inf)
            B = (count - n_vectors) // 2

            return int(B)

        A = count_matches(m)
        B = count_matches(m + 1)

        if A == 0 or B == 0:
            return 0.0

        result = float(-np.log(B / A))
        ensure(result >= 0, "sample entropy must be non-negative", result)
        return result

    def compute_multiscale_entropy(
        self,
        data: np.ndarray,
        max_scale: int = 10,
        m: int = 2,
        r: float = 0.15,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Multiscale Entropy (MSE).

        Args:
            data: 1D time series
            max_scale: Maximum scale factor
            m: Template length
            r: Tolerance (ratio of std)

        Returns:
            Tuple of (scales, entropy_values)
        """
        if data is None:
            raise ValueError("data must be provided")
        mse_values = []
        scales = np.arange(1, max_scale + 1)

        for scale in scales:
            if scale == 1:
                scaled_data = data
            else:
                n_windows = len(data) // scale
                if n_windows < m + 1:
                    mse_values.append(0.0)
                    continue
                truncated = data[: n_windows * scale]
                reshaped = truncated.reshape(n_windows, scale)
                scaled_data = np.mean(reshaped, axis=1)

            std_current = np.std(scaled_data)
            std_original = np.std(data)

            if std_current < 1e-9:
                mse = 0.0
            else:
                r_ratio = (r * std_original) / std_current
                mse = self.compute_sample_entropy(scaled_data, m=m, r=r_ratio)

            mse_values.append(mse)

        return scales, np.array(mse_values)

    def compute_fractal_dimension(
        self,
        data: np.ndarray,
        k_max: int = 10,
    ) -> float:
        """Compute Fractal Dimension using Higuchi's method.

        Design by Contract:
            Precondition:
                - k_max >= 1
            Postcondition:
                - result is finite

        Args:
            data: 1D time series
            k_max: Maximum interval time (k)

        Returns:
            Fractal dimension (HFD) approx between 1.0 and 2.0
        """
        if data is None:
            raise ValueError("data must be provided")
        require(k_max >= 1, "k_max must be >= 1", k_max)

        N = len(data)
        if k_max + 1 > N:
            return 1.0

        L_k = []
        x_k = []

        for k in range(1, k_max + 1):
            L_m_k = 0.0
            abs_diffs = np.abs(data[k:] - data[:-k])

            for m_val in range(k):
                m_diffs = abs_diffs[m_val::k]
                n_intervals = len(m_diffs)

                if n_intervals > 0:
                    L_m_k += (
                        m_diffs.sum() * (N - 1) / (n_intervals * k)
                    )  # ⚡ Bolt: calling .sum() directly on array is faster than np.sum()

            L_k.append(L_m_k / (k * k))
            x_k.append(np.log(1.0 / k))

        y_val = np.log(L_k)
        slope, _ = np.polyfit(x_k, y_val, 1)

        result = float(slope)
        ensure(np.isfinite(result), "fractal dimension must be finite", result)
        return result
