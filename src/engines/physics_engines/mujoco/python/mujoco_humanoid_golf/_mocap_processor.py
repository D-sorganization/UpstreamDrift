from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline, interp1d
from scipy.signal import butter, filtfilt


def _derivative(times: np.ndarray, samples: np.ndarray, method: str) -> np.ndarray:
    """Differentiate each channel on the observed clock, before rounding."""
    clock = np.asarray(times)
    if clock.ndim != 1 or clock.size < 2 or clock.dtype.kind not in "iuf":
        raise ValueError("times must be a vector of at least two real numbers")
    clock = clock.astype(np.float64, copy=False)
    if not np.isfinite(clock).all() or not np.all(np.diff(clock) > 0):
        raise ValueError("times must be finite and strictly increasing")
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 2 or len(values) != len(clock):
        raise ValueError("samples must have one row per time")
    if method == "finite_difference":
        return np.gradient(values, clock, axis=0)
    if method == "spline":
        return CubicSpline(clock, values, axis=0)(clock, nu=1)
    raise ValueError(f"Unsupported derivative method: {method!r}")


class MotionCaptureProcessor:
    """Process and filter motion capture data."""

    @staticmethod
    def filter_trajectory(
        times: np.ndarray,
        positions: np.ndarray,
        cutoff_frequency: float = 6.0,
        sampling_rate: float = 120.0,
    ) -> np.ndarray:
        """Apply low-pass Butterworth filter to trajectory.

        Args:
            times: Time array [N]
            positions: Position array [N x 3] or [N x nv]
            cutoff_frequency: Cutoff frequency in Hz
            sampling_rate: Sampling rate in Hz

        Returns:
            Filtered positions [N x 3] or [N x nv]
        """
        # Design filter
        if times is None:
            raise ValueError("times must be provided")
        nyquist = sampling_rate / 2.0
        normalized_cutoff = cutoff_frequency / nyquist
        b, a = butter(4, normalized_cutoff, btype="low")

        return filtfilt(b, a, np.asarray(positions, dtype=np.float64), axis=0)

    @staticmethod
    def compute_velocities(
        times: np.ndarray,
        positions: np.ndarray,
        method: str = "finite_difference",
    ) -> np.ndarray:
        """Compute velocities from position data.

        Args:
            times: Time array [N]
            positions: Position array [N x d]
            method: Method ("finite_difference", "spline")

        Returns:
            Velocities [N x d]
        """
        return _derivative(times, positions, method)

    @staticmethod
    def compute_accelerations(
        times: np.ndarray,
        velocities: np.ndarray,
        method: str = "finite_difference",
    ) -> np.ndarray:
        """Compute accelerations from velocity data.

        Args:
            times: Time array [N]
            velocities: Velocity array [N x d]
            method: Method ("finite_difference", "spline")

        Returns:
            Accelerations [N x d]
        """
        return _derivative(times, velocities, method)

    @staticmethod
    def resample_trajectory(
        times: np.ndarray,
        trajectory: np.ndarray,
        new_times: np.ndarray,
        method: str = "cubic",
    ) -> np.ndarray:
        """Resample trajectory to new time points.

        Args:
            times: Original time array [N]
            trajectory: Original trajectory [N x d]
            new_times: New time points [M]
            method: Interpolation method ("linear", "cubic")

        Returns:
            Resampled trajectory [M x d]
        """
        if times is None:
            raise ValueError("times must be provided")
        resampled = np.zeros((len(new_times), trajectory.shape[1]))

        for i in range(trajectory.shape[1]):
            if method == "cubic":
                spline = CubicSpline(times, trajectory[:, i])
                resampled[:, i] = spline(new_times)
            else:
                interp = interp1d(times, trajectory[:, i], kind=method)
                resampled[:, i] = interp(new_times)

        return resampled

    @staticmethod
    def time_normalize(
        times: np.ndarray,
        trajectory: np.ndarray,
        num_samples: int = 101,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Time-normalize trajectory to 0-100% of motion.

        Useful for comparing motions of different durations.

        Args:
            times: Time array [N]
            trajectory: Trajectory [N x d]
            num_samples: Number of samples in normalized trajectory

        Returns:
            Tuple of (normalized_times [M], normalized_trajectory [M x d])
        """
        # Normalize time to [0, 1]
        if times is None:
            raise ValueError("times must be provided")
        normalized_times = np.linspace(0, 1, num_samples)

        # Time normalize original
        time_fraction = (times - times[0]) / (times[-1] - times[0])

        # Resample
        normalized_trajectory = np.zeros((num_samples, trajectory.shape[1]))
        for i in range(trajectory.shape[1]):
            interp = interp1d(time_fraction, trajectory[:, i], kind="cubic")
            normalized_trajectory[:, i] = interp(normalized_times)

        return normalized_times, normalized_trajectory
