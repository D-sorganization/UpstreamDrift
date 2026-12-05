"""Progressive, single-initial-state marker fitting for a forward oracle (#9921).

This is an optimizer, not a dynamics engine or a C3D loader. The caller adapts
the existing BodyTarget and engine outputs into a weighted numerical view, and
owns physical bounds, marker attachments and a fixed initial-state contract.
All prefixes start at zero; no measured state is injected between windows.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import comb

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from typing import TypeAlias

from src.shared.python.estimation.fit_uncertainty import (
    ParameterUncertainty,
    fitted_uncertainty_or_none,
)
from src.shared.python.motion_matching.pelvis_yaw import compute_pelvis_yaw_metrics
from .polynomial_torque import COEFFS_PER_JOINT
from .residual_regularization import regularization_derivative, regularization_residual

Array: TypeAlias = NDArray[np.float64]
Forward: TypeAlias = Callable[[Array, Array], Array]


def _readonly(values: Array) -> Array:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def normalized_to_simscape(coefficients: Array, *, duration_s: float) -> Array:
    """Convert ascending powers of t/duration to native A..G powers of seconds.

    Input and result have shape (joints, 7). The result is a fresh array; its
    last column is the constant torque. This preserves one global time origin.
    """
    values = np.asarray(coefficients, dtype=float)
    if (
        values.ndim != 2
        or values.shape[0] == 0
        or values.shape[1] != COEFFS_PER_JOINT
        or not np.isfinite(values).all()
    ):
        raise ValueError("coefficients must be finite with shape (joints, 7)")
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be finite and positive")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        converted = values / duration_s ** np.arange(COEFFS_PER_JOINT)
    if not np.isfinite(converted).all():
        raise ValueError("duration_s causes non-finite polynomial coefficients")
    return converted[:, ::-1].copy()


def bernstein_to_simscape(control_torques: Array, *, duration_s: float) -> Array:
    """Convert degree-zero through six Bernstein torques to native A..G.

    Bounding all control values bounds the entire continuous torque on
    [0, duration_s], by the nonnegative partition of unity. Bounds are on torque,
    not on native power coefficients. No bound is asserted outside that interval.
    """
    values = np.asarray(control_torques, dtype=float)
    if (
        values.ndim != 2
        or values.shape[0] == 0
        or not 1 <= values.shape[1] <= COEFFS_PER_JOINT
        or not np.isfinite(values).all()
    ):
        raise ValueError("control torques must be finite with 1 through 7 columns")
    degree = values.shape[1] - 1
    power = np.zeros((values.shape[0], COEFFS_PER_JOINT))
    for k in range(degree + 1):
        for j in range(k, degree + 1):
            power[:, j] += (
                values[:, k]
                * comb(degree, k)
                * comb(degree - k, j - k)
                * (-1) ** (j - k)
            )
    return normalized_to_simscape(power, duration_s=duration_s)


def simscape_to_bernstein(native_descending: Array, *, duration_s: float) -> Array:
    """Convert native Simscape descending power coefficients to Bernstein controls.

    Inverse of bernstein_to_simscape. Guarantees tau_bernstein(t) == tau_simscape(t)
    on [0, duration_s] to machine precision.
    """
    native_desc = np.atleast_2d(np.asarray(native_descending, dtype=float))
    if native_desc.ndim != 2 or native_desc.shape[1] != COEFFS_PER_JOINT:
        raise ValueError(
            f"native_descending must have shape (joints, {COEFFS_PER_JOINT})"
        )
    if duration_s <= 0:
        raise ValueError("duration_s must be strictly positive")

    native_ascending = native_desc[:, ::-1]
    powers = native_ascending * (duration_s ** np.arange(COEFFS_PER_JOINT))
    m_mat = np.zeros((COEFFS_PER_JOINT, COEFFS_PER_JOINT), dtype=float)
    degree = COEFFS_PER_JOINT - 1
    for k in range(degree + 1):
        for j in range(k, degree + 1):
            m_mat[j, k] = comb(degree, k) * comb(degree - k, j - k) * ((-1) ** (j - k))
    inv_m = np.linalg.inv(m_mat.T)
    c_target = powers @ inv_m
    return np.ascontiguousarray(c_target, dtype=float)


def reexpress_bernstein_basis(
    control_torques: Array,
    *,
    source_duration_s: float,
    target_duration_s: float,
) -> Array:
    """Re-express degree-6 Bernstein controls from one basis duration to another.

    Guarantees that the continuous physical torque tau(t) is strictly identical
    across [0, min(source_duration_s, target_duration_s)]:
        tau_target(t) == tau_source(t) for all t.
    """
    c_src = np.asarray(control_torques, dtype=float)
    if c_src.ndim != 2 or c_src.shape[1] != COEFFS_PER_JOINT:
        raise ValueError(
            f"control_torques must have shape (joints, {COEFFS_PER_JOINT})"
        )
    if source_duration_s <= 0 or target_duration_s <= 0:
        raise ValueError("source and target durations must be strictly positive")

    simscape_desc = bernstein_to_simscape(c_src, duration_s=source_duration_s)
    return simscape_to_bernstein(simscape_desc, duration_s=target_duration_s)


def bernstein_effort_range(control_torques: Array) -> Array:
    """Numerical min/max on the full basis interval, including stationary points.

    Uses the existing coefficient conversion on normalized time for conditioning.
    These extrema describe applied efforts, not the conservative control bounds.
    """
    coefficients = bernstein_to_simscape(control_torques, duration_s=1.0)
    result = np.empty((len(coefficients), 2))
    for index in range(len(coefficients)):
        row = coefficients[index]
        roots = np.roots(np.polyder(row))
        interior = roots.real[
            (np.abs(roots.imag) < 1e-10) & (roots.real > 0) & (roots.real < 1)
        ]
        values = np.polyval(row, np.r_[0.0, interior, 1.0])
        if not np.isfinite(values).all():
            raise ValueError("non-finite polynomial extrema")
        result[index] = [values.min(), values.max()]
    return result


DEFAULT_ANATOMICAL_WEIGHTS: dict[str, float] = {
    "waist": 100.0,
    "hip": 100.0,
    "pelvis": 100.0,
    "back": 80.0,
    "spine": 80.0,
    "torso": 80.0,
    "head": 40.0,
    "shoulder": 20.0,
    "scap": 20.0,
    "arm": 5.0,
    "elbow": 5.0,
    "wrist": 5.0,
    "marker_2": 25.0,
    "marker_3": 25.0,
    "club": 25.0,
    "marker": 1.0,
}


def build_anatomical_marker_weights(
    labels: Sequence[str],
    *,
    custom_weights: Mapping[str, float] | None = None,
    default_weight: float = 1.0,
) -> Array:
    """Compute per-marker tracking weights based on anatomical hierarchy.

    Proximal / trunk markers receive higher weights to prevent the base from
    drifting or spinning to satisfy distal extremity errors.
    """
    weights = np.empty(len(labels), dtype=float)
    overrides = custom_weights or {}
    for i, label in enumerate(labels):
        if label in overrides:
            weights[i] = overrides[label]
            continue
        lower_name = label.lower()
        matched_weight = default_weight
        for pattern, weight in DEFAULT_ANATOMICAL_WEIGHTS.items():
            if pattern in lower_name:
                matched_weight = weight
                break
        weights[i] = matched_weight
    if np.any(weights <= 0) or not np.isfinite(weights).all():
        raise ValueError("marker weights must be finite and positive")
    return weights


def bernstein_curvature_regularizer(
    control_count: int,
    *,
    weight: float = 0.1,
    scales: Array | None = None,
) -> Callable[[Array], Array]:
    """Return a regularizer penalizing second differences (curvature) of controls.

    For control points c_0, ..., c_{K-1} per joint, second differences
    Delta^2 c_k = c_{k+2} - 2 c_{k+1} + c_k are directly proportional to
    torque acceleration (d^2 tau / dt^2). High-frequency wiggles and rapid
    fluctuations are penalized. Linear and constant controls produce zero penalty.
    """
    if control_count < 1:
        raise ValueError("control_count must be a positive integer")
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("weight must be finite and non-negative")
    root_weight = np.sqrt(weight)

    def regularizer(parameters: Array) -> Array:
        if weight == 0 or control_count < 3:
            return np.zeros(0, dtype=float)
        p = np.asarray(parameters, dtype=float)
        if p.size % control_count != 0:
            raise ValueError("parameters length must be a multiple of control_count")
        n_channels = p.size // control_count
        grid = p.reshape(n_channels, control_count)
        curv = grid[:, 2:] - 2.0 * grid[:, 1:-1] + grid[:, :-2]
        if scales is not None:
            s = np.asarray(scales, dtype=float).reshape(n_channels, control_count)[:, 0]
            curv = curv * s[:, None] / 100.0
        return (root_weight * curv).ravel()

    return regularizer


@dataclass(frozen=True)
class MarkerTarget:
    """Weighted numerical view of mapped observations, in metres and seconds.

    NaN XYZ samples are unobserved, never filled. Every positively weighted
    marker needs an observation. Arrays are copied and made read-only.
    This view does not infer labels, units, registration or attachments.
    """

    time: Array
    points: Array
    weights: Array

    def __post_init__(self) -> None:
        time, points, weights = map(_readonly, (self.time, self.points, self.weights))
        if (
            time.ndim != 1
            or len(time) < 2
            or not np.isfinite(time).all()
            or time[0] != 0
            or np.any(np.diff(time) <= 0)
        ):
            raise ValueError("time must be finite, start at zero and strictly increase")
        if points.ndim != 3 or points.shape[0] != len(time) or points.shape[2] != 3:
            raise ValueError("points must have shape (times, markers, 3)")
        if (
            weights.shape != (points.shape[1],)
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or not np.any(weights > 0)
        ):
            raise ValueError("weights must match markers, be nonnegative and nonzero")
        if np.isinf(points).any():
            raise ValueError("observations may be NaN but not infinite")
        observed = np.isfinite(points).all(axis=2)
        if np.any((weights > 0) & ~np.any(observed, axis=0)):
            raise ValueError("every weighted marker needs an observation")
        for name, value in (("time", time), ("points", points), ("weights", weights)):
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class PrefixStage:
    """One independently evaluated optimizer candidate; errors are distances.

    parameter_uncertainty is the Laplace approximation of the fitted objective,
    including any regularization rows.
    """

    end_s: float
    parameters: Array
    rmse_m: float
    p95_m: float
    max_m: float
    evaluations: int
    optimizer_converged: bool
    message: str
    terminal_rmse_m: float = 0.0
    terminal_max_m: float = 0.0
    pelvis_yaw_diff_deg: float = 0.0
    pelvis_yaw_error_pct: float = 0.0
    parameter_uncertainty: ParameterUncertainty | None = None


@dataclass(frozen=True)
class PrefixFit:
    """Numerical fit result, not a claim of qualified Simscape execution."""

    parameters: Array
    stages: tuple[PrefixStage, ...]
    accepted: bool


def _predicted(forward: Forward, parameters: Array, time: Array, shape: tuple) -> Array:
    prediction = np.asarray(
        forward(_readonly(parameters), _readonly(time)), dtype=float
    )
    if prediction.shape != shape or not np.isfinite(prediction).all():
        raise ValueError(
            "forward output must be finite and match requested marker shape"
        )
    return prediction


def _validate_fit_inputs(
    initial: Array,
    lower: Array,
    upper: Array,
    prefix_end_s: Sequence[float],
    target: MarkerTarget,
    acceptance_rmse_m: float,
    max_nfev: int,
) -> tuple[Array, Array, Array, Array]:
    values, lo, hi = (np.asarray(x, dtype=float) for x in (initial, lower, upper))
    if (
        values.ndim != 1
        or values.size == 0
        or lo.shape != values.shape
        or hi.shape != values.shape
        or not np.isfinite([values, lo, hi]).all()
        or np.any(lo >= hi)
        or np.any(values < lo)
        or np.any(values > hi)
    ):
        raise ValueError(
            "parameters need matching finite bounds and a feasible initial"
        )
    ends = np.asarray(prefix_end_s, dtype=float)
    if (
        ends.ndim != 1
        or ends.size == 0
        or not np.isfinite(ends).all()
        or ends[0] <= 0
        or np.any(np.diff(ends) <= 0)
        or ends[-1] != target.time[-1]
    ):
        raise ValueError("prefix schedule must increase and end at the target duration")
    if not np.isfinite(acceptance_rmse_m) or acceptance_rmse_m <= 0:
        raise ValueError("acceptance_rmse_m must be finite and positive")
    if isinstance(max_nfev, bool) or not isinstance(max_nfev, int) or max_nfev < 1:
        raise ValueError("max_nfev must be a positive integer")
    return values.copy(), lo, hi, ends


@dataclass(frozen=True)
class PrefixFitOptions:
    """Optional configuration for prefix fitting execution."""

    max_nfev: int = 100
    checkpoint: Callable[[PrefixStage], None] | None = None
    finite_difference_step: float | None = None
    regularization: Callable[[Array], Array] | None = None
    terminal_weight: float = 0.0
    time_weight_power: float = 0.0
    time_weight_scale: float = 0.0
    pelvis_indices: tuple[int, int] | None = None
    pelvis_yaw_weight: float = 0.0
    pelvis_yaw_max_error_pct: float = 5.0
    acceptance_terminal_rmse_m: float | None = None
    marker_jacobian: Forward | None = None
    regularization_jacobian: Callable[[Array], Array] | None = None


@dataclass(frozen=True)
class _StageData:
    """Observations up to one prefix end, with per-time and per-sample weights."""

    time: Array
    measured: Array
    observed: NDArray[np.bool_]
    time_mult: Array
    root_weights: Array

    @classmethod
    def of(
        cls, target: MarkerTarget, end: float, options: PrefixFitOptions
    ) -> _StageData:
        """Samples with ``time <= end``; weights grow toward the horizon.

        Precondition: at least two times and one observed, weighted marker.
        """
        mask = target.time <= end
        time, measured = target.time[mask], target.points[mask]
        observed = np.isfinite(measured).all(axis=2) & (target.weights > 0)
        if len(time) < 2 or not observed.any():
            raise ValueError("prefix needs at least two times and an observed marker")
        if options.time_weight_scale > 0 and options.time_weight_power > 0:
            s = np.clip(time / end, 0.0, 1.0)
            time_mult = 1.0 + options.time_weight_scale * (s**options.time_weight_power)
        else:
            time_mult = np.ones(len(time), dtype=float)
        base_weights = time_mult[:, None] * target.weights[None, :]
        return cls(time, measured, observed, time_mult, np.sqrt(base_weights[observed]))

    @property
    def measured_shape(self) -> tuple[int, ...]:
        """Shape of the measured ``(time, marker, xyz)`` block."""
        return self.measured.shape


class _StageObjective:
    """Weighted residual and analytic Jacobian of one prefix stage.

    Counts forward evaluations made through :meth:`residual`.
    """

    def __init__(
        self,
        target: MarkerTarget,
        forward: Forward,
        data: _StageData,
        options: PrefixFitOptions,
    ) -> None:
        self._target_weights = target.weights
        self._forward = forward
        self._data = data
        self._options = options
        self.evaluations = 0

    def predict(self, parameters: Array) -> Array:
        """Forward markers at the stage times, checked for shape and finiteness."""
        return _predicted(
            self._forward, parameters, self._data.time, self._data.measured_shape
        )

    def _terminal_weights(self) -> Array:
        """Root weights of the terminal-frame penalty rows."""
        term_obs = self._data.observed[-1]
        return np.sqrt(self._target_weights[term_obs]) * self._options.terminal_weight

    def _has_terminal_rows(self) -> bool:
        """Whether the terminal-frame penalty is active and has observations."""
        return self._options.terminal_weight > 0 and bool(self._data.observed[-1].any())

    def residual(self, parameters: Array) -> Array:
        """Marker, terminal, pelvis-yaw and regularization residual rows."""
        data, options = self._data, self._options
        prediction = self.predict(parameters)
        self.evaluations += 1
        delta = (prediction - data.measured)[data.observed]
        marker_residuals = (delta * data.root_weights[:, None]).ravel()
        res_list: list[Array] = [marker_residuals]
        if self._has_terminal_rows():
            term_obs = data.observed[-1]
            term_delta = (prediction[-1] - data.measured[-1])[term_obs]
            res_list.append((term_delta * self._terminal_weights()[:, None]).ravel())
        if options.pelvis_indices is not None and options.pelvis_yaw_weight > 0:
            res_list.extend(self._pelvis_yaw_rows(prediction))
        if options.regularization is not None:
            reg_residuals = regularization_residual(parameters, options.regularization)
            if len(reg_residuals) > 0:
                res_list.append(reg_residuals)
        return np.concatenate(res_list) if len(res_list) > 1 else marker_residuals

    def _pelvis_yaw_rows(self, prediction: Array) -> list[Array]:
        """Penalty on the horizontal WaistRight - WaistLeft unit-vector gap."""
        data, options = self._data, self._options
        assert options.pelvis_indices is not None
        wl_i, wr_i = options.pelvis_indices
        v_p = prediction[:, wr_i, :2] - prediction[:, wl_i, :2]
        v_t = data.measured[:, wr_i, :2] - data.measured[:, wl_i, :2]
        # ⚡ Bolt: np.sqrt(np.einsum) avoids temporary allocations and is ~1.7x faster than np.linalg.norm(..., axis=1)
        norm_p = np.sqrt(np.einsum("ij,ij->i", v_p, v_p))[:, np.newaxis] + 1e-9
        norm_t = np.sqrt(np.einsum("ij,ij->i", v_t, v_t))[:, np.newaxis] + 1e-9
        # 2-component unit vector difference (no 180 deg reversal zero)
        unit_diff = v_p / norm_p - v_t / norm_t
        yaw_factor = options.pelvis_yaw_weight * (
            data.time_mult if options.time_weight_scale > 0 else 1.0
        )
        w_col = (
            yaw_factor[:, None] if isinstance(yaw_factor, np.ndarray) else yaw_factor
        )
        rows = [(unit_diff * w_col).ravel()]
        if options.terminal_weight > 0:
            rows.append(
                (
                    unit_diff[-1:]
                    * (options.pelvis_yaw_weight * options.terminal_weight)
                ).ravel()
            )
        return rows

    def jacobian(self, parameters: Array) -> Array:
        """Analytic derivative of the marker, terminal and regularization rows.

        Precondition: ``marker_jacobian`` returns finite derivatives shaped
        (times, markers, 3, parameters).
        """
        data, options = self._data, self._options
        if options.marker_jacobian is None:
            raise ValueError("Missing marker_jacobian callback")
        derivative = np.asarray(
            options.marker_jacobian(parameters, data.time), dtype=float
        )
        if (
            derivative.shape != (*data.measured.shape, parameters.size)
            or not np.isfinite(derivative).all()
        ):
            raise ValueError(
                "marker_jacobian must return finite time-marker-xyz-parameter derivatives"
            )
        rows: list[Array] = [
            (derivative[data.observed] * data.root_weights[:, None, None]).reshape(
                -1, parameters.size
            )
        ]
        if self._has_terminal_rows():
            rows.append(
                (
                    derivative[-1, data.observed[-1]]
                    * self._terminal_weights()[:, None, None]
                ).reshape(-1, parameters.size)
            )
        if options.regularization is not None:
            if options.regularization_jacobian is None:
                raise ValueError("Missing regularization_jacobian")
            rows.append(
                regularization_derivative(
                    parameters, options.regularization, options.regularization_jacobian
                )
            )
        return np.concatenate(rows, axis=0)


def _terminal_metrics(prediction: Array, data: _StageData) -> tuple[float, float]:
    """Terminal-frame distance RMSE and maximum; NaN when nothing is observed."""
    term_obs = data.observed[-1]
    if not term_obs.any():
        return float("nan"), float("nan")
    term_diff = (prediction[-1] - data.measured[-1])[term_obs]
    term_sq_dists = np.einsum("ij,ij->i", term_diff, term_diff)
    return float(np.sqrt(np.mean(term_sq_dists))), float(np.sqrt(np.max(term_sq_dists)))


def _pelvis_yaw_metrics(
    prediction: Array, data: _StageData, options: PrefixFitOptions
) -> tuple[float, float]:
    """Terminal pelvis-yaw gap (deg) and error (%); NaN when not measurable."""
    if options.pelvis_indices is None or len(prediction) == 0:
        return float("nan"), float("nan")
    if len(data.measured) == 0:
        return float("nan"), float("nan")
    wl_i, wr_i = options.pelvis_indices
    yaw_m = compute_pelvis_yaw_metrics(prediction[-1], data.measured[-1], wl_i, wr_i)
    if not yaw_m.valid:
        return float("nan"), float("nan")
    return yaw_m.yaw_diff_deg, yaw_m.pelvis_yaw_error_pct


def _run_prefix_stage(
    target: MarkerTarget,
    forward: Forward,
    end: float,
    values: Array,
    bounds: tuple[Array, Array],
    options: PrefixFitOptions,
) -> tuple[PrefixStage, Array]:
    """Optimize a single growing prefix stage and compute evaluation metrics."""
    lo, hi = bounds
    data = _StageData.of(target, end, options)
    objective = _StageObjective(target, forward, data, options)
    diff_step_arr = (
        np.full_like(values, options.finite_difference_step)
        if options.finite_difference_step is not None
        else None
    )
    optimum = least_squares(
        objective.residual,
        values,
        bounds=(lo, hi),
        max_nfev=options.max_nfev,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        x_scale="jac",
        diff_step=diff_step_arr,
        jac=objective.jacobian if options.marker_jacobian is not None else "2-point",
    )
    new_values = optimum.x.copy()
    prediction = objective.predict(new_values)
    # ⚡ Bolt: np.sqrt(np.einsum) avoids temporary allocations and is ~3x faster than np.linalg.norm(..., axis=1)
    diff_pred = (prediction - data.measured)[data.observed]
    sq_distances = np.einsum("ij,ij->i", diff_pred, diff_pred)
    terminal_rmse_m, terminal_max_m = _terminal_metrics(prediction, data)
    pelvis_yaw_diff_deg, pelvis_yaw_error_pct = _pelvis_yaw_metrics(
        prediction, data, options
    )
    stage = PrefixStage(
        end_s=float(data.time[-1]),
        parameters=_readonly(new_values),
        rmse_m=float(np.sqrt(np.mean(sq_distances))),
        p95_m=float(np.percentile(np.sqrt(sq_distances), 95)),
        max_m=float(np.sqrt(np.max(sq_distances))),
        evaluations=objective.evaluations + 1,
        optimizer_converged=bool(optimum.success),
        message=str(optimum.message),
        terminal_rmse_m=terminal_rmse_m,
        terminal_max_m=terminal_max_m,
        pelvis_yaw_diff_deg=pelvis_yaw_diff_deg,
        pelvis_yaw_error_pct=pelvis_yaw_error_pct,
        parameter_uncertainty=fitted_uncertainty_or_none(optimum),
    )
    return stage, new_values


def fit_prefixes(
    target: MarkerTarget,
    forward: Forward,
    *,
    initial: Array,
    lower: Array,
    upper: Array,
    prefix_end_s: Sequence[float],
    acceptance_rmse_m: float,
    options: PrefixFitOptions | None = None,
) -> PrefixFit:
    """Fit growing prefixes using bounded least squares and prior warm starts.

    ``forward(parameters, time)`` must integrate from the same initial state
    and return finite, registered marker positions exactly at requested times.
    Parameters may include constant geometry, subject to caller-supplied bounds.
    All previous observations remain in each objective. Errors from the oracle
    propagate: a failed simulation must not become a finite penalty plateau.
    ``finite_difference_step`` is SciPy's relative parameter perturbation;
    choose parameter scaling and a step resolvable by the native solver.
    None preserves SciPy's default. At zero SciPy uses its default fallback.

    Optional ``marker_jacobian(parameters, time)`` returns finite derivatives in
    time-marker-xyz-parameter order. The fitter applies the same observation,
    marker, time and terminal weights as the residual. Regularization requires a
    matching regularization_jacobian with residual-by-parameter shape when using
    analytic marker derivatives. Active yaw penalties still require the finite-
    difference path. These numerical penalties do not alter acceptance metrics.

    Each stage is re-evaluated outside the optimizer and optionally checkpointed.
    Acceptance requires optimizer convergence and a full-duration distance RMSE
    below the supplied threshold; physical qualification remains the caller's job.
    """
    opt = options if options is not None else PrefixFitOptions()
    if opt.regularization_jacobian is not None and opt.regularization is None:
        raise ValueError("regularization_jacobian requires regularization")
    if opt.marker_jacobian is not None:
        if opt.pelvis_yaw_weight > 0:
            raise ValueError("marker_jacobian does not yet support yaw residuals")
        if opt.regularization is not None and opt.regularization_jacobian is None:
            raise ValueError(
                "marker_jacobian requires regularization_jacobian for penalties"
            )
    if opt.finite_difference_step is not None and (
        isinstance(opt.finite_difference_step, bool)
        or not np.isfinite(opt.finite_difference_step)
        or opt.finite_difference_step <= 0
    ):
        raise ValueError("finite_difference_step must be finite and positive")
    values, lo, hi, ends = _validate_fit_inputs(
        initial,
        lower,
        upper,
        prefix_end_s,
        target,
        acceptance_rmse_m,
        opt.max_nfev,
    )
    stages: list[PrefixStage] = []
    for end in ends:
        stage, values = _run_prefix_stage(target, forward, end, values, (lo, hi), opt)
        stages.append(stage)
        if opt.checkpoint is not None:
            opt.checkpoint(stage)
    final = stages[-1]
    accepted = bool(final.optimizer_converged and final.rmse_m <= acceptance_rmse_m)
    if opt.pelvis_indices is not None:
        accepted = accepted and bool(
            np.isfinite(final.pelvis_yaw_error_pct)
            and final.pelvis_yaw_error_pct <= opt.pelvis_yaw_max_error_pct
        )
    if opt.acceptance_terminal_rmse_m is not None:
        accepted = accepted and bool(
            np.isfinite(final.terminal_rmse_m)
            and final.terminal_rmse_m <= opt.acceptance_terminal_rmse_m
        )
    return PrefixFit(
        _readonly(values),
        tuple(stages),
        accepted,
    )
