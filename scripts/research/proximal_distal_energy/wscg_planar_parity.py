"""Quantitative parity audit for the planar MuJoCo WSCG port (Issue #16721).

Compares the planar MuJoCo BASE/ZTCF/ZVCF/DELTA tables with the archived
MATLAB/Simscape tables on declared invariants; series ratios are recorded
honestly, not forced to 1: the port is a generic torque-program surrogate,
not a Simscape fit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from scripts.research.proximal_distal_energy import wscg_planar_mujoco as port
from scripts.research.proximal_distal_energy.run_two_hand_wscg_analysis import RAW_DIR
from scripts.research.proximal_distal_energy.verify_wscg_export_parity import (
    load_export,
)
from src.shared.python.contracts import ensure, require

SCHEMA_VERSION = "wscg-planar-parity-v1"
CASE_NAMES = ("base", "ztcf", "delta")
HANDS = ("lead", "trail")
REFERENCE_COUPLE_COLUMN = "equivalent_midpoint_couple_local_source_z_nm"
PORT_COUPLE_COLUMN = "equivalent_midpoint_couple_y_nm"
DELTA_BOOKKEEPING_TOLERANCE = 1e-9
WORK_ADDITIVITY_TOLERANCE_J = 1e-9
KINEMATIC_PLANARITY_TOLERANCE_M = 1e-12
FORCE_PLANARITY_RATIO_TOLERANCE = 5e-3
PORT_FORCE_PLANARITY_TOLERANCE = 1e-12
REFERENCE_SOURCE = (
    "docs/research/proximal_distal_energy_transfer/data/wscg_two_hand_raw"
)
_VECTORS = (
    ("lead_position", "m"),
    ("trail_position", "m"),
    ("lead_force_global", "n"),
    ("trail_force_global", "n"),
    ("resultant_force_global_source", "n"),
)


def load_reference_cases(directory: Path = RAW_DIR) -> dict[str, dict[str, np.ndarray]]:
    """Load base/ztcf/delta reference CSVs under a strict table contract."""
    cases: dict[str, dict[str, np.ndarray]] = {}
    headers: dict[str, tuple[str, ...]] = {}
    for name in CASE_NAMES:
        names, values = load_export(directory / f"{name}.csv")
        require(len(set(names)) == len(names), f"{name}: duplicate columns")
        required = {"time_s", "lead_linear_power_w", "trail_linear_power_w"}
        require(required <= set(names), f"{name}: missing scalar columns")
        for stem, unit in _VECTORS:
            require(
                {f"{stem}_{axis}_{unit}" for axis in "xyz"} <= set(names),
                f"{name}: missing {stem}",
            )
        require(values.shape[0] >= 2 and bool(np.all(np.isfinite(values))), name)
        case = {column: values[:, index] for index, column in enumerate(names)}
        require(bool(np.all(np.diff(case["time_s"]) > 0.0)), f"{name}: time")
        headers[name], cases[name] = names, case
    require(headers["base"] == headers["ztcf"] == headers["delta"], "headers differ")
    return cases


def _vector(case: dict[str, np.ndarray], stem: str, unit: str) -> np.ndarray:
    columns = [f"{stem}_{axis}_{unit}" for axis in "xyz"]
    require(all(column in case for column in columns), f"missing columns for {stem}")
    vector = np.column_stack([case[column] for column in columns])
    require(bool(np.all(np.isfinite(vector))), f"{stem} must be finite")
    return vector


def _plane_fit(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Best-fit plane normal and largest out-of-plane distance in metres."""
    require(points.ndim == 2 and points.shape[1] == 3, "points must be (N, 3)")
    require(points.shape[0] >= 3, "plane fit needs at least three points")
    centered = points - points.mean(axis=0)
    _, _, right = np.linalg.svd(centered, full_matrices=False)
    normal = right[-1] / np.linalg.norm(right[-1])
    return normal, float(np.max(np.abs(centered @ normal)))


def _case_metrics(
    case: dict[str, np.ndarray], couple_column: str, plane_normal: np.ndarray
) -> dict[str, float | int]:
    """Declared unit-explicit invariants for one BASE/ZTCF/DELTA table."""
    require(couple_column in case, f"missing couple column {couple_column!r}")
    time = np.asarray(case["time_s"], dtype=float)
    lead_position, trail_position = (
        _vector(case, f"{hand}_position", "m") for hand in HANDS
    )
    lead_force, trail_force = (
        _vector(case, f"{hand}_force_global", "n") for hand in HANDS
    )
    resultant = _vector(case, "resultant_force_global_source", "n")
    couple = np.asarray(case[couple_column], dtype=float)
    require(couple.shape == time.shape and bool(np.all(np.isfinite(couple))), "couple")
    points = np.vstack((lead_position, trail_position))
    # Delta has coincident pointwise kinematics, so its positions are degenerate.
    planarity = _plane_fit(points)[1] if np.ptp(points, axis=0).max() > 1e-12 else 0.0
    normal = np.asarray(plane_normal, dtype=float)
    require(normal.shape == (3,) and np.linalg.norm(normal) > 0.0, "plane normal")
    normal = normal / np.linalg.norm(normal)
    forces = np.vstack((lead_force, trail_force))
    lead_magnitude = np.linalg.norm(lead_force, axis=1)
    trail_magnitude = np.linalg.norm(trail_force, axis=1)
    separation = np.linalg.norm(lead_position - trail_position, axis=1)
    cancellation = np.linalg.norm(resultant, axis=1) / np.maximum(
        lead_magnitude + trail_magnitude, np.finfo(float).eps
    )
    return {
        "samples": int(time.size),
        "lead_peak_force_n": float(np.max(lead_magnitude)),
        "trail_peak_force_n": float(np.max(trail_magnitude)),
        "grip_separation_mean_m": float(np.mean(separation)),
        "grip_separation_range_m": float(np.ptp(separation)),
        "kinematic_planarity_max_m": planarity,
        "force_planarity_ratio": float(
            np.max(np.abs(forces @ normal)) / np.max(np.linalg.norm(forces, axis=1))
        ),
        "resultant_cancellation_median": float(np.median(cancellation)),
        "couple_peak_nm": float(np.max(np.abs(couple))),
        "work_lead_j": float(np.trapezoid(case["lead_linear_power_w"], time)),
        "work_trail_j": float(np.trapezoid(case["trail_linear_power_w"], time)),
    }


def _bookkeeping(
    cases: dict[str, dict[str, np.ndarray]], metrics: dict[str, dict[str, Any]]
) -> tuple[float, float]:
    base, ztcf, delta = (cases[name] for name in CASE_NAMES)
    shared = sorted((set(base) & set(ztcf) & set(delta)) - {"time_s"})
    require(bool(shared), "cases share no numeric columns")
    delta_residual = float(
        max(np.max(np.abs(base[key] - ztcf[key] - delta[key])) for key in shared)
    )
    work_residual = float(
        max(
            abs(
                metrics["base"][f"work_{hand}_j"]
                - metrics["ztcf"][f"work_{hand}_j"]
                - metrics["delta"][f"work_{hand}_j"]
            )
            for hand in HANDS
        )
    )
    return delta_residual, work_residual


def _port_force_additivity(cases: dict[str, dict[str, np.ndarray]]) -> dict[str, float]:
    require("zvcf" in cases, "port cases must include zvcf")
    forces = {
        name: [_vector(cases[name], f"{hand}_force_global", "n") for hand in HANDS]
        for name in ("base", "ztcf", "zvcf")
    }
    residuals = [
        float(np.max(np.linalg.norm(base - ztcf - zvcf, axis=1)))
        for base, ztcf, zvcf in zip(
            forces["base"], forces["ztcf"], forces["zvcf"], strict=True
        )
    ]
    peak = max(float(np.max(np.linalg.norm(force, axis=1))) for force in forces["base"])
    return {
        "max_residual_n": float(max(residuals)),
        "fraction_of_base_peak": float(max(residuals) / peak),
    }


def _metrics(
    cases: dict[str, dict[str, np.ndarray]], couple_column: str, plane_normal: Any
) -> dict[str, dict[str, float | int]]:
    return {
        name: _case_metrics(cases[name], couple_column, np.asarray(plane_normal))
        for name in CASE_NAMES
    }


def _ratio(port_value: float, reference_value: float) -> float:
    require(reference_value != 0.0, "reference denominator must be nonzero")
    return float(port_value / reference_value)


def _ratios(
    reference: dict[str, Any], port_cases: dict[str, Any], key: str
) -> dict[str, float]:
    return {
        name: _ratio(port_cases[name][key], reference[name][key]) for name in CASE_NAMES
    }


def _all_finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_all_finite(item) for item in value.values())
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(np.isfinite(value))
    return True


def _validate(report: dict[str, Any]) -> None:
    cases, comparisons = report["cases"], report["comparisons"]
    checks = [
        all(
            cases[s][n]["kinematic_planarity_max_m"] <= KINEMATIC_PLANARITY_TOLERANCE_M
            for s in cases
            for n in CASE_NAMES
        ),
        all(
            cases["reference"][n]["force_planarity_ratio"]
            <= FORCE_PLANARITY_RATIO_TOLERANCE
            and cases["mujoco_planar"][n]["force_planarity_ratio"]
            <= PORT_FORCE_PLANARITY_TOLERANCE
            for n in CASE_NAMES
        ),
        all(
            comparisons["delta_bookkeeping_max_residual"][s]
            <= DELTA_BOOKKEEPING_TOLERANCE
            and comparisons["work_additivity_max_residual_j"][s]
            <= WORK_ADDITIVITY_TOLERANCE_J
            for s in cases
        ),
    ]
    ensure(
        _all_finite(report) and all(checks),
        "parity report broke a declared planarity or bookkeeping invariant",
    )


def compare(model: Any = None) -> dict[str, Any]:
    """Return the quantitative parity report between MuJoCo and the archive."""
    reference_cases, port_cases = load_reference_cases(), port.run_cases(model)
    require(set(CASE_NAMES) <= set(port_cases), "port must emit base, ztcf and delta")
    reference_normal, _ = _plane_fit(
        np.vstack(
            [
                _vector(reference_cases["base"], f"{hand}_position", "m")
                for hand in HANDS
            ]
        )
    )
    reference = _metrics(reference_cases, REFERENCE_COUPLE_COLUMN, reference_normal)
    mujoco_planar = _metrics(port_cases, PORT_COUPLE_COLUMN, port.PLANE_NORMAL)
    reference_delta, reference_work = _bookkeeping(reference_cases, reference)
    port_delta, port_work = _bookkeeping(port_cases, mujoco_planar)
    comparisons: dict[str, Any] = {
        "grip_separation_ratio": _ratio(
            mujoco_planar["base"]["grip_separation_mean_m"],
            reference["base"]["grip_separation_mean_m"],
        ),
        "lead_peak_force_ratio": _ratios(reference, mujoco_planar, "lead_peak_force_n"),
        "trail_peak_force_ratio": _ratios(
            reference, mujoco_planar, "trail_peak_force_n"
        ),
        "couple_peak_ratio": _ratios(reference, mujoco_planar, "couple_peak_nm"),
        "delta_bookkeeping_max_residual": {
            "reference": reference_delta,
            "mujoco_planar": port_delta,
        },
        "work_additivity_max_residual_j": {
            "reference": reference_work,
            "mujoco_planar": port_work,
        },
        "force_additivity_mujoco_planar": _port_force_additivity(port_cases),
    }
    for hand in HANDS:
        key = f"{hand}_peak_force_n"
        comparisons[f"ztcf_force_share_{hand}"] = {
            "reference": _ratio(reference["ztcf"][key], reference["base"][key]),
            "mujoco_planar": _ratio(
                mujoco_planar["ztcf"][key], mujoco_planar["base"][key]
            ),
        }
    report = {
        "schema_version": SCHEMA_VERSION,
        "reference": {
            "source": REFERENCE_SOURCE,
            "couple_column": REFERENCE_COUPLE_COLUMN,
        },
        "mujoco_planar": {
            "couple_column": PORT_COUPLE_COLUMN,
            "plane_normal": [float(value) for value in port.PLANE_NORMAL],
        },
        "cases": {"reference": reference, "mujoco_planar": mujoco_planar},
        "comparisons": comparisons,
    }
    _validate(report)
    return report
