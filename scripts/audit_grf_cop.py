"""Reproduce the driver example or audit a synchronized dual-plate recording."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.shared.python.force_plates import FOOT_LABELS
from src.shared.python.force_plates.swing_audit import audit_swing

_DRIVER = Path(
    "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)


def _driver(path: Path) -> None:
    """Evaluate virtual plates on recorded states and model on target kinematics."""
    from src.shared.python.biomechanics.ground_reaction_wrenches import (
        ground_reaction_breakdown,
    )
    from src.shared.python.force_overlay.bundle_provider import (
        contact_sample_wrenches,
        sphere_bodies,
    )
    from src.shared.python.motion_matching.same_input import InputBundle, VectorPlant

    b = InputBundle.load(_DRIVER)
    if b.target_q is None or b.target_time_s is None:
        raise ValueError("Driver requires timestamped target kinematics")
    spec = json.loads(b.spec_bytes)
    plant = VectorPlant(b.reference_engine, b.spec_bytes)
    bodies = sphere_bodies(spec)
    origin = np.array([0, 0, spec["contact"]["ground"]["height_m"]])
    times = np.arange(b.steps + 1) * b.dt_s
    if b.target_q.shape != b.reference_q.shape or not np.allclose(
        np.diff(b.target_time_s), b.dt_s, rtol=1e-6, atol=0
    ):
        raise ValueError("Target and reference clocks differ")

    def _wrenches(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        result = np.empty((times.size, 2, 6))
        for i, (pose, rate) in enumerate(zip(q, v, strict=True)):
            samples = plant.contact_samples(pose, rate)
            contacts = contact_sample_wrenches(
                samples, bodies, source=b.reference_engine
            )
            feet = ground_reaction_breakdown(contacts, origin).per_foot
            for j, foot in enumerate(FOOT_LABELS):
                r = feet[foot]
                result[i, j, :3] = r.force_n
                result[i, j, 3:] = r.moment_about_origin_nm - np.cross(
                    origin, r.force_n
                )
        return result

    np.savez(
        path,
        time_s=times,
        body_weight_n=-spec["gravity_m_s2"][2] * spec["subject"]["mass_kg"],
        plate=_wrenches(b.reference_q, b.reference_v),
        model=_wrenches(b.target_q, np.gradient(b.target_q, b.dt_s, axis=0)),
    )


def _report(data: pd.DataFrame, out: Path, source: str, stride: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sample = data.groupby("foot").cumcount() % stride == 0
    data[sample].to_csv(
        out / "audit.csv", index=False, float_format="%.8g", lineterminator="\n"
    )
    lines = [
        "# Vertical GRF and CoP Audit",
        "",
        source,
        "",
        f"[CSV](audit.csv) at stride {stride}. Statistics use every frame.",
        "Residuals are model minus plate. Blank CoP means no valid contact.",
        "Raw columns precede stance-filtered values (dual-pass Butterworth, 18 Hz target).",
        "Each foot uses its own contact intervals. Totals sum wrenches before division.",
        "",
        "| Support | Frames | Paired CoP | Fz RMS Error (N) | Planar CoP RMS Error (mm) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for foot, rows in data.groupby("foot", sort=False):
        distance = np.hypot(rows.residual_x_m, rows.residual_y_m).dropna()
        rms = np.sqrt((rows.residual_fz_n**2).mean())
        error = (
            f"{1000 * np.sqrt((distance**2).mean()):.3f}"
            if len(distance)
            else "unavailable"
        )
        lines.append(
            f"| {foot} | {len(rows)} | {len(distance)} | {rms:.3f} | {error} |"
        )
    (out / "README.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.bundle:
        _report(
            audit_swing(args.bundle),
            args.output or Path("grf_audit"),
            f"Input recording `{args.bundle.name}`.",
            1,
        )
        return
    with TemporaryDirectory() as temp:
        path = Path(temp) / "driver.npz"
        _driver(path)
        _report(
            audit_swing(path),
            args.output or Path("docs/research/grf_cop_audit"),
            f"**Virtual plates only.** `{_DRIVER.name}` records simulated driver states. "
            "The same contact law evaluates the feedback reference (plate) and "
            "target poses with finite-difference rates (model). No hardware validation.\n\n"
            "Run `python -m scripts.audit_grf_cop` with MuJoCo from the repository root. "
            "See [input and methods](methods.md) for paired recordings.",
            150,
        )


if __name__ == "__main__":
    _main()
