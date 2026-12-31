"""Reproduce the SPN-14a OS-9 kinematic sensitivity numbers (Refs #12769).

Run from the repository root (the vendor paths stop the root ``shared/``
directory shadowing the vendored package)::

    PYTHONPATH=vendor/ud-tools/src/shared/python:vendor/ud-tools/src \\
      python3 -m scripts.research.spn14a_os9_kinematic_sensitivity

It needs the core project dependencies, matplotlib (imported by
the spine package) and the ``vendor/ud-tools`` submodule, but not OpenSim. It
prints the computed values of the "Thoracolumbar Kinematic Sensitivity on OS-9" paragraph
in ``docs/research/segmental_spine/sections/spn-14a.tex``: 15 runs of the full
530-frame swing (2 shipped laws and 10 perturbed laws on 17 levels, 3 shipped
laws on 6 levels). Kinematics only, ``unqualified``, never acceptance evidence.

``tests/opensim/spine/test_distribution_sensitivity.py`` imports the input
loader and the perturbation from here but solves only 6 extrema frames.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.engines.physics_engines.opensim.python.spine.distribution_sensitivity import (
    DEFAULT_ROBUST_THRESHOLD,
    QuantitySpread,
    kinematic_spreads,
)
from src.engines.physics_engines.opensim.python.spine.golf_input import (
    back_joint_rotation,
)
from src.shared.python.spine.coupling import LinearCouplingLaw, restrict_to_levels
from src.shared.python.spine.coupling_data import coupling_law, load_coupling_laws
from src.shared.python.spine.distribution import distribute_series_detailed
from src.shared.python.spine.levels import SpinalLevel, SpinalRegion

OS9_STO = (
    Path(__file__).resolve().parents[2]
    / "docs/development/opensim_tour_matching/evidence"
    / "os9_address_registration/ik_states_continuous.sto"
)
BRUNO = "bruno2015_regional"
UNIFORM = "uniform_reference"
FUJII = "fujii2007_lumbar"
DELTAS_PP = (-10.0, -5.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 5.0, 10.0)
LEVELS_17 = tuple(SpinalLevel)
LEVELS_6 = tuple(lv for lv in SpinalLevel if lv.ordinal <= SpinalLevel.T12_L1.ordinal)
AXES = ("flexion_extension", "lateral_bending", "axial_rotation")

Run = tuple[np.ndarray, np.ndarray, np.ndarray]  # residuals, ISB angles, phi


def load_os9_targets() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return time [s], (n, 3) lumbar FE/LB/AR [rad] and (n, 3, 3) targets."""
    lines = OS9_STO.read_text(encoding="utf-8").splitlines()
    end_idx = next(i for i, line in enumerate(lines) if line.strip() == "endheader")
    cols = lines[end_idx + 1].split("\t")
    data = np.loadtxt(lines[end_idx + 2 :], delimiter="\t")
    names = ("lumbar_extension", "lumbar_bending", "lumbar_rotation")
    trunk = data[:, [cols.index(f"/jointset/back/{name}/value") for name in names]]
    targets = np.array([back_joint_rotation(*row) for row in trunk])
    return data[:, cols.index("time")], trunk, targets


def _validated_delta_pp(delta_pp: object) -> float:
    """Return ``delta_pp`` as a float under the SPN-14a input contract (#17221).

    Accepts int/float and numpy integer/floating scalars.  Bool is refused
    first (it subclasses int, so ``True`` would otherwise pass as 1.0), as are
    strings, ``None``, Decimal, complex, and arrays/sequences (no coercion or
    squeeze).  Non-finite values are refused here, at the helper boundary,
    rather than deep inside ``LinearCouplingLaw`` matrix validation.
    """
    if isinstance(delta_pp, (bool, np.bool_)):
        raise TypeError(
            f"delta_pp must be a real number (int/float), not bool: {delta_pp!r}"
        )
    if not isinstance(delta_pp, (int, float, np.integer, np.floating)):
        raise TypeError(
            "delta_pp must be a real number (int/float or numpy scalar), "
            f"got {type(delta_pp).__name__}: {delta_pp!r}"
        )
    try:
        value = float(delta_pp)
    except OverflowError:
        raise ValueError(
            f"delta_pp must be finite, got a value that overflows float: {delta_pp!r}"
        ) from None
    if not math.isfinite(value):
        raise ValueError(f"delta_pp must be finite, got {value!r}")
    return value


def perturbed_bruno_law(delta_pp: float) -> LinearCouplingLaw:
    """Shift bruno2015_regional lumbar share by delta_pp on all three axes.

    Contract (#17221): ``delta_pp`` is a finite int/float (or numpy scalar),
    never bool/str/sequence, and every resulting regional share must lie in
    [0, 100].  With bruno2015 lumbar shares FE 51 / LB 27 / AR 17 the
    admissible interval (inclusive) is derived from those shares, not
    hardcoded: lumbar = base + delta_pp, thoracic = 100 - lumbar.
    """
    value = _validated_delta_pp(delta_pp)
    entry = load_coupling_laws()[BRUNO]
    splits = entry["distribution"]["regional_percent"]
    for ax in AXES:
        lumbar_share = float(splits[ax]["lumbar"]) + value
        thoracic_share = 100.0 - float(splits[ax]["lumbar"]) - value
        if not (0.0 <= lumbar_share <= 100.0 and 0.0 <= thoracic_share <= 100.0):
            raise ValueError(
                f"delta_pp={value!r} pushes the {ax} regional share outside "
                f"[0, 100] (lumbar {lumbar_share!r}, thoracic "
                f"{thoracic_share!r} percentage points)"
            )
    delta_pp = value
    n_lum = sum(1 for lv in SpinalLevel if lv.region is SpinalRegion.LUMBAR)
    n_tho = sum(1 for lv in SpinalLevel if lv.region is SpinalRegion.THORACIC)
    mats = {}
    for lv in SpinalLevel:
        is_lum = lv.region is SpinalRegion.LUMBAR
        denom = n_lum if is_lum else n_tho
        gains = [
            (
                (splits[ax]["lumbar"] + delta_pp)
                if is_lum
                else (100.0 - splits[ax]["lumbar"] - delta_pp)
            )
            / 100.0
            / denom
            for ax in AXES
        ]
        mats[lv] = np.diag(gains)
    return LinearCouplingLaw(
        law_id=f"bruno_delta_{delta_pp:+.0f}pp",
        version="1",
        matrices=mats,
        independent=AXES,
        citation="Perturbation around bruno2015_regional for SPN-14a regression test",
    )


def series_angles(series) -> np.ndarray:
    """Return the (n, levels, 3) per-level ISB angles [rad] of a series."""
    return np.asarray(
        [[item.isb_angles() for item in pose.transforms] for pose in series.poses],
        dtype=float,
    )


def solve(spec: tuple[str, float | None, int]) -> Run:
    """Solve all 530 frames for one (law id, delta_pp or None, level count)."""
    law_id, delta_pp, n_levels = spec
    law = coupling_law(law_id) if delta_pp is None else perturbed_bruno_law(delta_pp)
    if n_levels == len(LEVELS_6):
        law = restrict_to_levels(law, LEVELS_6)
    time_s, _, targets = load_os9_targets()
    result = distribute_series_detailed(targets, time_s, law)
    if not all(r.converged for r in result.results):
        raise RuntimeError(f"{spec}: a frame did not converge")
    phi = np.array([r.phi for r in result.results])
    return result.residual_rad, series_angles(result.series), phi


def _n_robust(spreads: Sequence[QuantitySpread]) -> str:
    n = sum(item.classification == "robust" for item in spreads)
    return f"{n}/{len(spreads)}"


def _spreads(
    levels: Sequence[SpinalLevel], runs: Mapping[str, Run]
) -> tuple[QuantitySpread, ...]:
    angles = {name: run[1] for name, run in runs.items()}
    return kinematic_spreads(levels, angles, DEFAULT_ROBUST_THRESHOLD)


def _by_region(spreads: Sequence[QuantitySpread]) -> list[QuantitySpread]:
    """Pick L5-S1 then T12-L1 FE/LB/AR as the lumbar and thoracic values.

    The regional and uniform laws give every level of a region the same share;
    for the per-level Fujii law these are the values of the two named levels.
    """
    keyed = {(item.level, item.quantity): item for item in spreads}
    return [keyed[(level, ax)] for level in ("L5_S1", "T12_L1") for ax in AXES]


def _print_comparison(
    title: str, levels: Sequence[SpinalLevel], runs: Mapping[str, Run]
) -> None:
    spreads = _spreads(levels, runs)
    print(f"\n{title}: robust {_n_robust(spreads)}")
    for name, (residual, _, _) in runs.items():
        rms = np.sqrt(np.mean(residual**2))
        print(f"  {name}: residual max {residual.max():.4g} RMS {rms:.4g} rad")
    for item in _by_region(spreads):
        peaks = " ".join(f"{value:+.5f}" for _, value in item.values)
        print(
            f"  {item.level} {item.quantity}: r={item.relative_spread:.4f} "
            f"{item.classification}, peaks {peaks} rad, "
            f"RMS {item.max_pairwise_rms:.5f} rad"
        )


def _print_sweep_row(label: str, base: Run, other: Run) -> None:
    spreads = _spreads(LEVELS_17, {"base": base, "other": other})
    fe_l, lb_l, ar_l, fe_t, lb_t, ar_t = (
        f"{item.relative_spread:.4f}" for item in _by_region(spreads)
    )
    rms = max(item.max_pairwise_rms or 0.0 for item in spreads)
    print(
        f"{label:<16} {other[0].max():.2e} {_n_robust(spreads):>5} "
        f"{fe_l} {fe_t} {lb_l} {lb_t} {ar_l} {ar_t} {rms:.5f}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the 15 solves and print the reported values to stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, help="worker processes")
    jobs = parser.parse_args(argv).jobs

    shipped = [(BRUNO, None, 17), (UNIFORM, None, 17)]
    shipped += [(law_id, None, 6) for law_id in (BRUNO, UNIFORM, FUJII)]
    specs = shipped + [(BRUNO, delta, 17) for delta in DELTAS_PP]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        runs = dict(zip(specs, pool.map(solve, specs), strict=True))

    time_s, trunk, _ = load_os9_targets()
    digest = hashlib.sha256(OS9_STO.read_bytes()).hexdigest()
    print(f"input {OS9_STO.name} sha256 {digest[:8]}")
    print(f"{len(time_s)} frames, {time_s[-1]:.3f} s, {len(runs)} runs")
    print(f"{len(runs) * len(time_s)} solves, all converged")
    for axis, low, high in zip(
        AXES, np.degrees(trunk.min(0)), np.degrees(trunk.max(0)), strict=True
    ):
        print(f"  trunk {axis}: {low:+.2f} to {high:+.2f} deg")

    bruno, uniform = runs[shipped[0]], runs[shipped[1]]
    pair_17 = {BRUNO: bruno, UNIFORM: uniform}
    _print_comparison("Shipped 17-level comparison", LEVELS_17, pair_17)
    shift = np.abs(bruno[2] - uniform[2])
    for i, axis in enumerate(AXES):
        rms = np.sqrt(np.mean(shift[:, i] ** 2))
        print(f"  phi shift {axis}: max {shift[:, i].max():.5f} RMS {rms:.5f} rad")

    six = {law_id: runs[(law_id, None, 6)] for law_id in (BRUNO, UNIFORM, FUJII)}
    pair_6 = {law_id: six[law_id] for law_id in (BRUNO, UNIFORM)}
    _print_comparison("Shipped 6-level check", LEVELS_6, pair_6)
    _print_comparison("6-level check with Fujii", LEVELS_6, six)

    print("\nSweep (perturbation, max res, robust, r: L_FE T_FE L_LB T_LB L_AR T_AR,")
    print("max RMS [rad])")
    _print_sweep_row("Uniform vs Bruno", bruno, uniform)
    for delta in DELTAS_PP:
        _print_sweep_row(f"{delta:+.0f} pp", bruno, runs[(BRUNO, delta, 17)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
