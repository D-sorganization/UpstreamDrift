"""E0 audit of ``club_shaft_chain`` for the showcase golfer (#18278).

Varies EI scale, head mass, damping ratio, link count and the grip-track
acceleration low-pass one at a time on the committed demo swing, checks
centrifugal stiffening, and reproduces the static bench against published
261 cpm shafts. Deflection is reported, never scaled or clamped. Findings,
sources and published figures: docs/research/shaft_chain_e0_audit.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.contracts import ensure, require

REPO_ROOT = Path(__file__).resolve().parents[2]
SHOWCASE_BUNDLE = REPO_ROOT / (
    "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)
SHOWCASE_IMPACT_S = 1.323  # trunk_visuals README: impact at 1.3230 s
MAX_STABILITY = 0.8  # RK4 loses stability near 2.6
AXES = ("none", "ei", "head_mass", "damping", "links", "acceleration_filter")
EI_SCALES = (0.5, 0.75, 1.5, 2.0)
HEAD_MASSES_KG = (0.15, 0.25, 0.30)
DAMPING_RATIOS = (0.0, 0.01, 0.05, 0.10)
LINK_COUNTS = (1, 2, 8)
LOWPASS_CUTOFFS_HZ = (None, 10.0, 40.0)
CENTRIFUGAL_OMEGAS_RAD_S = (0.0, 28.0, 45.0, 50.0)
#: Published figures (mm); citations and caveats in the E0 report.
GEARS_VERTICAL_MM = (29.76, 7.33)  # tour mean, SD: vertical bend at impact
GEARS_HORIZONTAL_MM = (48.41, 13.37)  # tour mean, SD: horizontal bend at impact
MACKENZIE_SIM_LEAD_MM = 62.5  # simulation, regular flex, 45 m/s
MACKENZIE_BENCH_BUTT_MM = 87.0  # measured, 6 in butt clamp, 3.9 lbf
MACKENZIE_BENCH_TIP_MM = (121.0, 129.0)  # measured, 1 in tip clamp, 2 lbf
NEWMAN_MAX_MM = 75.0  # measured maximum during a typical swing
BENCH_STATIONS = 4001  # integration stations over the loaded span


def showcase_profile() -> dict[str, Any]:
    """Shaft profile the showcase golfer uses; registry and chain must agree."""
    from src.shared.python.model_appearance import golfer_model_versions as gmv
    from src.shared.python.motion_matching import club_models as cm
    from src.shared.python.motion_matching import club_shaft_chain as cs

    golfer = gmv.current_golfer_model()
    rec = cs.build_shaft_chain(cm.DRIVER).record
    require(golfer.shaft_model == "chain", "registry shaft must be chain")
    profile = {
        "golfer_model": golfer.version,
        "model": rec["model"],
        "flex": rec["flex"],
        "flex_cpm": float(rec["flex_cpm"]),
        "n_links": int(rec["n_links"]),
        "stiffness_scale": float(rec["stiffness_scale"]),
        "torsion": bool(rec["torsion"]),
        "lumping_rule": str(rec.get("lumping_rule", cs.DEFAULT_LUMPING)),
        "damping_ratio": float(rec["profile"]["damping_ratio"]),
        "profile_status": str(rec["profile_status"]),
    }
    ensure(
        profile["model"] == golfer.shaft_model and profile["flex"] == golfer.shaft_flex,
        "chain differs from the registry",
        profile,
    )
    return profile


def showcase_cases() -> list[tuple[str, str, Any, Any]]:
    """``(label, axis, chain, settings)``: baseline, then one axis per row."""
    from src.shared.python.club_fitting.grip_motion import load_settings
    from src.shared.python.motion_matching import club_models as cm
    from src.shared.python.motion_matching import club_shaft_chain as cs

    cfg, club = load_settings(), cm.DRIVER
    base = cs.build_shaft_chain(club)
    cases = [("baseline", "none", base, cfg)]
    for s in EI_SCALES:
        chain = cs.build_shaft_chain(club, stiffness_scale=s)
        cases.append((f"stiffness_scale={s:g}", "ei", chain, cfg))
    for m in HEAD_MASSES_KG:
        chain = cs.build_shaft_chain(dataclasses.replace(club, head_mass_kg=m))
        cases.append((f"head_mass_kg={m:g}", "head_mass", chain, cfg))
    for z in DAMPING_RATIOS:
        beta = base.damping_beta_s * z / cs.DAMPING_RATIO
        chain = dataclasses.replace(base, damping_beta_s=beta)
        cases.append((f"damping_ratio={z:g}", "damping", chain, cfg))
    for n in LINK_COUNTS:
        cases.append((f"n_links={n}", "links", cs.build_shaft_chain(club, n), cfg))
    for fc in LOWPASS_CUTOFFS_HZ:
        variations = dataclasses.replace(cfg, lowpass_cutoff_hz=fc)
        cases.append(
            (f"lowpass_cutoff_hz={fc}", "acceleration_filter", base, variations)
        )
    return cases


def head_geometry() -> Any:
    """Synthetic driver face frame: centre above the origin, normal along +x."""
    from src.shared.python.club_fitting.grip_driven_shaft import HeadGeometry
    from src.shared.python.motion_matching import club_models as cm

    return HeadGeometry(
        np.array([0.0, 0.0, cm.HEAD_HEIGHT_M]), np.array([1.0, 0.0, 0.0])
    )


def track_from_showcase_bundle(
    bundle_path: Path = SHOWCASE_BUNDLE,
) -> tuple[Any, float]:
    """Grip pose track (club-body frame: origin at head, shaft along -y) of the
    committed showcase swing at 1 ms samples, and its impact time."""
    import mujoco

    from src.engines.physics_engines.mujoco.python import full_body_mjcf as fbm
    from src.shared.python.club_fitting import grip_motion as gm
    from src.shared.python.motion_matching import club_models as cm

    require(bundle_path.is_file(), "showcase bundle not found", str(bundle_path))
    with np.load(bundle_path, allow_pickle=False) as data:
        raw = data["spec"]
        spec_bytes = bytes(raw) if raw.dtype == np.uint8 else str(raw).encode()
        reference_q = np.asarray(data["reference_q"], dtype=float)
        times = np.asarray(data["target_time_s"], dtype=float)
    spec = json.loads(spec_bytes.decode())
    xml, meta = fbm.export_full_body_mjcf(spec_bytes)
    model = mujoco.MjModel.from_xml_string(xml)
    mj = mujoco.MjData(model)
    joint, names = mujoco.mjtObj.mjOBJ_JOINT, spec["coordinate_order"]
    cols = [int(model.jnt_qposadr[mujoco.mj_name2id(model, joint, n)]) for n in names]
    clubhead = next(f for f in spec["frames"] if f["name"] == "Clubhead")
    place = np.asarray(clubhead["placement"])
    site = model.site(meta["frame_sites"]["Clubhead"]).id
    r_grip = gm.grip_point_in_club(cm.DRIVER)
    keep = (times >= 0.650) & (times <= SHOWCASE_IMPACT_S + 1e-9)
    grip, rotation = [], []
    for k in np.flatnonzero(keep):
        q = np.zeros(model.nq)
        q[cols] = reference_q[k]
        mj.qpos[:] = q
        mujoco.mj_kinematics(model, mj)
        rot = mj.site_xmat[site].reshape(3, 3) @ place[:3, :3].T
        rotation.append(rot)
        grip.append(mj.site_xpos[site] + rot @ (r_grip - place[:3, 3]))
    track = gm.ClubPoseTrack(times[keep], np.asarray(grip), np.asarray(rotation))
    ensure(track.times_s[-1] <= SHOWCASE_IMPACT_S + 1e-9, "track runs past impact")
    return track, SHOWCASE_IMPACT_S


def stable_step(
    chain: Any, settings: Any, max_stability: float = MAX_STABILITY
) -> float:
    """Largest RK4 step (s) keeping the step-stability number bounded: 0.98
    ``max_stability / rate`` from the clamped chain linearised at rest."""
    import mujoco

    from src.engines.physics_engines.mujoco.python import shaft_chain_mjcf as scm
    from src.shared.python.motion_matching import club_shaft_chain as cs

    require(0.0 < max_stability < 1.5, "max_stability out of range", max_stability)
    xml = scm.export_clamped_shaft_mjcf(cs.clamped_shaft_document(chain))
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    n = model.nv
    mass = np.zeros((n, n))
    mujoco.mj_fullM(model, mass, data.qM)
    stiff = np.diag([model.jnt_stiffness[int(model.dof_jntid[d])] for d in range(n)])
    damp = np.diag(np.asarray(model.dof_damping)[:n])
    block = [
        [np.zeros((n, n)), np.eye(n)],
        [-np.linalg.solve(mass, stiff), -np.linalg.solve(mass, damp)],
    ]
    rate = float(np.max(np.abs(np.linalg.eigvals(np.block(block)))))
    step = min(float(settings.integration_dt_s), 0.98 * max_stability / rate)
    ensure(math.isfinite(step) and step > 0.0, "invalid stable step", step)
    return step


def run_case(
    track: Any,
    case: tuple[str, str, Any, Any],
    head: Any,
    impact_s: float,
    max_stability: float = MAX_STABILITY,
    max_attempts: int = 8,
) -> dict[str, Any]:
    """Simulate one case on ``track`` with a stable RK4 step; deflections in mm."""
    from src.shared.python.club_fitting import bend_trace as bt
    from src.shared.python.club_fitting import grip_driven_shaft as gds

    label, axis, chain, settings = case
    step = stable_step(chain, settings, max_stability)
    run, stability = None, math.inf
    for _ in range(max_attempts):
        run_cfg = dataclasses.replace(
            settings,
            integration_dt_s=step,
            record_every=max(1, int(round(5e-4 / step))),
        )
        try:
            trial = gds.simulate_grip_driven_shaft(
                track, chain, head, impact_s, run_cfg
            )
        except FloatingPointError:
            step *= 0.5
            continue
        run, stability = trial, float(trial.step_stability_number or 0.0)
        if stability <= max_stability:
            break
        step *= max(0.1, 0.9 * max_stability / stability)
    ensure(run is not None and stability <= max_stability, "no stable RK4 step", label)
    if run is None:
        raise FloatingPointError(f"no stable RK4 step for {label}")
    rel = run.times_s - impact_s
    deflection = np.linalg.norm(run.tip_deflection_m, axis=1)
    lead, droop = bt.bend_trace(run, head, impact_s).at_impact()
    before = rel <= 0.0
    impact_index = int(np.argmin(np.abs(rel)))
    peak_index = int(np.argmax(deflection[before]))
    row: dict[str, Any] = {
        "label": label,
        "axis": axis,
        "at_impact_mm": round(float(deflection[impact_index]) * 1e3, 1),
        "lead_at_impact_mm": round(float(lead), 1),
        "droop_at_impact_mm": round(float(droop), 1),
        "peak_to_impact_mm": round(float(deflection[before][peak_index]) * 1e3, 1),
        "t_peak_s": round(float(rel[before][peak_index]), 3),
        "step_s": step,
        "stability": round(stability, 2),
    }
    ensure(
        row["at_impact_mm"] >= 0.0
        and row["peak_to_impact_mm"] >= row["at_impact_mm"]
        and row["stability"] <= max_stability,
        "invalid audit row",
        row,
    )
    return row


def cantilever_deflection_m(
    load_n: float, span_m: float, ei_from_load: Callable[[np.ndarray], np.ndarray]
) -> float:
    """Deflection (m) at the loaded point of a cantilever under one end load.

    ``ei_from_load(u)`` is the bending stiffness at distance ``u`` from the
    load (``u = 0``) toward the clamp (``u = span_m``); the load-point
    deflection is ``integral(load * u**2 / EI(u) du)`` over the loaded span.
    """
    u = np.linspace(0.0, span_m, BENCH_STATIONS)
    return float(np.trapezoid(load_n * u * u / ei_from_load(u), u))


def _ei_from_load(
    props: Any, ei: np.ndarray, span_m: float, *, starts_at_load: bool
) -> Callable[[np.ndarray], np.ndarray]:
    """Sample ``ei`` at distance ``u`` from the load toward the clamp.

    ``starts_at_load`` is True when the tube starts at the loaded point (the
    tip-clamped bench) and False when it starts at the clamp (the butt-clamped
    bench, so the load sits ``span_m`` along the tube).
    """

    def sample(u: np.ndarray) -> np.ndarray:
        station = u if starts_at_load else span_m - u
        return np.interp(station, props.station_positions, ei)

    return sample


def static_bench_check() -> dict[str, float]:
    """Model against the MacKenzie et al. (2018) Table 1 bench loads (mm, cpm).

    Butt clamp 6 in, 3.9 lbf at 1 in from tip (measured 8.7 cm); tip clamp 1 in,
    2 lbf at 1 in from butt (measured 12.1-12.9 cm); clamped first frequencies.
    """
    from src.shared.python.motion_matching import club_shaft_chain as cs
    from src.shared.python.motion_matching.club_models import DRIVER
    from src.shared.python.physics import flexible_shaft as fs

    modulus = cs.calibrated_modulus_pa(DRIVER)
    out = {"youngs_modulus_gpa": modulus / 1e9}
    lbf, inch = 4.4482216152605, 0.0254
    # (name, load, tube start from butt, load-to-clamp span, tube starts at load)
    benches = (
        ("butt_clamped_mm", 3.9 * lbf, 6 * inch, DRIVER.length_m - 7 * inch, False),
        ("tip_clamped_mm", 2.0 * lbf, inch, DRIVER.length_m - 2 * inch, True),
    )
    for name, load, start, span, starts_at_load in benches:
        props = cs.tube_properties(DRIVER, start, modulus)
        ei = fs.compute_EI_profile(props)
        sampling = _ei_from_load(props, ei, span, starts_at_load=starts_at_load)
        out[name] = 1e3 * cantilever_deflection_m(load, span, sampling)
    for key, props in (
        ("grip_clamped_cpm", cs.span_properties(DRIVER)),
        ("five_inch_cpm", cs.tube_properties(DRIVER, cs.CPM_CLAMP_M, modulus)),
    ):
        out[key] = 60.0 * float(cs.clamped_head_frequencies(props, DRIVER)[0])
    ensure(all(math.isfinite(v) and v > 0.0 for v in out.values()), "bench", out)
    return {k: round(v, 4) for k, v in out.items()}


def centrifugal_frequencies(
    chain: Any = None, omegas: tuple[float, ...] = CENTRIFUGAL_OMEGAS_RAD_S
) -> list[dict[str, float]]:
    """First bending frequencies (Hz, cpm) rotating at ``omegas``: rotating-frame
    tangent stiffness = springs + curvature of the centrifugal potential
    -1/2 Omega^2 I_axis (finite-difference Hessian about the hub)."""
    import mujoco

    from src.shared.python.club_fitting.grip_driven_shaft import chain_model
    from src.shared.python.motion_matching import club_models as cm
    from src.shared.python.motion_matching import club_shaft_chain as cs

    chain = chain or cs.build_shaft_chain(cm.DRIVER)
    require(
        bool(omegas) and all(math.isfinite(w) and w >= 0.0 for w in omegas),
        "omegas must be finite and non-negative",
        omegas,
    )
    model = chain_model(chain, 1e-4)
    data = mujoco.MjData(model)
    n = 2 * chain.n_links
    dofs = np.arange(6, 6 + n)
    joint = mujoco.mjtObj.mjOBJ_JOINT
    names = [mujoco.mj_id2name(model, joint, int(model.dof_jntid[d])) for d in dofs]
    quat = np.zeros(4)
    frame = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    mujoco.mju_mat2Quat(quat, frame.ravel())

    def inertia(qc: np.ndarray) -> float:
        data.qpos[:] = 0.0
        data.qpos[:3], data.qpos[3:7] = (chain.span_m, 0.0, 0.0), quat
        data.qpos[7 : 7 + n], data.qvel[:] = qc, 0.0
        mujoco.mj_kinematics(model, data)
        total = 0.0
        for body in range(2, model.nbody):  # skip world and the fixed root body
            x, y = data.xipos[body][:2]
            axes = data.ximat[body].reshape(3, 3)
            total += float(model.body_mass[body]) * float(x * x + y * y)
            total += float(np.sum(model.body_inertia[body] * axes[2] ** 2))
        return total

    inertia(np.zeros(n))
    mujoco.mj_forward(model, data)
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, mass, data.qM)
    mass_cc = mass[np.ix_(dofs, dofs)]
    springs = np.diag([model.jnt_stiffness[int(model.dof_jntid[d])] for d in dofs])
    h, hessian = 1e-3, np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            values = []
            for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                q = np.zeros(n)
                q[i] += si * h
                q[j] += sj * h
                values.append(inertia(q))
            hessian[i, j] = hessian[j, i] = (
                values[0] - values[1] - values[2] + values[3]
            ) / (4 * h * h)
    rows = []
    for omega in omegas:
        stiffness = springs - 0.5 * omega * omega * hessian
        row: dict[str, float] = {"omega_rad_s": float(omega)}
        for family, token in (("in_plane", "_bend_z_"), ("out_of_plane", "_bend_x_")):
            idx = [i for i, name in enumerate(names) if token in name]
            eig = np.linalg.eigvals(
                np.linalg.solve(mass_cc[np.ix_(idx, idx)], stiffness[np.ix_(idx, idx)])
            )
            frequency = float(np.sqrt(np.min(eig.real)) / (2.0 * math.pi))
            row[f"{family}_hz"] = round(frequency, 3)
            row[f"{family}_cpm"] = round(60.0 * frequency, 1)
        rows.append(row)
    for family in ("in_plane_cpm", "out_of_plane_cpm"):
        series = [r[family] for r in rows]
        ensure(
            all(v > 0.0 for v in series)
            and all(b >= a for a, b in zip(series[:-1], series[1:], strict=True)),
            f"{family} must rise with rotation rate",
            series,
        )
    return rows


def main() -> int:
    """Run the audit and print its JSON (pass an output path as argv[1])."""
    import sys

    track, impact_s = track_from_showcase_bundle()
    head = head_geometry()
    cases = showcase_cases()
    rows = [run_case(track, case, head, impact_s) for case in cases]
    report = {
        "issue": 18278,
        "step": "E0",
        "profile": showcase_profile(),
        "static_bench": static_bench_check(),
        "centrifugal": centrifugal_frequencies(),
        "rows": rows,
    }
    text = json.dumps(report, indent=2) + "\n"
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
