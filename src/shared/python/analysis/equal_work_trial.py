"""Run 3 equal-work trial on the coupled-trunk golfer (UpstreamDrift#16737).

Panel ``th_2bfb9bb4448c``. Real MuJoCo only: torques enter through
``qfrc_applied`` and actuator work is integrated from applied torque times
joint velocity (trapezoid over each step). Nothing is estimated analytically.

The golfer is the ``full-body-v2`` anthropometric driver spec with the
Bruno-2015 lumbar:thoracic coupling enabled (or disabled for the comparator),
exported by ``export_full_body_mjcf``. Each run starts at rest from the
feasible state nearest ``qpos0`` (:func:`settle`), so the measured club KE is
attributable to the drive rather than to the release of an infeasible start.
:func:`settle` fails closed when that nearest state moves any joint by more
than ``SETTLE_MAX_DISPLACEMENT``: a large projection would put the trial on a
different (possibly unreachable) posture. ``main`` then records the blocking
displacement instead of reporting a sweep.
Gravity is off and translation, hip, neck and leg dofs are locked with a very
large armature (injecting no energy), so the trial isolates the upper-body
transfer chain. ``main`` records these limitations in its results file.

Usage: ``python -m src.shared.python.analysis.equal_work_trial <out_dir>``.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "InfeasibleStartError",
    "build_golfer",
    "club_bodies",
    "closure_residual",
    "displacement_by_joint",
    "dof_index",
    "eps_dt",
    "noise_floor",
    "project_to_equality_manifold",
    "pulse",
    "settle",
    "settled_runner",
    "simulate",
    "solve_scale",
    "split_work",
]

ROOT = Path(__file__).resolve().parents[4]
SPEC = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
LOCK_PREFIXES = ("TranslationInput", "HipInput", "NeckInput")
LOCK_SUFFIXES = ("_r", "_l")
LOCK_ARMATURE = 1.0e4
SETTLE_ITERS = 500
SETTLE_TOL = 1.0e-12
SETTLE_STEP_LIMIT = 0.1
#: Largest per-coordinate move (rad or m) allowed between ``qpos0`` and the
#: settled start: 5 deg. Larger means the exported constraints are infeasible.
SETTLE_MAX_DISPLACEMENT = float(np.deg2rad(5.0))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


class InfeasibleStartError(ValueError):
    """The nearest equality-feasible start is too far from ``qpos0``.

    ``displacement`` maps joint name to ``qpos - qpos0`` for that state.
    """

    def __init__(self, message: str, displacement: dict[str, float]) -> None:
        super().__init__(message)
        self.displacement = displacement


def split_work(power: Sequence[float], dt: float) -> tuple[float, float]:
    """Return (positive work, negative work) in J from a power series (W)."""
    _require(dt > 0.0, "dt must be positive")
    p = np.asarray(power, dtype=float)
    return float(np.sum(np.clip(p, 0.0, None)) * dt), float(
        np.sum(np.clip(p, None, 0.0)) * dt
    )


def eps_dt(loads: Mapping[float, float], ref_dt: float) -> float:
    """Max ``|E(dt) - E(ref)| / |E(ref)|`` over every dt in ``loads``."""
    _require(ref_dt in loads, f"reference dt {ref_dt} missing from loads")
    ref = loads[ref_dt]
    _require(ref != 0.0, "reference load is zero")
    return max(abs(v - ref) / abs(ref) for v in loads.values())


def noise_floor(sigma_repeat: float, eps: float) -> float:
    """Protocol formula: ``eta_floor = max(3 * sigma_repeat, eps_dt)``."""
    _require(sigma_repeat >= 0.0, "sigma_repeat must be non-negative")
    _require(eps >= 0.0, "eps_dt must be non-negative")
    return max(3.0 * sigma_repeat, eps)


def closure_residual(e0: float, e_t: float, w_act: float) -> float:
    """``|E(T) - E(0) - W_act| / |W_act|``; undefined for zero net work."""
    _require(w_act != 0.0, "actuator work is zero; closure is undefined")
    return abs(e_t - e0 - w_act) / abs(w_act)


def solve_scale(
    fn: Callable[[float], float],
    target: float,
    lo: float,
    hi: float,
    iters: int = 50,
) -> float:
    """Bisect a monotone ``fn`` so that ``fn(x) == target``."""
    _require(lo < hi, "solve_scale requires lo < hi")
    _require(iters > 0, "iters must be positive")
    f_lo, f_hi = fn(lo), fn(hi)
    _require(
        min(f_lo, f_hi) <= target <= max(f_lo, f_hi),
        f"target {target} not bracketed by [{f_lo}, {f_hi}]",
    )
    increasing = f_lo <= f_hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if (fn(mid) < target) == increasing:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _body_ke(mujoco: Any, model: Any, data: Any, bodies: Sequence[int]) -> float:
    """Translational + rotational KE of the given bodies about their COMs."""
    ke, vel = 0.0, np.zeros(6)
    for b in bodies:
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, b, vel, 0)
        rot = data.ximat[b].reshape(3, 3)
        inertia = rot @ np.diag(model.body_inertia[b]) @ rot.T
        ke += 0.5 * model.body_mass[b] * float(vel[3:] @ vel[3:])
        ke += 0.5 * float(vel[:3] @ inertia @ vel[:3])
    return ke


def club_bodies(model: Any) -> list[int]:
    """Club body and every descendant (body name contains ``/Club/``)."""
    names = [model.body(i).name for i in range(model.nbody)]
    roots = {i for i, n in enumerate(names) if "/Club/" in n or n.endswith("/Club")}
    out = set(roots)
    for i in range(model.nbody):
        ancestor = i
        while ancestor > 0 and ancestor not in out:
            ancestor = int(model.body_parentid[ancestor])
        if ancestor in out:
            out.add(i)
    return sorted(out)


def project_to_equality_manifold(
    model: Any,
    iters: int = SETTLE_ITERS,
    tol: float = SETTLE_TOL,
) -> tuple[np.ndarray, float]:
    """Return ``(qpos, max|efc_pos|)`` for the feasible state nearest ``qpos0``.

    Minimises ``||qpos - qpos0||`` subject to the active equality rows of
    ``efc_pos`` (Gauss-Newton on the normal-space projection, with each step
    limited to ``SETTLE_STEP_LIMIT``). Requires hinge/slide joints only
    (``nq == nv``) and no contacts at the start.
    """
    _require(iters > 0, "iters must be positive")
    _require(tol > 0.0, "tol must be positive")
    _require(model.nq == model.nv, "projection requires hinge/slide joints (nq == nv)")
    import mujoco

    data = mujoco.MjData(model)
    q0 = np.array(model.qpos0, dtype=float)
    q = q0.copy()
    for _ in range(iters):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        _require(data.ncon == 0, "settle projects equality constraints only")
        if data.nefc == 0 or float(np.max(np.abs(data.efc_pos))) < tol:
            break
        jac = data.efc_J.reshape(data.nefc, model.nv)
        rhs = jac @ (q - q0) - data.efc_pos
        target = q0 + jac.T @ np.linalg.solve(
            jac @ jac.T + 1e-12 * np.eye(data.nefc), rhs
        )
        step = target - q
        norm = float(np.linalg.norm(step))
        if norm > SETTLE_STEP_LIMIT:
            step *= SETTLE_STEP_LIMIT / norm
        q = q + step
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    residual = float(np.max(np.abs(data.efc_pos), initial=0.0))
    return q, residual


def displacement_by_joint(model: Any, qpos: np.ndarray) -> dict[str, float]:
    """``qpos - qpos0`` per joint name, omitting joints that did not move."""
    _require(len(qpos) == model.nq, "qpos length must match model.nq")
    out: dict[str, float] = {}
    for j in range(model.njnt):
        adr = int(model.jnt_qposadr[j])
        delta = float(qpos[adr] - model.qpos0[adr])
        if abs(delta) > 1e-12:
            out[model.joint(j).name] = delta
    return out


def settle(
    model: Any,
    iters: int = SETTLE_ITERS,
    tol: float = SETTLE_TOL,
    max_displacement: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(qpos, qvel=0)``: the feasible rest state nearest ``qpos0``.

    The exported golfer is not constraint-feasible at ``qpos0`` and the trial
    model has no dissipation, so releasing ``qpos0`` injects a start-up
    transient. This projects onto the equality manifold with the smallest
    move and fails closed (:class:`InfeasibleStartError`) if any joint moves
    more than ``max_displacement`` (default ``SETTLE_MAX_DISPLACEMENT``):
    a start that far from the specified posture is a different trial.
    """
    bound = SETTLE_MAX_DISPLACEMENT if max_displacement is None else max_displacement
    _require(bound > 0.0, "max_displacement must be positive")
    qpos, residual = project_to_equality_manifold(model, iters, tol)
    _require(residual <= 1e-9, f"settle did not converge: max|efc_pos|={residual:.3e}")
    moved = displacement_by_joint(model, qpos)
    worst = max(moved.items(), key=lambda kv: abs(kv[1]), default=("", 0.0))
    if abs(worst[1]) > bound:
        raise InfeasibleStartError(
            f"nearest equality-feasible start moves joint {worst[0]!r} by "
            f"{worst[1]:+.4f} (> {bound:.4f}); the exported constraints are "
            "infeasible at qpos0, so the trial would run on another posture",
            moved,
        )
    return qpos, np.zeros(model.nv)


def simulate(
    model: Any,
    drive_dofs: Sequence[int],
    torque: Callable[[float], float],
    t_end: float,
    dt: float | None = None,
    qpos0: np.ndarray | None = None,
    qvel0: np.ndarray | None = None,
    bodies: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Run ``mj_step`` with ``torque(t)`` on every drive dof; log work and KE.

    Fresh ``MjData`` each call, so repeats are independent. If ``dt`` is
    given it overrides ``model.opt.timestep`` (the model is mutated). ``qpos0``
    and ``qvel0`` set the initial state (see :func:`settle`).
    """
    _require(len(drive_dofs) > 0, "drive_dofs must be non-empty")
    _require(t_end > 0.0, "t_end must be positive")
    _require(dt is None or dt > 0.0, "dt must be positive when given")
    import mujoco

    if dt is not None:
        model.opt.timestep = dt
    step = float(model.opt.timestep)
    data = mujoco.MjData(model)
    if qpos0 is not None:
        _require(len(qpos0) == model.nq, "qpos0 length must match model.nq")
        data.qpos[:] = qpos0
    if qvel0 is not None:
        _require(len(qvel0) == model.nv, "qvel0 length must match model.nv")
        data.qvel[:] = qvel0
    mujoco.mj_forward(model, data)
    dofs = list(drive_dofs)
    n = int(round(t_end / step))

    def energy() -> float:
        mujoco.mj_energyPos(model, data)
        mujoco.mj_energyVel(model, data)
        return float(data.energy[0] + data.energy[1])

    e_mech = [energy()]
    club = [_body_ke(mujoco, model, data, bodies)] if bodies else [0.0]
    power: list[float] = []
    for k in range(n):
        tau = torque(k * step)
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[dofs] = tau
        v0 = data.qvel[dofs].copy()
        mujoco.mj_step(model, data)
        _require(
            data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number == 0,
            f"simulation unstable: MuJoCo reported a bad QACC by t={(k + 1) * step:.4f} s",
        )
        power.append(float(tau * np.sum(0.5 * (v0 + data.qvel[dofs]))))
        e_mech.append(energy())
        club.append(_body_ke(mujoco, model, data, bodies) if bodies else 0.0)
    w_pos, w_neg = split_work(power, step)
    return {
        "dt": step,
        "t": np.arange(n + 1) * step,
        "e_mech": e_mech,
        "club_ke": np.asarray(club),
        "power": np.asarray(power),
        "w_pos": w_pos,
        "w_neg": w_neg,
    }


def build_golfer(coupled: bool) -> tuple[Any, Any]:
    """Real MuJoCo coupled (or uncoupled) trunk golfer; returns (model, mujoco)."""
    import mujoco

    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )
    from src.shared.python.motion_matching.full_body_v2_coupling import (
        with_trunk_coupling,
    )
    from src.shared.python.motion_matching.full_body_v2_geometry import (
        derive_landmark_v2_spec,
    )

    _require(SPEC.is_file(), f"driver spec not found: {SPEC}")
    v1 = json.loads(SPEC.read_text(encoding="utf-8"))
    spec = with_trunk_coupling(
        derive_landmark_v2_spec(v1, provenance="UD#16737 run3"), enabled=coupled
    )
    xml, _ = export_full_body_mjcf(json.dumps(spec).encode())
    model = mujoco.MjModel.from_xml_string(xml)
    model.opt.gravity[:] = 0.0
    model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    for j in range(model.njnt):
        name = model.joint(j).name
        if name.startswith(LOCK_PREFIXES) or name.endswith(LOCK_SUFFIXES):
            model.dof_armature[model.jnt_dofadr[j]] = LOCK_ARMATURE
    return model, mujoco


def dof_index(model: Any, name: str) -> int:
    """Dof address of the named joint; raises ``ValueError`` if absent."""
    joint_id = model.joint(name).id
    _require(joint_id >= 0, f"joint {name!r} not found in model")
    return int(model.jnt_dofadr[joint_id])


def pulse(amp: float, t1: float) -> Callable[[float], float]:
    """Half-sine drive over ``[0, t1]``; zero afterwards."""
    _require(t1 > 0.0, "t1 must be positive")

    def tau(t: float) -> float:
        return amp * float(np.sin(np.pi * t / t1)) if t < t1 else 0.0

    return tau


def settled_runner(
    model: Any,
    drive_dofs: Sequence[int],
    bodies: Sequence[int],
    t1: float,
    t_end: float,
    dt: float,
    max_displacement: float | None = None,
) -> Callable[[float], dict[str, Any]]:
    """Return ``run(amp)`` pulsing from the settled rest state of ``model``."""
    _require(len(drive_dofs) > 0, "drive_dofs must be non-empty")
    _require(t_end > 0.0, "t_end must be positive")
    _require(dt > 0.0, "dt must be positive")
    qpos, qvel = settle(model, max_displacement=max_displacement)
    dofs = list(drive_dofs)
    bod = list(bodies)

    def run(amp: float) -> dict[str, Any]:
        return simulate(
            model,
            dofs,
            pulse(amp, t1),
            t_end,
            dt,
            qpos0=qpos,
            qvel0=qvel,
            bodies=bod,
        )

    return run


def _blocked(out: Path, status: str, detail: dict[str, Any]) -> int:
    """Write a blocked ``run3_results.json`` (no sweep) and return exit code 2."""
    record = {"status": status, **detail, "limitations": list(LIMITATIONS)}
    (out / "run3_results.json").write_text(json.dumps(record, indent=2))
    logger.error("Run 3 blocked: %s", status)
    return 2


RELAXED_PROBE_BOUND = float(4.0 * np.pi)


def _relaxed_start_probe(
    base_model: Any,
    bodies: Sequence[int],
    dof: int,
    t1: float,
    t_end: float,
    amp0: float,
    moved: Mapping[str, float],
) -> dict[str, Any]:
    """Diagnostic only: would lifting the displacement bound unblock Run 3?

    Measures the noise-floor gate from the nearest feasible start with the
    bound removed. The result is never used to run the sweep: it records
    evidence for the owner of the exporter grip, and any failure is recorded
    in the probe rather than raised.
    """
    probe: dict[str, Any] = {
        "diagnostic_only": True,
        "max_abs_displacement_rad": max((abs(v) for v in moved.values()), default=0.0),
    }
    try:
        floor = _noise_floor(
            base_model,
            bodies,
            dof,
            t1,
            t_end,
            amp0,
            max_displacement=RELAXED_PROBE_BOUND,
        )
    except Exception as exc:  # noqa: BLE001 - diagnostic must never mask the block
        probe["error"] = f"{type(exc).__name__}: {exc}"
        return probe
    probe["eta_floor"] = floor["eta_floor"]
    probe["gate_pass"] = floor["gate_pass"]
    return probe


LIMITATIONS = (
    "gravity off; translation/hip/neck/leg dofs locked via armature",
    "initial state is the equality-feasible rest state nearest qpos0 (qvel=0); "
    "the trial is blocked if reaching it moves any joint more than "
    "SETTLE_MAX_DISPLACEMENT",
    "no ball contact: 'saturation' = time of maximum club KE in window",
    "torque-driven joints, not muscles; no activation dynamics",
    "trunk coupling equalities are soft constraints: closure_residual "
    "is reported as a diagnostic, not expected to vanish",
)


def _noise_floor(
    base_model: Any,
    bodies: Sequence[int],
    dof: int,
    t1: float,
    t_end: float,
    amp0: float,
    max_displacement: float | None = None,
) -> dict[str, Any]:
    """Measure the noise floor on the baseline configuration.

    The load metric is the peak club KE in the window: the raw final-time
    value is phase-sensitive, the peak is the trial's reported quantity.
    Raises :class:`InfeasibleStartError` when the start state is unreachable.
    """
    qpos_s, qvel_s = settle(base_model, max_displacement=max_displacement)

    def peak_club_ke(dt: float) -> float:
        r = simulate(
            base_model,
            [dof],
            pulse(amp0, t1),
            t_end,
            dt,
            qpos0=qpos_s,
            qvel0=qvel_s,
            bodies=bodies,
        )
        return float(np.max(r["club_ke"]))

    repeats = [peak_club_ke(0.00025) for _ in range(3)]
    loads: dict[float, float] = {}
    for dt in (0.001, 0.0005, 0.00025, 0.0001):
        loads[dt] = peak_club_ke(dt)
    sigma = float(np.std(repeats)) / max(abs(float(np.mean(repeats))), 1e-300)
    eps = eps_dt(loads, 0.0001)
    r0 = simulate(
        base_model,
        [dof],
        pulse(amp0, t1),
        t_end,
        0.0001,
        qpos0=qpos_s,
        qvel0=qvel_s,
        bodies=bodies,
    )
    closure = closure_residual(
        float(r0["e_mech"][0]), float(r0["e_mech"][-1]), r0["w_pos"] + r0["w_neg"]
    )
    floor: dict[str, Any] = {
        "sigma_repeat_rel": sigma,
        "repeat_club_ke_J": repeats,
        "club_ke_by_dt_J": {str(k): v for k, v in loads.items()},
        "eps_dt": eps,
        "eps_closure": closure,
        "eta_floor": noise_floor(sigma, eps),
        "gate_baseline_floor_max": 0.001,
    }
    floor["gate_pass"] = floor["eta_floor"] <= 0.001
    return floor


def main(out_dir: str) -> int:
    """Step 1 (noise floor) then step 2 (equal-work sweep); write results.

    Fails closed: returns 2 with a ``blocked_*`` status (and no sweep) when the
    start state is infeasible or the noise-floor gate fails; 0 when complete.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base_model, _ = build_golfer(True)
    bodies = club_bodies(base_model)
    _require(bool(bodies), "coupled golfer exposes no club bodies")
    dof = dof_index(base_model, "lumbar_axial_rotation")
    t1, t_end, amp0 = 0.15, 0.30, 20.0

    # ---- Step 1: noise floor on the baseline configuration ------------
    try:
        floor = _noise_floor(base_model, bodies, dof, t1, t_end, amp0)
    except InfeasibleStartError as exc:
        return _blocked(
            out,
            "blocked_infeasible_start",
            {
                "reason": str(exc),
                "max_displacement": SETTLE_MAX_DISPLACEMENT,
                "nearest_feasible_displacement": exc.displacement,
                "relaxed_start_probe": _relaxed_start_probe(
                    base_model, bodies, dof, t1, t_end, amp0, exc.displacement
                ),
            },
        )
    (out / "run3_noise_floor.json").write_text(json.dumps(floor, indent=2))
    logger.info("eta_floor=%s", floor["eta_floor"])
    if not floor["gate_pass"]:
        return _blocked(
            out,
            "blocked_noise_floor",
            {"eta_floor": floor["eta_floor"], "gate_baseline_floor_max": 0.001},
        )
    # ---- Step 2: equal positive work across conditions ----------------
    # Each condition's pulse amplitude is bisected so its integrated
    # positive work equals w_target at the converged dt=1e-4; the signed
    # (negative) work during the window is reported as measured, not
    # forced. Brackets stay in the stable amplitude range per dof.
    w_target = 5.0
    results: dict[str, Any] = {
        "status": "complete",
        "w_pos_target_J": w_target,
        "conditions": {},
    }
    for label, coupled, name, hi in (
        ("trunk_coupled", True, "lumbar_axial_rotation", 300.0),
        ("trunk_uncoupled", False, "lumbar_axial_rotation", 300.0),
        ("shoulder", True, "RSInputY", 60.0),
    ):
        model, _ = build_golfer(coupled)
        bod = club_bodies(model)
        run = settled_runner(model, [dof_index(model, name)], bod, t1, t_end, 0.0001)

        results["conditions"][label] = _condition_result(run, name, w_target, hi)
    results["limitations"] = list(LIMITATIONS)
    (out / "run3_results.json").write_text(json.dumps(results, indent=2))
    return 0


def _condition_result(
    run: Callable[[float], dict[str, Any]],
    name: str,
    w_target: float,
    hi: float,
) -> dict[str, Any]:
    amp = solve_scale(lambda a: float(run(a)["w_pos"]), w_target, 0.0, hi)
    r = run(amp)
    i_sat = int(np.argmax(r["club_ke"]))
    gain = float(r["club_ke"][i_sat] - r["club_ke"][0])
    return {
        "drive_dof": name,
        "amplitude_Nm": amp,
        "w_pos_J": float(r["w_pos"]),
        "w_neg_J": float(r["w_neg"]),
        "t_saturation_s": float(r["t"][i_sat]),
        "club_ke_gain_J": gain,
        "club_ke_gain_per_input_J": gain / float(r["w_pos"]),
        "closure_residual": closure_residual(
            float(r["e_mech"][0]), float(r["e_mech"][-1]), r["w_pos"] + r["w_neg"]
        ),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main(sys.argv[1]))
