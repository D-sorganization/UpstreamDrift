# UD-A-12: Make `PhysicsValidator.verify_energy_conservation` Able to Fail

| Field                    | Value                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-A-12`                                                                                         |
| Severity                 | Medium                                                                                            |
| Category                 | validation-gap                                                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                                              |
| Independent Verification | Not independently re-verified                                                                     |
| Domain                   | [UD-A](../domains/UD-A.md) — Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF |
| Suggested Issue Template | Bug                                                                                               |
| Suggested Labels         | `bug`, `needs-triage`                                                                             |
| Size                     | S                                                                                                 |
| Suggested Assignee       | Low-level agent                                                                                   |
| Wave                     | 2                                                                                                 |
| Depends On               | None                                                                                              |
| Related                  | None                                                                                              |
| Shares Files With        | `UD-Q-09`                                                                                         |
| Owner Decision Needed    | No                                                                                                |
| Prior Coverage           | none                                                                                              |
| Baseline Commit          | `06eb3654b6e3`                                                                                    |

## Locations

- `src/shared/python/physics/physics_validation.py` (lines 234-290)

## Problem

The energy check advances one step (1 ms by default), computes `|ΔE − τ·q̇·dt|` and divides by
`max(|work|, |E_t|, 1e-10)`. Over one millisecond ΔE and the work are both of order power × 0.001 s, while `E_t`
is the total mechanical energy including an arbitrary potential-energy datum. Dividing a milli-joule-scale error
by a hundred-joule total makes the test pass unless roughly a kilowatt of power is unaccounted. It also takes
`torques · q̇` as actuator work, which is only right when every actuator is a unit-gear motor aligned with the
DOF order, and it counts no passive dissipation at all although the docstring states the balance as
`dE/dt = P_applied − P_dissipated`.

## Evidence

`physics_validation.py:283-290`:

```python
        dE = E_next - E_t
        energy_error = abs(dE - work_applied)

        # Relative error (avoid division by zero)
        denominator = max(abs(work_applied), abs(E_t), 1e-10)
        relative_error = energy_error / denominator

        passes = relative_error < self.tolerance_energy
```

Reproduction (`../evidence/UD-A/t09_misc.py.txt`, section C): a 5 kg, 1 m hinged capsule at q = 0.3 rad, q̇ = 4 rad/s, zero
applied torque, with joint damping added to the MJCF:

```python
m=mujoco.MjModel.from_xml_string(xml%damping); d=mujoco.MjData(m); v=PhysicsValidator(m,d)
r=v.verify_energy_conservation(np.array([0.3]),np.array([4.0]),np.array([0.0]),dt=0.001)
```

```
  joint damping   0.0 N m s/rad, qvel 4 rad/s (dissipation 0 W): passes=True  Energy Conservation [PASS]: Error=1.94e-06 (threshold=1e-3)
  joint damping   5.0 N m s/rad, qvel 4 rad/s (dissipation 80 W): passes=True  Energy Conservation [PASS]: Error=8.97e-04 (threshold=1e-3)
  joint damping  50.0 N m s/rad, qvel 4 rad/s (dissipation 800 W): passes=False  Energy Conservation [FAIL]: Error=8.65e-03 (threshold=1e-3)
```

## Why It Is Wrong

A system losing 80 W with no applied work is reported as "Energy conserved". The pass threshold scales with the
datum-dependent total energy: raising the model 10 m would add ~490 J to `E_t` and let ~5× more unexplained power
through. A conservation check must normalise by the energy actually exchanged over the window (or use an absolute
tolerance) and must integrate over enough steps for the residual to exceed round-off.

## Impact

No caller in `src/` uses this validator today (the `PhysicsValidator` used by `model_generation` is a different
class), so no shipped result depends on it; the risk is that it is cited as evidence that a model "passes energy
conservation".

## Fix Specification

1. Change the signature to `verify_energy_conservation(qpos, qvel, torques, dt=0.001, n_steps=200)` and integrate
   `n_steps` steps in the scratch data, re-applying `ctrl` each step.
2. Accumulate, with midpoint velocities per step: actuator work `W_act += qfrc_actuator · q̇_mid · dt` (read
   `data.qfrc_actuator` after `mj_step`, not `torques · q̇`), passive work `W_pas += qfrc_passive · q̇_mid · dt`,
   and report both in `EnergyValidationResult` (add fields `work_actuator`, `work_passive`, `n_steps`).
3. Residual `r = ΔE − W_act − W_pas`. Pass criterion:
   `|r| <= tolerance_energy · max(|W_act| + |W_pas| + |ΔKE| + |ΔPE|, 1e-9)` — the exchanged energy, never `E_t`.
4. If `model.nu != model.nv` or any actuator gear is not unit, still use `qfrc_actuator` (it is already in
   generalised-force space); remove the `torques[:common_dofs]` truncation and raise `ValueError` when
   `len(torques) != model.nu`.
5. Contact or constraint forces: if `data.ncon > 0` or `model.neq > 0` during the window, return a result with
   `passes=False` and message "contacts/constraints active: energy balance not evaluated" rather than a pass.
6. Do not relax `tolerance_energy`.

## Tests to Add

`tests/unit/physics/test_physics_validator_energy.py` (skip if `mujoco` is missing):

- `test_undamped_pendulum_passes`: residual ratio < 1e-3 over 200 steps.
- `test_damped_pendulum_balance_includes_passive_work`: damping 5 N·m·s/rad → passes, and `work_passive < 0` with
  magnitude within 2 % of `∫ c q̇² dt` evaluated from the recorded velocities.
- `test_unaccounted_dissipation_fails`: monkeypatch the passive-work accumulator to zero → `passes is False` for
  damping 5 (today this configuration passes).
- `test_result_is_datum_independent`: same pendulum with the body raised 10 m → identical residual ratio.

## Acceptance Criteria

- [ ] `t09_misc.py` section C: the 80 W case is no longer a pass unless dissipation is accounted.
- [ ] The pass/fail outcome does not change when the model is translated vertically.

## Size and Dependencies

S–M. Independent.

## Reproduction Scripts

- [`t09_misc.py.txt`](../evidence/UD-A/t09_misc.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
