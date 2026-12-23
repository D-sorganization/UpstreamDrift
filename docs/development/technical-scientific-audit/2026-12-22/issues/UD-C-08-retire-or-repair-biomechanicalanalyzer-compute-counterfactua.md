# UD-C-08: Retire or Repair `BiomechanicalAnalyzer.compute_counterfactuals`

| Field                    | Value                                                                                            |
| ------------------------ | ------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-C-08`                                                                                        |
| Severity                 | High                                                                                             |
| Category                 | scientific-accuracy                                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                                             |
| Independent Verification | Confirmed by independent verifier                                                                |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers                           |
| Suggested Issue Template | Physics                                                                                          |
| Suggested Labels         | `physics`, `needs-triage`                                                                        |
| Size                     | M                                                                                                |
| Suggested Assignee       | Low-level agent                                                                                  |
| Wave                     | 1                                                                                                |
| Depends On               | None                                                                                             |
| Related                  | `UD-C-04`, `UD-C-11`                                                                             |
| Shares Files With        | `UD-C-02`, `UD-C-09`, `UD-Q-02`                                                                  |
| Owner Decision Needed    | No                                                                                               |
| Prior Coverage           | overlaps F-UD-008 / F-UD-028 in spirit (shared-module naming); this copy not previously reported |
| Baseline Commit          | `06eb3654b6e3`                                                                                   |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Reproduced on mujoco 3.6.0 and 3.17.0 with a damped 3-link chain: GUI `ztcf_accel` `[-13.75 26.87 -2.46]` against the engine's `[-21.14 42.40 -4.54]`. On the shipped triple pendulum (3.6.0) it gave `[-7.0 32.9 -22.3]` against `[-3.6 22.1 -16.4]`. `zvcf_torque` matched neither gravity torque nor full bias. Undamped, unconstrained models agree, so the ZTCF error is the omitted passive and constraint force. Reachable from the Counterfactual Comparison plot, the counterfactual overlay and live analysis. **Fix spec notes:** `BiomechanicalAnalyzer` holds only model and data, so delegating to the engine needs new plumbing. The keys `ztcf_accel` and `zvcf_torque` are also produced by the Pinocchio and Drake code and read by the shared `plotting/renderers/comparison.py`, so any rename must cover all of them.

## Locations

- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/biomechanics.py` (lines 177-217)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/tabs/plotting_tab.py`

## Problem

A third counterfactual implementation, used by the GUI plotting tab, (a) computes "ZTCF acceleration" as
`−M⁻¹·mj_rne(bias)`, omitting passive (damping/spring) and constraint forces; (b) computes "ZVCF torque"
by setting `qvel = 0` and calling `mj_rne` without refreshing the velocity-dependent kinematics
(`cvel`, `cdof_dot`), so the "gravity-only" torque still contains velocity terms; (c) labels the
zero-velocity quantity a _torque_ named ZVCF, which under SPEC §4 is the control acceleration `M⁻¹τ`.

## Evidence

`biomechanics.py:203`: `self.data.qvel[:] = 0` immediately followed by `:206`:
`mujoco.mj_rne(self.model, self.data, 1, res)`; keys at `:215-216`: `"ztcf_accel"`, `"zvcf_torque"`.
`../evidence/UD-C/r02_batch.py.txt` C (double pendulum, joint damping 2.0): `compute_counterfactuals()['ztcf_accel']` =
`[-8.19 23.89]` vs `MuJoCoPhysicsEngine.compute_ztcf` = `[-26.73 87.09]`; `zvcf_torque` =
`[3.2565 -0.6040]` vs true gravity torque `g(q)` = `[3.0954 -0.7248]`.

## Why It Is Wrong

ZTCF per SPEC §4 retains "velocity-dependent, gravity, and other autonomous terms of the declared
plant"; joint damping is such a term and every shipped golf model has damping 0–4.5 N·m·s/rad. `mj_rne`
reads `cvel`/`cdof_dot` computed by the last `mj_fwdVelocity`/`mj_comVel`; changing `qvel` alone does not
zero them (the repository's own `_id_core.py:232` comment says so). Refutation attempt: compared against
the engine's ZTCF and the analytic gravity vector — both disagree as shown.

## Impact

The counterfactual plots in the MuJoCo GUI show a drift acceleration that is wrong by a factor of ~3 in
the damped fixture and a "ZVCF" series that is neither the SPEC §4 control component nor a clean gravity torque.

## Fix Specification

1. Delete the body of `compute_counterfactuals` and delegate: `ztcf = engine.compute_ztcf(q, v)`;
   `zvcf = engine.compute_zvcf_v2(q, v, tau)` (same-branch), `zvbl = engine.compute_zvbl(q)`.
2. Return keys `ztcf_accel` (drift), `zvcf_accel` (control), and, if the gravity-only torque is still
   wanted, `gravity_torque` computed via `engine.compute_gravity_forces()` on scratch data.
3. Update `plotting_tab._recompute_counterfactuals` and recorder field names; keep `zvcf_torque` as a
   deprecated alias that raises `DeprecationWarning` for one release.
4. All evaluations on an `MjData` copy; never mutate `self.data.qvel`.

## Tests to Add

- `tests/unit/engines/mujoco/test_biomechanics.py::test_counterfactuals_match_engine_ztcf_with_damping`.
- `::test_counterfactual_sum_equals_qacc` — contact-free damped fixture: `ztcf_accel + zvcf_accel == qacc`.
- `::test_counterfactuals_do_not_mutate_data`.

## Acceptance Criteria

- [ ] One ZTCF implementation is reachable from GUI, API and engine; values agree to 1e-9.
- [ ] Key names follow SPEC §4.

## Size and Dependencies

M. Depends on nothing; simplifies UD-C-04/-11 (fewer copies).

## Reproduction Scripts

- [`r02_batch.py.txt`](../evidence/UD-C/r02_batch.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
