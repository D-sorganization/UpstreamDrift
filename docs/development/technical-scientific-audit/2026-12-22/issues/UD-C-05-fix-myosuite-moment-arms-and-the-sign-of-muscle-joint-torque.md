# UD-C-05: Fix MyoSuite Moment Arms and the Sign of Muscle Joint Torques

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-05`                                                              |
| Severity                 | Medium                                                                 |
| Category                 | implementation-bug                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Confirmed by independent verifier                                      |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Bug                                                                    |
| Suggested Labels         | `bug`, `needs-triage`                                                  |
| Size                     | M                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 2                                                                      |
| Depends On               | None                                                                   |
| Related                  | None                                                                   |
| Shares Files With        | `UD-C-16`, `UD-C-22`                                                   |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Ran the repo analyzer on a real MyoSuite 2.8.6 elbow model (mujoco 3.3.0, below the repo pin) using raw MuJoCo handles. The first muscle's arm was correct and the other five were reported as 0; summed torque was +11.42 against `qfrc_actuator` +3.67 N·m. The first muscle's torque has the wrong sign. With a free body added (nq ≠ nv, mujoco 3.6.0), the hinge arm was lost entirely. **Severity lowered to Medium:** I could not reach this through the engine. With MyoSuite 2.12.2 (mujoco 3.6.0) the engine fails to load because the environment has no `.sim`; with 2.8.6 it loads, but the analyzer raises `TypeError` on the dm_control model wrapper. A fix must also unwrap the model. `actuator_moment` is sparse on both pinned versions tried, so the densify step is required.

## Locations

- `src/engines/physics_engines/myosuite/python/muscle_analysis.py` (lines 272-321)

## Problem

Three independent defects in `compute_moment_arms` / `compute_muscle_joint_torques`:
(a) the baseline length `L0` for every muscle after the first is taken while `qpos` still holds the last
DOF's perturbation from the previous muscle's loop, so each arm is biased by that muscle's last-DOF arm
and the last-DOF arm is reported as exactly 0; (b) the torque is `actuator_force × (−dL/dq)`, but
MuJoCo's muscle `actuator_force` is already negative in tension, so every muscle torque (and induced
acceleration) has the wrong sign; (c) `qpos[dof_idx]` is perturbed for `dof_idx in range(nv)`, which is
wrong whenever `nq ≠ nv`.

## Evidence

`muscle_analysis.py:297`: `L0 = self.data.actuator_length[actuator_id]` (preceded by `mj_forward` on the
un-restored `qpos`); `:303`: `self.data.qpos[dof_idx] += delta_q`; `:310`: `r[dof_idx] = -(L1 - L0) / delta_q`;
`:341`: `tau_muscle = muscle_force * r`.
`../evidence/UD-C/r06_myosuite.py.txt` output:

```
muscles: ['flexor', 'extensor']  actuator_force: [-240.21220169  -87.76275091]
  repo moment arm flexor [-0.04720163 -0.07114626]    (-dL/dq exact: [-0.04720163 -0.07114629] )
  repo moment arm extensor [ 0.04285485 -0.        ]    (-dL/dq exact: [0.04834393 0.00548903] )
sum of repo muscle joint torques: [ 7.57734682 17.09019904]
MuJoCo qfrc_actuator (truth)    : [ -7.09561228 -16.60847313]
```

`0.04834393 − 0.00548903 = 0.04285490` reproduces the stale-baseline bias exactly.

## Why It Is Wrong

MuJoCo: `qfrc_actuator = Σ_i actuator_moment_iᵀ · actuator_force_i` with `actuator_moment = ∂L/∂q` and
muscle force ≤ 0 (MuJoCo computation docs, "Muscle actuators"). The repository's product uses `−∂L/∂q`
with the same signed force. Refutation attempt: summed the repo's per-muscle torques and compared with
`qfrc_actuator` — opposite sign and different magnitude, as shown.

## Impact

`compute_muscle_joint_torques`, `compute_muscle_induced_accelerations`, `analyze_all().total_muscle_torque`
and the engine methods that forward them (`_muscle_interface.py`) report each muscle accelerating joints
in the direction opposite to what the simulation does, with corrupted magnitudes for all but the first muscle.

## Fix Specification

1. Replace the finite-difference loop by MuJoCo's analytic moment: after `mj_forward`, obtain the dense
   `actuator_moment` (`nu × nv`; recent MuJoCo releases store it sparse — check the pinned version and,
   if sparse, densify with `mujoco.mju_sparse2dense` using `moment_rownnz/moment_rowadr/moment_colind`)
   and take row `actuator_id`.
2. Define and document the convention: `moment_arm = −∂L/∂q` (positive when shortening rotates the joint
   positively) and `tension = −actuator_force ≥ 0`; then `tau_muscle = tension * moment_arm`, which equals
   `actuator_moment[i] * actuator_force[i]`.
3. If a finite-difference path is kept as a cross-check, use central differences, perturb through
   `mj_integratePos` on an `MjData` copy (never the live data), and compute `L0` from the unperturbed copy
   once per call, outside the muscle loop.
4. Add a postcondition: `Σ_i tau_muscle_i == qfrc_actuator` restricted to muscle actuators (atol 1e-8).

## Tests to Add

- `tests/unit/engines/myosuite/test_muscle_analysis.py::test_muscle_torques_sum_to_qfrc_actuator` —
  two-muscle, two-hinge fixture (as in `../evidence/UD-C/r06_myosuite.py.txt`), non-zero activations.
- `::test_moment_arms_independent_of_muscle_order` — swap actuator order; arms per muscle unchanged.
- `::test_moment_arms_with_free_joint_object` — model with an extra free body; no exception, arms for
  hinge DOFs unchanged.
- `::test_moment_arm_does_not_mutate_state` — `qpos`, `qvel`, `act`, `time` identical before/after.

## Acceptance Criteria

- [ ] Sum of per-muscle torques equals `qfrc_actuator` to 1e-8 on the fixture.
- [ ] Induced acceleration of a single activated flexor has the sign of the simulated `qacc` change.

## Size and Dependencies

M. Requires MuJoCo-version-aware handling of sparse `actuator_moment`.

## Reproduction Scripts

- [`r06_myosuite.py.txt`](../evidence/UD-C/r06_myosuite.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
