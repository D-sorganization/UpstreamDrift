# UD-C-01: Make `InverseDynamicsSolver.compute_required_torques` Use the Prescribed Acceleration

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-01`                                                              |
| Severity                 | High                                                                   |
| Category                 | implementation-bug                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Confirmed by independent verifier                                      |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Bug                                                                    |
| Suggested Labels         | `bug`, `needs-triage`                                                  |
| Size                     | S                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 1                                                                      |
| Depends On               | None                                                                   |
| Related                  | `UD-C-10`, `UD-C-15`, `UD-C-16`, `UD-C-21`                             |
| Shares Files With        | `UD-C-10`                                                              |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Re-run with a new script on mujoco 3.6.0 and 3.17.0 (inside the repo pin). On a 3-link chain, `compute_required_torques` returned about 0 for three different accelerations, where `M a + bias` gave up to 72 N·m. On the three golf models the solver returned at most 3e-11, while a direct `mj_inverse` gave 2.6e3 to 1.7e5. `external_forces` had no effect. **Severity lowered to High:** grep found no GUI, API or registry caller, only the mixin/export classes, `examples_motion_capture.py`, tests and docs. It still matters: `companion_capability_evidence.v1.json` marks MuJoCo `inverse_dynamics` as qualified on a test that checks only shape and finiteness. **Fix spec correction:** step 2 will not work. `mj_inverse` output did not change when `qfrc_applied` was set to `[5, 7]` (checked on 3.6.0), so subtract `external_forces` explicitly.

## Locations

- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_id_core.py` (lines 105-117, 232)
- `tests/unit/engines/mujoco/test_inverse_dynamics.py` (lines 103-245)

## Problem

The solver writes the requested `qacc`, then calls `mj_forward`, which recomputes `data.qacc` as the
forward-dynamics acceleration for zero control. `mj_inverse` then inverts that acceleration, so
`qfrc_inverse` is ≈ 0 regardless of the acceleration asked for. Every method built on it
(`solve_inverse_dynamics_trajectory`, `decompose_forces`, `compute_end_effector_forces`,
`compute_torques_with_posture`, `InverseDynamicsAnalyzer.analyze_captured_motion`) inherits the zero.
The `external_forces` argument is accepted and ignored.

## Evidence

`_id_core.py:105-117`:

```python
        self._perturb_data.qpos[:] = qpos
        self._perturb_data.qvel[:] = qvel
        self._perturb_data.qacc[:] = qacc

        # Forward kinematics and dynamics
        # This computes qfrc_bias = C(q,q̇)q̇ + g(q)
        mujoco.mj_forward(self.model, self._perturb_data)

        # Compute inverse dynamics
        # This computes qfrc_inverse = M(q)q̈ + C(q,q̇)q̇ + g(q) - ext
        mujoco.mj_inverse(self.model, self._perturb_data)
```

`../evidence/UD-C/r01_inverse_dynamics.py.txt` (double pendulum, `q=[0.4,-0.7]`, `v=[1.5,-2.0]`): reference
`M a + qfrc_bias = [8.74234871 0.83833069]`; `compute_required_torques` = `[-8.88e-16 2.22e-16]`; the
same ≈0 output for `qacc=[0,0]` and `qacc=[100,-50]`. `RecursiveNewtonEuler.compute` in the same file
returns the correct `[8.74234871 0.83833069]`, and its own comments (`_id_core.py:232`) document this hazard.

## Why It Is Wrong

MuJoCo's `mj_forward` ends with `mj_fwdAcceleration`/`mj_fwdConstraint`, which write `data.qacc`
(MuJoCo API reference, "mj_forward"; "mj_inverse: … uses qacc as input"). Inverse dynamics of the forward
solution is the applied force, which is zero here. Refutation attempt: checked whether a later line
restores `qacc` — none does; checked the engine adapter (`physics_engine.py:660-691`), which does it correctly.

## Impact

The motion-capture pipeline documented in `mujoco/docs/MOTION_CAPTURE_GUIDE.md:381-506` and
`examples_motion_capture.py:200-424` reports joint torques, powers and end-effector forces that are
numerically zero (or pure round-off) for any captured motion, with no warning. CSV exports carry the zeros.

## Fix Specification

1. In `compute_required_torques`, replace the `mj_forward` call by the position/velocity stages only,
   then set `qacc`, then invert: `mj_fwdPosition`, `mj_fwdVelocity`, `data.qacc[:] = qacc`, `mj_inverse`.
   (Equivalently: delete `mj_forward` — `mj_inverse` runs its own position/velocity stages — and keep the
   `qacc` write immediately before `mj_inverse`.)
2. Implement `external_forces`: validate shape `(nv,)`, copy into `self._perturb_data.qfrc_applied`
   before `mj_inverse`, and zero it in a `finally`. If not implemented, remove the parameter and raise
   `TypeError` on use; do not accept-and-ignore.
3. Add a DbC check that `qpos.shape == (nq,)`, `qvel.shape == (nv,)`, `qacc.shape == (nv,)`.
4. Regenerate any stored inverse-dynamics fixtures/CSV examples.

## Tests to Add

- `tests/unit/engines/mujoco/test_inverse_dynamics.py::test_required_torques_match_mass_times_acc_plus_bias`
  — undamped double pendulum, assert `allclose(result.joint_torques, M@a + qfrc_bias, atol=1e-9)`.
- `::test_required_torques_depend_on_qacc` — two different `qacc` must give torques differing by `M@Δa`.
- `::test_forward_inverse_round_trip` — apply `ctrl`, `mj_forward`, feed resulting `qacc` back, recover `qfrc_actuator`.
- `::test_external_forces_shift_torque` — torque with `external_forces=f` equals torque without minus `f`.

## Acceptance Criteria

- [ ] All four tests pass on the pinned MuJoCo 3.x and fail on the current code.
- [ ] No test in `test_inverse_dynamics.py` for a numeric method asserts only shape/finite.
- [ ] `examples_motion_capture.py` produces non-zero torques for a non-static trajectory.

## Size and Dependencies

S. Unblocks UD-C-10, UD-C-15, UD-C-16, UD-C-21 (same class).

## Reproduction Scripts

- [`r01_inverse_dynamics.py.txt`](../evidence/UD-C/r01_inverse_dynamics.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
