# UD-C-15: Use a Dynamically Consistent Null-Space Projector in `compute_torques_with_posture`

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-15`                                                              |
| Severity                 | Medium                                                                 |
| Category                 | scientific-accuracy                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Not independently re-verified                                          |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Physics                                                                |
| Suggested Labels         | `physics`, `needs-triage`                                              |
| Size                     | S                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 2                                                                      |
| Depends On               | `UD-C-01`                                                              |
| Related                  | None                                                                   |
| Shares Files With        | `UD-C-10`, `UD-C-16`, `UD-C-21`                                        |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Locations

- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_id_solver_mixin.py` (lines 40-117, 96-97)

## Problem

The posture torque is projected with the kinematic projector `N = I − J⁺J` (Moore–Penrose) and added in
**torque** space. That projector removes joint _velocities_ that move the task, not joint _torques_
that accelerate it; posture torques therefore do produce task-space acceleration, contrary to the docstring.

## Evidence

`_id_solver_mixin.py:96-97`: `J_pinv = np.linalg.pinv(J_primary)` / `N = np.eye(self.model.nv) - np.dot(J_pinv, J_primary)`;
docstring `:54`: "This ensures secondary tasks (like posture) do not interfere with the primary task".
`../evidence/UD-C/r03_batch.py.txt` O: task acceleration caused by the projected posture torque — repository projector
`[3.6038 0.7577]` m/s²; dynamically consistent projector `[~1e-16, ~1e-15]`.

## Why It Is Wrong

Task acceleration from a torque is `J M⁻¹ τ`. It vanishes for all `τ₀` only if
`τ = (I − Jᵀ J̄ᵀ) τ₀` with `J̄ = M⁻¹Jᵀ(JM⁻¹Jᵀ)⁻¹` (Khatib 1987, operational-space formulation).
Refutation attempt: evaluated `J M⁻¹ N τ₀` numerically for both projectors, as shown.

## Impact

The "posture-optimised" torques disturb the tracked end-effector trajectory; results labelled as
null-space posture control are not. (The method also inherits the zero torques of UD-C-01 for its primary term.)

## Fix Specification

Compute `M` (`full_mass_matrix`), `Λ⁻¹ = J M⁻¹ Jᵀ` (regularise with a documented damping `λ²I` if
ill-conditioned), `J̄ = M⁻¹ Jᵀ Λ`, `N_τ = I − Jᵀ J̄ᵀ`, and return `τ_primary + N_τ τ_posture`. Use
`np.linalg.solve`, not explicit inverses. Fix the posture error for `nq ≠ nv` with `mj_differentiatePos`.

## Tests to Add

- `test_inverse_dynamics.py::test_posture_torque_produces_no_task_acceleration` — assert
  `‖J M⁻¹ (τ_with_posture − τ_without)‖ < 1e-9`.

## Acceptance Criteria

- [ ] Task-space acceleration induced by the posture term is < 1e-9 on a redundant (nv ≥ 4) fixture.

## Size and Dependencies

S. After UD-C-01.

## Reproduction Scripts

- [`r03_batch.py.txt`](../evidence/UD-C/r03_batch.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
