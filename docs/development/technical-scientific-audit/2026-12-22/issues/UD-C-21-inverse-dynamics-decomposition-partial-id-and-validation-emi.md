# UD-C-21: Inverse-Dynamics Decomposition, Partial ID and Validation Emit Placeholders Instead of Computed Values

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-21`                                                              |
| Severity                 | Medium                                                                 |
| Category                 | validation-gap                                                         |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Not independently re-verified                                          |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Bug                                                                    |
| Suggested Labels         | `bug`, `needs-triage`                                                  |
| Size                     | M                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 2                                                                      |
| Depends On               | `UD-C-01`                                                              |
| Related                  | None                                                                   |
| Shares Files With        | `UD-C-10`, `UD-C-15`, `UD-C-16`                                        |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Locations

- `src/engines/physics_engines/mujoco/docs/MOTION_CAPTURE_GUIDE.md` (lines 461)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_id_export.py` (lines 58-91)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_id_solver_mixin.py` (lines 200-240)
- `tests/unit/engines/mujoco/test_inverse_dynamics.py` (lines 103-245)

## Problem

- `decompose_forces` returned all-zero `inertial`, `coriolis` and `gravity` arrays in `r01` for a moving,
  accelerating double pendulum under gravity.
- `compute_partial_inverse_dynamics` contains expression statements with no effect and returns the full
  inverse-dynamics result; the "partial" selection is not applied.
- `export_inverse_dynamics_to_csv` writes `0.0` into `inertial_*/coriolis_*/gravity_*` columns when the
  component is `None`, so "not computed" is indistinguishable from "zero".
- `validate_solution` runs a forward solve but compares against `M⁻¹(τ − C − g)` that ignores passive
  forces and never uses the forward `qacc`, so it is not an independent check.

## Evidence

`../evidence/UD-C/r01_inverse_dynamics.py.txt`: `decompose_forces` → `inertial = [0 0]`, `coriolis = [0 0]`, `gravity = [0 0]`
while `g(q) ≠ 0` and `qacc ≠ 0`. Line ranges above were read in full; the audit did not retain verbatim
snippets for the three by-reading items — an implementer should open the cited ranges.
`tests/unit/engines/mujoco/test_inverse_dynamics.py:103-245` asserts only types, shapes,
`np.isfinite` and dictionary keys for these methods (file-level count: 50 asserts, 6 value comparisons).

## Why It Is Wrong

A decomposition whose parts are zero while their sum is supposed to be the torque is a placeholder
presented as a result; a CSV zero is a claim about physics. Refutation attempt: checked whether the
zeros are a consequence of UD-C-01 alone — the gravity component is independent of `qacc` and would be
non-zero if computed.

## Impact

Exported CSVs and "validation" reports from the mocap pipeline look complete and self-consistent while
containing no information.

## Fix Specification

1. `decompose_forces`: compute on scratch data `gravity = qfrc_bias(q, v=0)`,
   `coriolis = qfrc_bias(q, v) − gravity`, `inertial = M(q) @ qacc`, `passive = qfrc_passive(q, v)`; add
   postcondition `inertial + coriolis + gravity − passive == joint_torques` (contact-free, 1e-8).
2. `compute_partial_inverse_dynamics`: implement the DOF mask (zero prescribed acceleration/torque for
   excluded DOFs and solve the mixed problem) or remove the method and its docs
   (`MOTION_CAPTURE_GUIDE.md:461`).
3. CSV export: write an empty field (or `nan`) for uncomputed components and add a header comment line
   listing which components were computed.
4. `validate_solution`: apply the solved torque through `qfrc_applied`, run `mj_forward`, and compare the
   resulting `qacc` with the input `qacc`; report the max abs error.

## Tests to Add

- `test_inverse_dynamics.py::test_decompose_forces_components_sum_to_torque`.
- `::test_validate_solution_detects_corrupted_torque` — perturb the torque by 10 %, assert validation fails.
- `test_csv_export_validation.py::test_uncomputed_components_not_written_as_zero`.

## Acceptance Criteria

- [ ] Component sum identity holds; a corrupted solution is rejected; CSV distinguishes missing from zero.

## Size and Dependencies

M. After UD-C-01.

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
