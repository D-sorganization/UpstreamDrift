# UD-C-12: `compute_coriolis_matrix` Returns `2·C`, Not a Matrix Satisfying `C q̇ = c`

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-12`                                                              |
| Severity                 | Medium                                                                 |
| Category                 | numerical-method                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Not independently re-verified                                          |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Physics                                                                |
| Suggested Labels         | `physics`, `needs-triage`                                              |
| Size                     | S                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 2                                                                      |
| Depends On               | None                                                                   |
| Related                  | None                                                                   |
| Shares Files With        | None                                                                   |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Locations

- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/jacobian_utils.py` (lines 110-146, 118, 145)

## Problem

The function finite-differences the Coriolis force vector with respect to velocity and returns that
Jacobian as "the Coriolis matrix", documenting that it satisfies `C(q,q̇)q̇ = coriolis forces`. Because the
Coriolis/centrifugal vector is homogeneous of degree 2 in `q̇`, `(∂c/∂q̇) q̇ = 2c`.

## Evidence

`jacobian_utils.py:118`: `The Coriolis matrix satisfies: C(q,q̇)q̇ = coriolis forces`
`jacobian_utils.py:145`: `C[:, i] = (c_plus - c_minus) / (2.0 * epsilon)`
`../evidence/UD-C/r02_batch.py.txt` F: `C @ qd` = `[-0.6442 -0.7247]`; Coriolis forces = `[-0.3221 -0.3624]`; ratio `[2. 2.]`.

## Why It Is Wrong

Euler's theorem for homogeneous functions: `c(q, λq̇) = λ² c(q, q̇)` ⇒ `(∂c/∂q̇) q̇ = 2 c`. A valid Coriolis
matrix is, e.g., the Christoffel form `C_ij = Σ_k Γ_ijk q̇_k`, for which `Ṁ − 2C` is skew-symmetric
(Murray, Li & Sastry 1994, ch. 4). Refutation attempt: checked for a `0.5` factor elsewhere in the
function — none.

## Impact

Any consumer using this matrix for passivity-based control, `Ṁ − 2C` checks or `C q̇` gets a factor-2
error. No `src/` consumer was found outside the function's own module family, so current blast radius
is the public API and documentation.

## Fix Specification

Return `0.5 * (∂c/∂q̇)` (which satisfies `C q̇ = c`), and state in the docstring that this is _a_ valid
factorisation that does not in general give skew-symmetric `Ṁ − 2C`; or implement the Christoffel form
from finite differences of `M(q)`: `C_ij = ½ Σ_k (∂M_ij/∂q_k + ∂M_ik/∂q_j − ∂M_jk/∂q_i) q̇_k`. Add a
postcondition `allclose(C @ qvel, coriolis_forces, rtol=1e-5)`.

## Tests to Add

- `tests/unit/engines/mujoco/test_kinematic_forces.py::test_coriolis_matrix_times_qvel_equals_coriolis_force`.
- (if Christoffel form) `::test_mdot_minus_2c_is_skew_symmetric`.

## Acceptance Criteria

- [ ] `C @ q̇` equals the RNE Coriolis vector to 1e-5 relative on a double pendulum and a 6-DOF arm.

## Size and Dependencies

S.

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
