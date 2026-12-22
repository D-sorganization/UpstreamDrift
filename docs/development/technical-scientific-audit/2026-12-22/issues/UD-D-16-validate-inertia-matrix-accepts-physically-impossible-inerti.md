# UD-D-16: `validate_inertia_matrix` Accepts Physically Impossible Inertia Tensors

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-16`                                                                                                    |
| Severity                 | Low                                                                                                          |
| Category                 | validation-gap                                                                                               |
| Auditor Confidence       | Confirmed-By-Reading                                                                                         |
| Independent Verification | Not independently re-verified                                                                                |
| Domain                   | [UD-D](../domains/UD-D.md) — Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency |
| Suggested Issue Template | Bug                                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                                        |
| Size                     | S                                                                                                            |
| Suggested Assignee       | Low-level agent                                                                                              |
| Wave                     | 3                                                                                                            |
| Depends On               | None                                                                                                         |
| Related                  | None                                                                                                         |
| Shares Files With        | None                                                                                                         |
| Owner Decision Needed    | No                                                                                                           |
| Prior Coverage           | None found.                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Locations

- `src/shared/python/validation_pkg/validation.py` (lines 119-168)

## Problem

The validator checks shape, symmetry and positive definiteness. A rotational inertia tensor of a real mass
distribution must also satisfy the triangle inequalities on its principal moments (`I₁ + I₂ ≥ I₃` for every
permutation). `diag(1, 1, 10)` is symmetric positive definite and is accepted, but no rigid body has it.

## Evidence

```python
156:     eigenvalues = np.linalg.eigvalsh(
157:         inertia_matrix
158:     )  # Hermitian eigenvalues (faster for symmetric)
159:
160:     if np.any(eigenvalues <= 0):
```

No further check follows before the function returns (lines 160–168 raise only on non-positive eigenvalues).

## Why It Is Wrong

With `I_zz = ∫(x² + y²) dm`, `I_xx + I_yy = ∫(x² + y² + 2z²) dm ≥ I_zz`. This holds in the principal frame for all
three permutations (e.g. Featherstone, _Rigid Body Dynamics Algorithms_, §2.13; Traversaro et al. 2016 on physical
consistency of inertial parameters). SPD alone is necessary, not sufficient.

## Impact

Hand-edited or optimised inertias that violate the triangle inequality pass "physical validation" and reach the
engines; MuJoCo rejects such bodies at compile time while Pinocchio and Drake (by default) simulate them, giving an
engine-dependent outcome for the same model.

## Fix Specification

1. After the positive-definiteness check, with `e = np.sort(eigenvalues)`, raise `PhysicalValidationError` if
   `e[0] + e[1] < e[2] * (1 - 1e-9)`, with a message that prints the principal moments and names the triangle
   inequality.
2. Update the docstring ("symmetric positive definite and physically realisable").

## Tests to Add

- `diag(1, 1, 10)` raises; `diag(1, 1, 2)` (planar limit) passes; `diag(1, 2, 3)` passes; a rotated copy of each
  gives the same verdict.

## Acceptance Criteria

- [ ] Triangle-inequality violations are rejected with a descriptive error; valid tensors unchanged.

## Size and Dependencies

S. Independent. Check callers for fixtures that currently rely on non-physical inertias before merging.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
