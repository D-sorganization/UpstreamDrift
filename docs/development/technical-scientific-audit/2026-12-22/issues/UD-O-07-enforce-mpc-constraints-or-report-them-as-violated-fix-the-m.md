# UD-O-07: Enforce MPC Constraints or Report Them as Violated; Fix the Multi-Row Crash

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-07`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | implementation-bug                                                                           |
| Auditor Confidence       | Confirmed-Reproduced                                                                         |
| Independent Verification | Confirmed by independent verifier                                                            |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Bug                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                        |
| Size                     | L                                                                                            |
| Suggested Assignee       | Senior agent or interactive session                                                          |
| Wave                     | 2                                                                                            |
| Depends On               | `UD-O-01`                                                                                    |
| Related                  | None                                                                                         |
| Shares Files With        | `UD-O-01`, `UD-O-02`                                                                         |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Ran the solver with a single-row limit |u| ≤ 5: it returned `success=True` with a largest control of 23.03. The violation is not wholly silent, because `constraint_violations` reports 18.03, but nothing in the optimisation uses it. The joint-limit and torque-limit helpers on a two-joint model, and the friction-cone helper, all raise a NumPy broadcast `ValueError`; the one-joint versions run. The user manual (chapter 21, lines 125-127) says constraints are enforced during the forward rollout, which is false. **Fix-spec correction:** the test bound "≥ 91.5976" inherits the integrator mismatch described under UD-O-01; for the stub as described the unconstrained optimum is 81.5976. Lowered to Medium: the module is documented as experimental and has no importer outside tests.

## Locations

- `src/research/mpc/controller.py` (lines 567-592, 587-592)
- `src/research/mpc/specialized.py` (lines 239-270, 259)

## Problem

`Constraint` objects added with `add_constraint` are never used by the optimiser — neither as penalties nor as
projections. They are only inspected after the solve by `_compute_constraint_violations`, which crashes for any
constraint with more than one row because it accumulates into `np.zeros(1)`. `success` is set from the
convergence flag alone. The specialised controllers' own helpers (`add_friction_cone_constraints`,
`add_joint_limit_constraints`) create multi-row constraints, so calling them makes every solve raise.

## Evidence

`src/research/mpc/controller.py:587-592`:

```python
                value = np.zeros(1)

                if constraint.A is not None:
                    value += constraint.A @ X[k]
                if constraint.B is not None:
                    value += constraint.B @ U[k]
```

`src/research/mpc/specialized.py:259` builds two-row friction constraints
(`A_friction = np.zeros((2, self._n_u))`). Reproduction (`../evidence/UD-O/mpc_repro.py.txt`):

```
=== Case 4: multi-row constraint ===
solve raised: ValueError non-broadcastable output operand with shape (1,) doesn't match the broadcast shape (2,)
...
friction-cone solve raised: ValueError non-broadcastable output operand with shape (1,) doesn't match the broadcast shape (2,)
```

Reading the solve loop (`controller.py:374-399`) shows no use of `self._constraints` before
`_compute_constraint_violations`; `success=converged` at line 399.

## Why It Is Wrong

A constrained optimal-control problem `min J s.t. lb ≤ A x_k + B u_k ≤ ub` is not solved by an unconstrained
iLQR followed by measuring the violation. Unilateral contact (`f_z ≥ 0`) and friction (`|f_t| ≤ μ f_z`) are
physical feasibility conditions; a centroidal plan that violates them is not realisable. Returning
`success=True` regardless of the violation is a gate that cannot fail.

## Impact

`CentroidalMPC.add_friction_cone_constraints()` and `WholeBodyMPC.add_joint_limit_constraints()` are unusable
(crash). Single-row constraints are silently ignored: results may contain negative normal forces or
out-of-limit joints while flagged successful.

## Fix Specification

1. `_compute_constraint_violations`: replace `value = np.zeros(1)` with a vector sized from the constraint
   (`m = (A if A is not None else B).shape[0]`; `value = np.zeros(m)`); accumulate with `value = value + ...`.
   Validate in `Constraint.__post_init__` that `A`/`B` have the same row count and that `lb`/`ub` are length m.
2. Enforce constraints with an augmented-Lagrangian outer loop (AL-iLQR, Howell, Jackson & Manchester,
   IROS 2019): for each constraint row `c(x,u) ≤ 0` (convert `lb ≤ g ≤ ub` to two rows) keep multipliers
   `λ ≥ 0` and penalty `ρ`; add `λᵀc + ½ρ‖max(0, c + λ/ρ)‖²`-style terms to the running cost and their
   gradient/Gauss–Newton Hessian (`∇c = [A B]`, active rows only) inside `MPCCost.running_gradients` (from
   UD-O-01) through a `ConstraintPenalty` helper; after each inner iLQR solve update
   `λ ← max(0, λ + ρ c)`, `ρ ← min(10ρ, 1e8)`; stop when `max(c) ≤ 1e-4`.
3. Pure control box bounds (`B` is a signed selection matrix, `A is None`) may instead be handled by clamping
   in the forward pass plus zeroing the corresponding rows of `d_k`/`K_k` (box-DDP projection).
4. Set `MPCResult.success = converged and max_violation <= self._constraint_tolerance` (new attribute, default
   `1e-4`) and add `status` strings `"converged"`, `"constraint_violation"`, `"max_iterations"`.
5. Until step 2 lands, step 1 and 4 alone are an acceptable first PR (constraints then at least fail closed).

## Tests to Add

`tests/research/test_mpc_constraints.py`:

- `test_multi_row_constraint_does_not_crash` (2-row `B`, expect a finite `constraint_violations` value).
- `test_control_bound_is_respected`: double integrator from UD-O-01 with `|u| ≤ 5`; assert
  `max|U| ≤ 5 + 1e-4`, and cost ≥ unconstrained LQR cost 91.5976.
- `test_violation_sets_success_false`: infeasible bound (`u ≤ −1` and `u ≥ 1`), assert `success is False`.
- `test_centroidal_friction_cone`: after `add_friction_cone_constraints()`, assert every `f_z ≥ −1e-4` and
  `|f_x|,|f_y| ≤ μ f_z + 1e-4` along the plan.

## Acceptance Criteria

- [ ] `mpc_repro.py` cases 4 and 5 no longer raise.
- [ ] No result with `max_violation > tol` has `success=True`.
- [ ] Friction-cone and joint-limit helpers have passing tests.

## Size and Dependencies

L if AL-iLQR is implemented: PR-A (steps 1, 4, tests 1 and 3; S), PR-B (AL outer loop + tests; M). Depends on
UD-O-01.

## Reproduction Scripts

- [`mpc_repro.py.txt`](../evidence/UD-O/mpc_repro.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
