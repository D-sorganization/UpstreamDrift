# UD-O-03: Put Torque Limits Inside the WBC Problem and Return Dynamically Consistent Torques

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-03`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | implementation-bug                                                                           |
| Auditor Confidence       | Confirmed-Reproduced                                                                         |
| Independent Verification | Confirmed by independent verifier                                                            |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Bug                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                        |
| Size                     | M                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 2                                                                                            |
| Depends On               | None                                                                                         |
| Related                  | `UD-O-04`, `UD-O-10`                                                                         |
| Shares Files With        | `UD-O-10`                                                                                    |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Built an independent Pinocchio model (free-flyer base, two revolute joints, one point foot, 26 kg) and asked the controller to hold still. Without limits the returned torque matches `M q̈ + h − Jᵀf` to 1e-3 and the base rows are zero. With a 30 N·m limit the controller still reports `success=True`, status `Optimal`, but returns −208.7 on the unactuated base-z row and 41.8 N·m on the knee, and misses the equation of motion by 208.7. Weighted and hierarchical modes give the same result. In a fixed-base case with M = I it returned `q̈ = 100` with `τ = 10`, so the torque cannot produce the reported acceleration. The fix specification is sound. Lowered to Medium: the only non-test caller, `control_interface.py:584`, adds no tasks and sets no limits, so no shipped path reaches the clipping today.

## Locations

- `src/robotics/control/whole_body/wbc_controller.py` (lines 839-848)

## Problem

The class docstring lists torque limits as constraints of the optimisation. They are not in the QP. After the
QP is solved the code computes `M q̈ + h`, clips **that partial sum** to the limits, and only then subtracts the
contact term `J_cᵀ f_c`. The returned vector (a) can exceed the limits by the size of the contact term, (b) is
no longer consistent with the returned `q̈` and `f_c`, and (c) has non-zero entries on the unactuated
floating-base rows, where the equation of motion requires exactly zero.

## Evidence

`src/robotics/control/whole_body/wbc_controller.py:839-848`:

```python
        # Compute torques: tau = M @ qdd + nle - J_c^T @ f_c
        tau = M @ qdd + nle
        if self._config.torque_limits is not None:
            tau = np.clip(tau, -self._config.torque_limits, self._config.torque_limits)
        if contact_forces is not None and self._contact_jacobians:
            for i, J_c in enumerate(self._contact_jacobians):
                if J_c.shape[0] == 6:
                    J_c = J_c[:3]
                f_c = contact_forces[3 * i : 3 * (i + 1)]
                tau -= J_c.T @ f_c
```

Reproduction `../evidence/UD-O/wbc_repro.py.txt` part (a): 6-DoF base + 1 joint, `M = 10·I`, gravity on base z, one point
contact whose height depends on the joint (`J_c[2,6] = 0.5`), task "hold still", `torque_limits = 10`:

```
(a) success: True | status: Optimal
    qdd            : [-0.      0.     -0.0971  0.      0.      0.      0.    ]
    contact force  : [ 0.     -0.     97.1287]
    returned tau   : [ -0.       0.     -87.1287   0.       0.       0.     -48.5644]
    M qdd+nle-Jc'f : [ -0.       0.       0.       0.       0.       0.     -48.5644]  <- what the equation of motion requires
    torque limit   : 10 ; max |returned tau| = 87.12871383295666
    unactuated base rows of returned tau (must be 0): [ -0.       0.     -87.1287   0.       0.       0.    ]
```

## Why It Is Wrong

Floating-base dynamics: `M q̈ + h = Sᵀτ + J_cᵀ f_c` with `S = [0 I]`. The actuated torque is
`τ = S (M q̈ + h − J_cᵀ f_c)` and limits apply to `τ`, i.e. the linear inequality
`τ_min ≤ S M q̈ − S J_cᵀ f_c + S h ≤ τ_max` in the decision variables `(q̈, f_c)` (Sentis & Khatib 2005;
Herzog et al., Autonomous Robots 2016, eq. 5–8). Clipping after the solve breaks the equality that makes the
solution physically meaningful, and clipping before subtracting the contact term bounds the wrong quantity.

## Impact

Any caller that sets `WBCConfig.torque_limits` on a model in contact receives torques that are neither within
limits nor the torques that realise the returned accelerations. In the example the joint torque is 4.9× its
limit and an 87 N "torque" is commanded on an unactuated base axis; `success=True`.

## Fix Specification

1. In `_build_inequality_constraints` add, when `self._config.torque_limits is not None`, rows for the actuated
   DOFs only (`a = n_unactuated … n_v−1`, `n_unactuated = self._resolve_floating_base_dofs(n_v)`):
   `A = [ M[a, :]  −J_cᵀ[a, :] ]`, `lb = −τ_max[a] − nle[a]`, `ub = τ_max[a] − nle[a]`. The method needs `M`,
   `nle` and the stacked `J_cᵀ`; extend its signature and both call sites (`_solve_weighted`,
   `_build_level_qp`). Factor the stacked-`J_cᵀ` construction out of `_build_dynamics_constraint` into a helper
   so both use the same matrix.
2. In `_extract_solution_from_x` compute `tau_full = M @ qdd + nle − J_cᵀ f_c` first, do **not** clip, and
   return `joint_torques = tau_full` with the first `n_unactuated` entries set to exactly 0 after asserting
   `max|tau_full[:n_unactuated]| ≤ 1e-6·(1+‖nle‖)` (otherwise `success=False`,
   `status="floating-base dynamics violated"`).
3. If the QP is infeasible with the torque rows, return `success=False` with that status; never fall back to
   clipping.
4. Accept `torque_limits` of length `n_v` (ignore the unactuated entries) or `n_v − n_unactuated`; validate.
5. Fix the docstring at lines 108-113 if any listed constraint is still not implemented after this change.

## Tests to Add

`tests/robotics/test_wbc_torque_limits.py` (stub engine as in `../evidence/UD-O/wbc_repro.py.txt`):

- `test_returned_torque_satisfies_equation_of_motion`: `‖M q̈ + nle − J_cᵀf − τ‖_∞ < 1e-6`.
- `test_base_rows_are_zero`: first 6 entries `== 0`.
- `test_torque_limits_respected_or_infeasible`: with limit 10 the solve either returns `|τ| ≤ 10 + 1e-6`
  (it then must accelerate) or `success=False`; with limit 100 it returns joint torque −49.05 ± 0.5 N·m
  (= −0.5·m·g, closed form for this fixture).
- `test_no_contact_fixed_base_limit`: fixed-base 2-DoF, task demanding `q̈ = [100, 0]`, limit 10 → returned
  `q̈_0 = 10` and `τ_0 = 10` (M = I).

## Acceptance Criteria

- [ ] `wbc_repro.py` (a) prints zero base rows and `max|tau| ≤ 10` or `success=False`.
- [ ] No `np.clip` on torques remains in `wbc_controller.py`.
- [ ] Existing `tests/robotics` WBC tests pass unchanged.

## Size and Dependencies

M. Independent of UD-O-10 and UD-O-04 but touches the same file; land before them to avoid conflicts.

## Reproduction Scripts

- [`wbc_repro.py.txt`](../evidence/UD-O/wbc_repro.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
