# UD-D-03: Inverse Dynamics and Bias Mean Three Different Things Across Adapters When the Model Has Damping

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-03`                                                                                                    |
| Severity                 | Medium                                                                                                       |
| Category                 | scientific-accuracy                                                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                                                         |
| Independent Verification | Not independently re-verified                                                                                |
| Domain                   | [UD-D](../domains/UD-D.md) — Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency |
| Suggested Issue Template | Physics                                                                                                      |
| Suggested Labels         | `physics`, `needs-triage`                                                                                    |
| Size                     | M                                                                                                            |
| Suggested Assignee       | Low-level agent                                                                                              |
| Wave                     | 2                                                                                                            |
| Depends On               | `UD-D-01`                                                                                                    |
| Related                  | None                                                                                                         |
| Shares Files With        | `UD-B-06`, `UD-D-06`, `UD-D-13`, `UD-D-15`, `UD-N-05`                                                        |
| Owner Decision Needed    | No                                                                                                           |
| Prior Coverage           | None found.                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Locations

- `src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py` (lines 425-442)
- `src/shared/python/engine_core/_dynamics_interface.py` (lines 88)

## Problem

The Pinocchio adapter integrates `M a = τ − D v − h(q, v)` (it adds `-model.damping * v` to the ABA input in both
integrators and in drift), but its `compute_inverse_dynamics` and `compute_bias_forces` are plain RNEA without
`D v`. Inverse dynamics is therefore not the inverse of the adapter's own forward dynamics. Drake's ID excludes
damping too, while its plant includes it. MuJoCo's ID (`mj_inverse`) includes passive forces. The same call on the
same damped model returns three different torques depending on engine.

## Evidence

```python
# pinocchio_physics_engine.py
260:         tau_total = self.tau + self._joint_damping_torque(self.v)
261:         self.a = pin.aba(self.model, self.data, self.q, self.v, tau_total)
...
441:         tau = pin.rnea(self.model, self.data, self.q, self.v, qacc_arr)
```

`../evidence/UD-D/t01_damping_split.py.txt`:

```
pin model.damping [0.8 0.5]
PIN ID(a_full_damped)  [-0.1  0.8]  applied tau was [ 1.5 -0.7]  diff [-1.6  1.5]  (= -D v = [-1.6  1.5] )
PIN: ID(a_des) fed to the step dynamics gives a = [-3.436169 18.491527] wanted [1. 2.]
```

So asking the adapter for the torque that produces `a = [1, 2]` and applying that torque to the same adapter
yields `[-3.44, 18.49]`.

Refutation attempt: the protocol docstring (`_dynamics_interface.py:88`) defines
`tau = M(q) @ qacc + C(q,v) @ v + g(q)`, i.e. rigid-body terms only, so Pinocchio and Drake match the _written_
contract; MuJoCo does not. The inconsistency is real either way: the contract does not say which plant the result
is the inverse of, and adapters differ.

## Why It Is Wrong

An inverse-dynamics result is only usable for replay or computed-torque control if `FD(ID(a)) = a` on the same
plant. For any model with `<dynamics damping>` (all 43 joints of the shipped golfer) this identity fails by
`M⁻¹ D v` in Pinocchio and Drake, and cross-engine ID torques differ by `D v` between MuJoCo and the other two.

## Impact

Torque-replay and "does ID reproduce the motion" checks on damped models show a spurious residual of `D v`;
cross-engine torque comparisons mix a real convention difference into what is reported as numerical disagreement.
Whether a production pipeline feeds these adapters' ID into forward simulation was not traced (see Open Questions);
that determines whether this is Medium or High.

## Fix Specification

1. Decide and write down one contract in `_dynamics_interface.py`: `compute_inverse_dynamics(qacc)` returns the
   **applied generalized force** `τ` such that the engine's own forward dynamics at the current state yields `qacc`
   (i.e. `τ = M qacc + C v + g + D v + k(q) − p`). Keep `compute_bias_forces()` as the rigid-body `C v + g` and add
   a new `compute_passive_forces()` returning `−D v − k(q) + p` (generalized, same sign as an applied force).
2. Pinocchio: implement `compute_passive_forces()` as `self._joint_damping_torque(self.v)`; change
   `compute_inverse_dynamics` to `pin.rnea(...) - self.compute_passive_forces()`.
3. Drake: implement `compute_passive_forces()` as the generalized forces of `CalcForceElementsContribution` minus
   `CalcGravityGeneralizedForces`; change `compute_inverse_dynamics` to
   `CalcInverseDynamics(ctx, qacc, passive_external_forces(...))` using the helper from UD-D-01.
4. MuJoCo: confirm (test, not edit) that `qfrc_inverse` already satisfies the new contract on a damped model with no
   contacts; document that constraint forces are included.
5. Add a `rigid_body_only: bool = False` keyword to `compute_inverse_dynamics` on all three adapters for callers that
   want the old RNEA value; grep callers (`rg "compute_inverse_dynamics\("`) and set it explicitly where the caller
   adds damping itself.
6. Update the calculation reference in `manuals/upstreamdrift` and run the governance check.

## Tests to Add

- `tests/unit/engine_core/test_inverse_forward_consistency.py`, parametrized over Pinocchio / Drake / MuJoCo
  (`requires_*`), damped double pendulum: for random `(q, v, a)`, `τ = ID(a)`; apply `τ`; assert the engine's
  instantaneous acceleration equals `a` at `atol=1e-9`.
- Cross-engine: ID torques for the same `(q, v, a)` agree pairwise at `atol=1e-8` on the damped fixture.

## Acceptance Criteria

- [ ] `FD(ID(a)) = a` to 1e-9 on the damped fixture for every adapter that advertises `inverse_dynamics=FULL`.
- [ ] Pairwise cross-engine ID agreement to 1e-8 on the damped fixture.
- [ ] Protocol docstring states the plant the result inverts and how to obtain the rigid-body-only value.

## Size and Dependencies

M (protocol change touching three adapters and their callers). Depends on UD-D-01's `passive_external_forces`.
Coordinate with the MuJoCo-slice auditor's findings.

## Reproduction Scripts

- [`t01_damping_split.py.txt`](../evidence/UD-D/t01_damping_split.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
