---
issue: 15008
summary: "Add contact-consistent hierarchical WBC with zvcf/2 overlay (slice #15012)"
---

`wbc_controller` recovered torque from an equality imposed on every row of
`M a + h = S^T tau + J_c^T lambda`, so any contact forced the actuated torques
to zero, and `use_hierarchical` kept only the last level's solution (#15012).
`src/robotics/control/whole_body/contact_task_stack_wbc.py` states the problem
with torque as the decision variable at every priority level and reuses the
single KKT projector of `loop_nullspace.constrained_dynamics`.

A supported crouch with zero desired acceleration now returns 98.07 / 49.03
N*m against a 490.33 N normal reaction (EOM residual 7e-15), conflicting
lower-priority targets leave the higher level's acceleration untouched, the
`zvcf/2` control term is reported apart from the zero-torque term and their sum
is the realised acceleration, and a tensile unilateral normal reaction either
sets `contact_feasible=False` or raises
`UnilateralContactViolationError`. Plant, task and solver contracts are
explicit `if`/`raise` guards (bool/NaN/Inf rejected before coercion), so the
module is `python -O` safe.
