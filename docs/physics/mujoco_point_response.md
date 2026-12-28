# MuJoCo Point Response at a Fixed State

For #17565, `PointResponse(data, body_name, local_point)` takes a point in
metres relative to the body frame. The world position is the body origin
plus the rotated offset. The body origin and centre of mass may differ.
The model must stay fixed. Reconstruct the provider if the model changes.
Each query compares the live MuJoCo integration state with the captured
state. The caller must serialize access to that state.

## Calculation

A scratch copy of the integration state goes through MuJoCo's position
and velocity stages once. The position stage factors the inertia matrix
$M$. Native multi-right-hand-side solves reuse those factors. With world
translation Jacobian $J$, generalized velocity $v$ and load columns $B$,

- `solve(B)` returns $M^{-1}B$ in velocity-coordinate order.
- `columns(B)` returns the ZVCF increments $J M^{-1}B$.
- `drift` returns the ZTCF acceleration
  $J M^{-1}(f_{passive}-f_{bias}) + \dot J v$.

Generalized loads are N or N·m. World accelerations are in m/s². Supply
actuator and applied loads explicitly in the columns. Drift retains passive
forces, gravity and velocity effects. The sum applies at the same state only.
Any detected contact or active constraint row makes the response unsupported.

## Synthetic Verification

Run `python3 -m pytest -q tests/unit/engines/physics_engines/mujoco/mujoco_humanoid_golf/test_point_response.py`.
A damped two-hinge chain has an offset site and nonzero velocity. Compare
drift and loaded acceleration with native site acceleration corrected for
MuJoCo's gravity convention. Central differences use the repository's
`EPSILON_FINITE_DIFF_JACOBIAN` for the probe and absolute error bound.
Count position and point Jacobian evaluations across queries. Reuse after
mutation and free-space solves under contact or equality must fail.
This fixture establishes no empirical threshold or real-swing calibration.
