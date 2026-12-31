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

At zero local offset, the induced acceleration analyzer pairs `mj_jacBody`
with `mj_objectAcceleration` for `mjOBJ_XBODY`. Selecting `mjOBJ_BODY`
instead measured the centre of mass, introducing an extra centripetal
term of 4 m/s² for a mass offset by 1 m at 2 rad/s. Run
`python3 -m pytest tests/unit/engines/mujoco/test_task_space_acceleration.py`.
On a gravity-free hinge with radius $r$ from pivot to frame origin, the
world radial and tangential components must be $-r\omega^2$ and
$r\ddot q$ respectively, including zero at the pivot. This comparison
uses instantaneous native joint acceleration with no fitted parameters.

Run `python3 -m pytest -q tests/unit/engines/physics_engines/mujoco/mujoco_humanoid_golf/test_point_response.py`.
A damped two-hinge chain has an offset site and nonzero velocity. Compare
drift and loaded acceleration with native site acceleration corrected for
MuJoCo's gravity convention. Central differences use the repository's
`EPSILON_FINITE_DIFF_JACOBIAN` for the probe and absolute error bound.
Count position and point Jacobian evaluations across queries. Reuse after
mutation and free-space solves under contact or equality must fail.
This fixture establishes no empirical threshold or real-swing calibration.

## Sharing a Clubhead Point Between Analyzers

Construct one `PointResponse` for the clubhead offset. Pass it to
`MuJoCoInducedAccelerationAnalyzer.compute_point_authority` and
`ManipulabilityAnalyzer.compute_point_metrics` on the same model and data.
Check `status` first. Both methods reject unsupported, foreign and stale
states. Rebuild after advancing the simulation. Returned metrics describe
only the captured instant.

For #17549, each column of $B$ maps a unit torque (N·m) to generalized
loads. The [directional authority calculation](directional_authority.md)
uses $G=JM^{-1}B$ with a unit world direction and one torque interval
per axis. The kinematic ellipsoids use $JJ^T$ and the same world point
as their center. At zero offset, compare against the original body
metrics and induced acceleration at the body origin. At zero applied
torque the latter includes passive effects in its velocity residual.

To check a range of torques $U$ at this state, supply `linearity_breakdowns`
with load columns $BU$, independently observed world accelerations and an
absolute tolerance in m/s². It returns the zero-based indices where
$\|a_i-a_0-G u_i\|_2$ exceeds that tolerance. The synthetic test above
checks four loads and injects two discrepancies. A hinge aligned with
a coordinate axis gave a lateral residual of $2.6\times10^{-17}$ m/s²
against zero in the legacy comparison. The parity fixture uses an oblique
hinge so all three components support relative comparisons. No real-swing
range or contact behavior can be inferred from these probes.
