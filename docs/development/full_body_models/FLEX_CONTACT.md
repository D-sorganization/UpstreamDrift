# Flexible Golfer Contact and Impulse Balance

## Native Step

Give `FlexContact(adapter, params)` a dedicated flexible
`NativeMujocoFullBodyModel` and six-axis `BushingParameters`. Set state
and joint commands on that adapter by name. Keep pelvis and shaft commands
zero. Collect one `step()` result per 0.25 ms and call `assess(steps)` on
the entire contiguous rollout. The step owns external loads and replaces
the secondary weld on every call, including after a data reset.

The primary hand carries the club in the rigid tree. At the secondary
closure sites the shared XYZ bushing law gives the hand-on-club force
and moment. Apply the reaction at the same world point on the hand,
transporting both moments to their body centres. The second wrench
reports twice the stiffness and √2 times the damping at the same state.
Only the nominal wrench drives MuJoCo implicitfast.

## Acceptance Calculation

Native collision is disabled. The adapter supplies unilateral Hunt-Crossley
forces, friction and configured spin moments. For the stacked normal site
Jacobian J and mass matrix M, the shortest elastic time scale is
`1 / sqrt(k λmax(J M⁻¹ Jᵀ))`. Require at least ten steps, including all
potential supports. This bounds elastic resolution only. Reject any
support depth or clearance over 5 mm, including the final state.

Sum each start-of-step weight and ground wrench about the fixed world
origin times the step duration. Compare each cumulative impulse with the
change in whole-body momentum from the initial state. For linear and
angular components separately, divide peak Euclidean residual by peak
cumulative impulse. Both must be at most 5%. Zero impulse requires zero
residual. Internal grip loads contribute no external impulse.

## Reproduction and Limits

Run `python -m pytest tests/unit/engines/mujoco/test_flex_contact.py`.
The 41-coordinate body has eight additional passive shaft joints.
The default four 50 kN/m supports carry only 1,000 N at 5 mm versus
1,062 N of weight. An unstabilized trial exceeded the displacement limit.
The one-second synthetic test uses 75 kN/m supports, 0.5 m/s friction
transition speed and 1% of the engineering grip stiffness. These are
fixture settings. The test solves static support and shaft equilibrium,
then drives a 0.1 rad sinusoid cubed at the spine with joint feedback.
MuJoCo 3.8.0 gave 4.524 mm peak deviation, 12.90 minimum substeps and
linear and angular errors of 0.0173% and 0.0927%. The matched swing
requires a separate controller and its own full trajectory assessment.
