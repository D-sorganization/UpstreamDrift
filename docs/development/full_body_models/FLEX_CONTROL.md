# Joint-Only Flexible Golfer Control

## Reference Calculation

Construct `FlexControl(model_bytes, limit_nm=...)` with a flexible driver
specification and a positive joint torque cap. For each target frame pass
three complete coordinate maps to `prepare(q, v, acceleration)`. Use metres
and radians, with derivatives per second. A separate native adapter evaluates
the reference without advancing the live golfer. Both use the same unilateral
Hunt-Crossley support and regularized friction parameters.

At fixed position and velocity, required effort is
`e = M a + bias − ground`. Bias includes passive shaft effects. Ground
includes the sphere forces mapped through their world Jacobians.
Let R select the six pelvis coordinates and C select those plus the three
trunk coordinates. If the norm of e[R] is at most 1e-8, preserve a exactly.
Otherwise minimize `||e[R] + M[R,C] δ||² + 0.01 ||δ||²` by bounded linear
least squares. Each correction is within ±2 m/s² or rad/s². Recompute e
at the corrected acceleration. The residual combines numerical SI force
and moment values with unit weights. It measures unmet demand, not a
certificate of feasibility. This per-frame correction leaves the measured
pose and velocity intact and does not fit a new capture trajectory.

## Native Step

Call `drive(time_s - impact_s)` before every 0.25 ms implicitfast step.
Only actuated joints receive inverse dynamics. Each unit-gear servo adds
160 N·m/rad times position error and 8 N·m·s/rad times velocity error.
The four wrist gains fall to 25% within ±20 ms, including the endpoints.
Each loaded reference foot site still carrying load adds the joint
projection of a world-space spring (2,000 N/m) and damper (100 N·s/m)
toward its target site position and velocity. MuJoCo clips the sum via
the actuator force range. Pelvis and shaft have no actuators. For the
feedforward diagnostic use `feedback=False`. Each call replaces spatial
loads with current physical support. Apply secondary grip loads afterwards.

## Reproduction and Limits

Run `python3 -m pytest tests/unit/engines/mujoco/test_flex_control.py`.
The single-forefoot fixture projects the tilted pelvis translation axis
onto the ground normal. Assuming a vertical axis loaded both feet.

A separate MuJoCo 3.8.0 compatibility trial used the #17954 equilibrium
fixture with its 75 kN/m supports and 1% bushing, a 300 N·m cap and
`SpineInputX` offset by `0.1 sin³(2πt)` rad with analytic derivatives.
At 4,000 steps with nominal impact at 0.5 s, maximum foot deviation was
4.553 mm. Linear and angular impulse errors were 0.0263% and 0.00813%.
The limits were 5 mm and 5% respectively. Commanded pelvis and shaft
efforts stayed zero. The gains and bounds are engineering settings.
A measured swing still requires independent tracking and load validation.

## Native Escalation Ladder

`native_ladder.run_native_ladder` takes the flexible model bytes, the joint
torque cap in N·m, secondary bushing parameters, a zero-based impact index
and one SI position array per named scalar joint. Supply an aligned,
unwrapped 4 kHz reference of 3 to 40,001 frames, including the passive
shaft. Compute rates and accelerations by successive centred differences
with second-order one-sided endpoints. Each trial starts from the first
pose and rate with reset solver state. Use the controller above and the
[compliant contact step](FLEX_CONTACT.md) throughout.

1. Replay bounded inverse dynamics open loop with the stabilizer off.
2. If needed, enable native PD and stance feedback for up to 120 CPU s.
3. Check each 40-step window of the feedback trace against the same gates,
   including the final short window. Perturb feedforward torques only in
   failed windows. Replay the entire swing so errors propagate across
   boundaries. Cross-entropy search uses seed 17956, independent Gaussian
   offsets per window and actuator, initially zero mean and 5% of the cap
   in standard deviation. Each of two generations retains the best two
   of four samples to refit mean and standard deviation. Include a fresh
   zero-offset trial. Rank failures by the largest ratio to the tracking,
   contact, energy or feedback limit, flooring divisors at 1e-12 for
   ranking alone. The whole search has 600 CPU s.
4. Stop on a passing measurement or emit FAIL. Check CPU time between
   steps and after each rollout. On timeout retain completed rungs only.
   Reject direct pelvis or passive actuation, including spatial pelvis
   loads. The physical foot loads remain active.

The provisional WP4 limits are 0.05 rad RMS error across all hinges,
25 N peak absolute difference of summed normal forces at the start of
each step, and 2.5 J peak absolute energy residual. Subtract cumulative
work from the change in native kinetic plus potential energy. Evaluate
work as the dot product of step displacement and MuJoCo smooth force
plus bias and constraint force minus conservative spring force. This
includes support and bushing work. Window checks retain cumulative drift.
Use the capped feedforward effort including offsets. Subtract it from
actual actuator output for feedback. Require positive feedforward RMS
and feedback-to-feedforward RMS ratios at most 0, 0.25 and 0.5 respectively.

Run `python3 -m pytest tests/unit/engines/mujoco/test_native_ladder.py`.
The synthetic 41-coordinate address has eight additional bend coordinates.
The short fixture checks escalation and rejection of assistance. The
current split-trunk showcase has different joint names. A verified
capture-to-reference conversion and full swing validation remain open.
