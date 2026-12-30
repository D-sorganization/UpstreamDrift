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
