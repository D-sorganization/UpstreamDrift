# Paired Torque-Pulse Sensitivity of Impact Speed

For #17551, `mujoco_paired_centered_sensitivity` estimates how much a short
torque pulse at one joint changes clubhead speed at impact. It runs the swing
twice from one baseline, with a pulse of $+a$ and of $-a$, and returns

$$S_j = \frac{v^+ - v^-}{u^+ - u^-}$$

in m/s per N·m (per N on a slide joint) for the declared pulse width. Halving
the width roughly halves $S_j$, so compare joints at the same width only.

## Calculation

- **Speed.** The norm of the world linear velocity of the club body origin.
  `mj_objectVelocity` returns rotation first and translation second.
- **Impact.** The origin crossing the ball plane, found again for each run.
  Time and speed are interpolated linearly between the two samples around the
  plane. A sample exactly on the plane is an impact; starting on it is not.
- **Pulse.** Amplitude is torque at the joint. Actuator gain and gear are
  divided out. Steps partly inside the pulse window get a proportional share,
  so the impulse is amplitude times width for any time step.
- **Limits.** $u^+$ and $u^-$ are the torques MuJoCo delivers after its control,
  actuator force and joint force limits, measured at the baseline state.
  `FULL_CAPACITY` refuses a clipped pulse. `AVAILABLE_MARGIN` accepts it and
  divides by the delivered span. If one side has no room, $S_j$ is a one-sided
  difference. If neither has, the status is `no_available_margin`.
- **Convergence.** Two estimates agree when they differ by at most the declared
  tolerance times the larger magnitude. Magnitudes below
  `SENSITIVITY_SCALE_FLOOR` (1e-6 m/s per N·m) count as zero.

## Limits of Use

The controls are replayed open loop from constant baseline values. Only torque
motors on hinge or slide joints are accepted; servos and muscles are refused.
A run whose contact pairs differ from the baseline is excluded, not corrected.
Recorded swings must pass `real_swing_ancestor_check` so that no run starts
before the thresholds are confirmed as preregistered.

## Synthetic Verification

Run `python3 -m pytest -q tests/unit/engines/mujoco/test_torque_pulse_physics_17551.py`.
A weightless rod at 4 rad/s and 0.5 m must arrive at 2 m/s after $\pi/8$ s, and
$S_j$ must equal radius times width over inertia at four time steps. These
checks establish no result for a real swing.
