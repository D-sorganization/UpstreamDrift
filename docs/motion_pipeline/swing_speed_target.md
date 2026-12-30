# Flexible-Shaft Speed Targeting

Use [target_speed](../../src/shared/python/swing_comparison/speed_target.py)
to choose a body tempo multiplier for one fixed path. The default target is
125 mph. Supply a positive, increasing tempo bracket and the integration
timestep in seconds.

## Replay Contract

The caller supplies `replay(tempo_scale, timestep_s)`. For each trial, prescribe
the body motion at scaled time, solve the passive flexible shaft from consistent
initial conditions and detect geometric impact again. Return a v1 bundle with
the clubhead speed immediately before contact. The baseline, shaft model,
arc scale and source must stay fixed. A missed impact or an unstable solve
must raise or return a failed bundle. Measured captures cannot stand in for
replays. A fixture retains its synthetic label.

## Search and Acceptance

For tempo multiplier `a` and timestep `h`, the residual is
`r(a,h) = achieved_chs_mph(a,h) - target_chs_mph`. Brent's method requires
a sign change or a zero at a bracket endpoint. The search stores scalar
speeds and never extrapolates. A sign change across a discontinuity can
converge in tempo while missing the target, so the speed is checked separately.

Replay at the chosen tempo with timestep `h/2`. Both speeds must be within
0.1 mph of the target and within 0.1 mph of each other. Use the returned
fine bundle for comparison. The check measures sensitivity to one refinement.
It cannot establish that the provider detected contact correctly or that
every possible tempo within the bracket is physically feasible.

## Reproduction

Run `python -m pytest tests/unit/swing_comparison/test_speed_target.py`.
For the synthetic response `75 + 32*a² + 40*h` in mph and `h = 0.002` s,
the expected root is `sqrt((125 - 75 - 0.08)/32)`. The refined trial
gives 124.96 mph. This tests the search independently of the live replay
provider tracked in #17874.
