# Calibrating Backswing Travel

[calibrate_arc](../../src/shared/python/swing_comparison/arc_morph.py) takes a
v1 baseline, a direction in unwrapped body coordinates (m or rad per unit
amplitude), an amplitude bracket and two model callbacks. Use a direction
that preserves the intended swing plane. The requested scale is relative to
the supplied path. Use 0.88 for a shorter backswing or 1.12 for a longer one.

## Model Inputs

- `project(q)` closes both grips on a time-by-coordinate array. The baseline
  must already satisfy closure. Projection must preserve address and every
  sample from impact onward.
- `measure(q)` returns grip-center and clubhead positions in the same world
  frame (m) and the downswing peak order from
  [compute_kinematic_sequence](../../src/shared/python/swing_comparison/metrics.py).
  Use the baseline timestamps and event indices throughout the search.

## Calculation

Map phase linearly from zero at address to one at the top and back to zero
at impact. Keep it zero thereafter. For this coordinate `u`, add
`amplitude * direction * u³ (10 − 15u + 6u²)` to the baseline and project.
Sum Euclidean distances between consecutive projected grip centers through
the top. Brent's method solves for this sum minus the scaled baseline sum.
A sign change alone can occur across a jump, so the achieved length must
also agree within relative error 1e-8. Report clubhead travel separately.

Fit the projected correction in seconds using two quintic interpolating
splines. Clamp velocity and acceleration of the correction to zero at
address, top and impact. Verify both derivatives at each join (absolute
tolerance 1e-8), knot reproduction and projection idempotence (1e-10 in
coordinate units), and unchanged segment peak order. Add `offset(t, order)`
to the corresponding baseline position, velocity or acceleration for orders
0, 1 and 2. Use a C² baseline. Closure and arc length are sampled checks.
Recheck constraints at the replay resolution and verify clubface geometry
after passive shaft integration in #17874.

## Reproduction

Run `python3 -m pytest tests/unit/swing_comparison/test_arc_morph.py`.
The synthetic grip travels as x² and the clubhead as x. Projection splits
a unilateral displacement equally. A target ratio r therefore requires
amplitude 2(√r − 1) and produces clubhead ratio √r. A second fixture checks
a curved 3D path. Neither fixture establishes a live swing's feasibility.
