# Flexible-Shaft Step Convergence

`swing_comparison.shaft_convergence.timestep_halving(club, solve, step_s)` runs a
swing at a step and at half of it, then reports whether the results depend on the
step ([#17890](https://github.com/D-sorganization/UpstreamDrift/issues/17890)).
Passing is numerical verification only. It does not validate a shaft model or show
that a golfer could make the swing.

## Criteria

| Failure | Test at the coarser step |
| --- | --- |
| `step` | `h <= 1 / (30 f_max)`, using the higher `f_max` of the two solves |
| `speed` | Pre-impact clubhead speed changes by at most 0.05 mph |
| `strain` | Peak shaft strain changes by at most 2 % of the finer result |
| `load` | Every peak joint load changes by at most 3 % of the finer result |

Every limit is inclusive. A change within a relative 1e-12 of a limit counts as on
it, so float rounding cannot fail an exact-limit result.

`CLUB_TOLERANCES` holds one independent record for `driver` and one for `iron7`.
The values come from epic #17860 and are currently equal. Never raise shaft damping
or a tolerance to make a run pass. Small changes alone are not enough: a step that
does not resolve `f_max` still fails. A solver error propagates, so a failed solve
never reads as converged.

## Connecting a Solver

`solve` takes a step in seconds and returns a `SwingOutcome`: clubhead speed (mph),
peak strain, one absolute peak load per joint (N m, fixed order) and the highest
frequency the model retains (Hz). Both runs must cover the same swing. Any engine
can supply this function. NumPy scalars are converted to Python floats before any
arithmetic.

## Reference Model

`reference_solver(club)` needs no engine. A rigid hub of inertia `I_h` turns by `θ`
and carries a clamped shaft at radius `R`. The shaft bends in the swing plane by `w`
and ends in a point head mass. With `X = R + x`, mass matrix `M`, coupling vector `r`
and `S = M − G`, the equations are

```text
(I + uᵀSu) θ̈ + rᵀü + 2 θ̇ u̇ᵀSu = τ(t)
r θ̈ + M ü + C u̇ + (K − θ̇² S) u = 0
```

`G` is the centrifugal stiffening from the axial tension, and `I` includes `I_h`.
`K` and `C` come unchanged from `FiniteElementShaftModel`, reduced to its three
lowest clamped modes. `f_max` is the highest coupled frequency at the peak hub rate.
The torque is one `sin²` pulse. Reported load is `τ − I_h θ̈`, the club's reaction
on the hub.

`generalized_alpha.integrate` solves these equations with the Chung and Hulbert
(1993) generalized-α method. The default high-frequency spectral radius is 0.8.
Newton iterations stop at a relative acceleration change of 1e-10.

Club length and head mass come from the `CLUBS` catalogue. The shaft is the generic
tapered tube from `create_standard_shaft`. Drive values are round and synthetic.
None of them describes a golfer or a capture.

## Checks

- Second-order convergence against an exact damped oscillator for four spectral radii.
- Rigid limit against the impulse solution, within 0.01 %.
- Clamped beam frequencies for a very heavy hub, within 1e-6.
- Input work against stored energy plus damping loss, within 1e-5.
- Root strain under a slow drive against the cantilever result, within 2 %.

| Club | Step (ms) | Limit (ms) | Speed change (mph) | Strain change | Load change | Result |
| --- | --- | --- | --- | --- | --- | --- |
| Driver | 0.1616 | 0.1617 | 3.7e-5 | 4.2e-7 | 8.7e-5 | Pass |
| Driver | 25 | 0.1617 | 4.3 | 0.43 % | 5.9 % | Fails step, speed, load |
| 7-iron | 0.1853 | 0.1853 | 3.8e-5 | 1.1e-6 | 1.3e-5 | Pass |
| 7-iron | 25 | 0.1852 | 3.0 | 4.4 % | 0.93 % | Fails step, speed, strain |

```bash
python3 -m pytest tests/unit/physics/test_generalized_alpha.py \
  tests/unit/physics/test_coupled_shaft.py \
  tests/unit/swing_comparison/test_shaft_convergence.py
```

## Limits

The reference omits gravity, torsion, out-of-plane bending and head inertia or
offset. Foreshortening is second order in the bend. Three retained modes set `f_max`,
so modal truncation is a separate question that step halving does not answer. No
full-body MuJoCo swing has been checked with this gate yet.
