# Local Delivery Jacobian Around a Qualified Anchor

Calculation reference for `src/shared/python/perturbation/local_jacobian.py`
(#16159 P1, first bullet). Settings: `src/config/perturbation_local_jacobian.json`.

## What It Computes

For one cold-replay-qualified anchor, the slope of each row output (the
delivery/impact state, the constraint margins or the deterministic flight
outputs) with respect to each phase-local normalized torque coefficient. P1's
null-space constrained planner consumes this Jacobian; it does not estimate it.

## Inputs and Assumptions

- `swing-perturbation-dataset-v1` rows. Only accepted rows at a native-replay
  evidence level (`training_eligible_rows`) are used. Rejected and synthetic
  rows stay in the dataset but never shape a slope.
- Exactly one accepted baseline (all-zero `control_delta`) and, per coefficient
  `k`, exactly one accepted `+h` row and one accepted `-h` row in which only
  `control_delta[k]` is non-zero (one-at-a-time). Rows that move several
  coefficients at once are ignored. A missing or duplicate row fails closed.
- Every row used shares the anchor pin (anchor, commit, model hash, basis,
  engine, capability), the coefficient order, and the feature names and units.
- The step is `control_delta[k]`, in phase-local normalized coefficient units,
  so `J` is in feature units per normalized coefficient.

## Equations

With `a = h+ > 0`, `b = -h- > 0`, `d+ = f+ - f0` and `d- = f- - f0`:

```text
J[:, k] = (b**2 d+ - a**2 d-) / (a b (a + b))
```

This is the second-order central difference at unequal steps. It is exact for a
response that is quadratic in `h`, and it reduces to `(f+ - f-) / (2h)` when
`a = b = h`.

Linear-support diagnostic, per feature and coefficient:

```text
s+ = d+ / a,  s- = -d- / b
relative_asymmetry = |s+ - s-| / max(|s+|, |s-|, slope_floor)   (0 when s+ = s-)
```

Coefficient `k` is inside linear support when every feature satisfies
`relative_asymmetry <= max_relative_asymmetry`. `require_linear_support()`
raises for any coefficient outside it, so a planner abstains instead of
extrapolating a curved response (panel rule: abstain outside validated support).

## Settings

| Setting                  | Value                                         | Status                                   |
| ------------------------ | --------------------------------------------- | ---------------------------------------- |
| `max_relative_asymmetry` | 0.1                                           | Provisional placeholder, no cited source |
| `slope_floor`            | 1e-9 feature units per normalized coefficient | Provisional placeholder                  |

Both are `provisional` until the first native-replay wave measures the curvature
of a real anchor. Every estimate carries `bounds_status`.

## Numerical Method and Range

The implementation evaluates the equivalent formula
`(b s+ + a s-) / (a + b)`. It converts the finite binary64 samples, signed
steps and slope floor to exact fractions before subtraction, weighting and
division. It rounds each final derivative and relative asymmetry to binary64
once. A zero denominator in the asymmetry formula means both slopes and the
floor are zero, so the gap is zero. A derivative or gap that overflows or loses
a nonzero value to underflow raises `LocalJacobianError` with the coefficient
name before the planner can read a support flag.

The original cubic denominator vanished for an identity response at
`h = 1e-120`, yielding NaN derivatives with both coefficients marked supported.
At `h = 1e120` the products overflowed. The tests below reproduce both cases,
unequal steps and opposite one-sided slopes of magnitude `1e308`. The exact
arithmetic applies only to the small signed wave. It cannot restore differences
already rounded away in the source samples or establish native replay fidelity.

## Acceptance Criteria (Tests)

`tests/unit/perturbation/test_local_jacobian_16159.py`:

- an exactly linear response is recovered to 1e-12;
- a quadratic response is recovered to 1e-10 at unequal `+h` / `-h` steps;
- strong curvature in one coefficient marks only that coefficient outside
  support, and `require_linear_support()` names it;
- missing or duplicate baselines and signed pairs, mixed anchors, mixed
  coefficient orders, mismatched or empty features, and bad arguments all
  fail closed, also under `python -O`.

## Limitations

- Two probes per coefficient give one curvature estimate. They cannot tell a
  cubic response from noise, and they detect no interaction between coefficients.
- Motion-feature Jacobians need motion features in the row schema. Today the
  rows carry impact state, constraint margins and flight outputs only.
- An estimate is only as good as the replay behind each row: the anchor's cold
  open-loop qualification (#14917 / #14918) is an input, not something this
  module checks.

## Reproduction

```bash
python3 -m pytest tests/unit/perturbation/test_local_jacobian_16159.py -q
python3 -O -m pytest tests/unit/perturbation/test_local_jacobian_16159.py -q
```
