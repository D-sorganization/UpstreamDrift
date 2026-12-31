# M1 Serial Swing and Gradient Benchmark

**Inertia unqualified.** WP4 of #18196 measures one synthetic initial-value
problem. These timings include Python adapters, validation and integration.
They cannot establish a real-time guarantee, a full-body speedup or the
accuracy of a golfer model. See [reduction assumptions](m1_reduction.md)
and the [matched MuJoCo fixture](m1_matched_fixture.md).

## Problem and Equivalence

Use the two locked links and projected gravity from the nonplanar WP2
export. Apply the following analytic drive, independent of the input
amplitudes. Time t runs from 0 to 0.6 s. Angles increase counterclockwise
from down, and the two hinge coordinates are relative.

- x = 0.09 sin(4t) m, y = 0.04 sin(5t + 0.3) m and
  β = 0.3 sin(3t − 0.6) rad. Differentiate each twice analytically.
- Initial angles are (−1.1, −0.6) rad and rates (1.0, 0.2) rad/s.
- τ = (A cos(4t), B sin(6t + 0.5)), with (A, B) = (8.0, −1.2) N m.
- A swing returns all 97 nodes of 96 equal classical RK4 steps.
  All engines use the same RK4 helper and call the hub function at every
  stage. MuJoCo uses the prescribed-motion free block from WP3.
- One gradient is the two partials of terminal absolute club angle
  β + q₁ + q₂ with respect to A and B, in rad/(N m). M1 and MuJoCo use
  central differences with a 10⁻⁵ N m increment, four complete swings per
  gradient. There is no fitting or optimization.

The optional Pinocchio chain uses X and Y slides, a rotating carrier and
two Z hinges. As in MuJoCo, prescribe the carrier and solve only the free
rows. At the solved acceleration evaluate the recursive Newton–Euler
derivatives of F(q,v,a) = M(q)a + b(q,v) with hub motion held fixed.
For damping D, the free acceleration Jacobian is
J = −Mqq⁻¹ [Fq, Fv + D] and torque gain G = Mqq⁻¹. Include the
configuration derivative of inertia by evaluating at the actual acceleration.
Propagate the 4 × 2 state sensitivity S from zero at the same RK4 stages.
Its top derivative rows are its velocity rows. Its bottom derivative rows
are JS + G diag(cos(4t), sin(6t + 0.5)). Sum the terminal angle rows.
This gradient uses one augmented integration. MJX is outside the serial CPU
workload.

## Accuracy Before Timing

Compare every state node with an untimed MuJoCo DOP853 reference
(relative tolerance 10⁻¹¹ and absolute tolerance 10⁻¹³). Require maximum
absolute angle and rate errors below 10⁻⁵ rad and 10⁻⁴ rad/s. A two-step
trial gave errors of 0.260 rad and 2.71 rad/s and was rejected. At 96
steps each engine reached 2.43 × 10⁻⁷ rad and 1.26 × 10⁻⁶ rad/s.
Each gradient component must agree with MuJoCo central differences to
10⁻⁷ rad/(N m). The measured gradient was (0.12421274, 0.02488081)
rad/(N m) to eight decimal places for all three engines. This checks
numerical agreement on identical links only.

## Observed Wall Times

The [raw timing record](m1_benchmark.json) contains all samples and separate
run summaries. The figures below pool four runs of 30 repeats each, in
milliseconds. Quantiles use linear interpolation. No outliers were removed.

| Engine | Swing Median | Swing p99 | Gradient Median | Gradient p99 |
| --- | ---: | ---: | ---: | ---: |
| M1 | 10.836 | 33.438 | 45.044 | 156.083 |
| MuJoCo | 29.571 | 151.943 | 122.661 | 319.688 |
| Pinocchio | 27.711 | 72.465 | 54.767 | 151.591 |

M1 had the lowest median on this workload. Pinocchio had the lowest
observed gradient p99. The distributions had long tails. For example,
MuJoCo gradient p99 ranged from 174.14 to 416.48 ms across runs.
The p99 estimates rely on very few observations, especially per run.
Shared-host scheduling and differences in Python validation and allocation
are included. The results apply to these serial adapters and this machine.

### Setup and Warm-Up

Common source generation and extraction took 7.584 ms once. The table
reports medians in milliseconds over four fresh instances per engine after
the untimed accuracy checks. Setup excludes compilation. MuJoCo compilation
measures MJCF parsing and model creation. M1 and Pinocchio have no separate
compilation phase here. Imports and reference integration are outside the
sample windows. Each warm-up includes one full invocation of each operation.

| Engine | Setup | Compile | Swing Warm-Up | Gradient Warm-Up |
| --- | ---: | ---: | ---: | ---: |
| M1 | 0.375 | — | 10.785 | 40.611 |
| MuJoCo | 1.637 | 2.891 | 33.016 | 133.905 |
| Pinocchio | 6.050 | — | 24.137 | 58.513 |

## Reproduction

Measured on 2026-12-31 in one Linux process pinned to logical CPU 0 on
an AMD EPYC 9V74, Python 3.12.14, NumPy 2.2.6, SciPy 1.15.3, MuJoCo
3.8.0 and Pinocchio 4.1.0. Use the repository dev lock and the optional
`pin` distribution for the analytic comparison. The command without
`--include-pin` runs the two primary engines. Select an available CPU
on machines where CPU 0 is inaccessible.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0 python3 -m src.engines.pendulum_models.python.double_pendulum_model.m1.benchmark --include-pin
python3 -m pytest tests/engines/pendulum_models/python/double_pendulum_model/test_m1_benchmark.py
```

The driver uses `perf_counter_ns`, rotates which engine goes first and
alternates the order of swings and gradients. It writes a fresh result to
stdout. Repeated timings will vary. Tests recompute the checked record's
statistics, compare trajectories and gradients, and exercise the accuracy
guard without imposing timing thresholds. The prescribed hub cannot respond
to changes in drive or club properties. Flex, out-of-plane motion, ground
reaction, two-hand internal loads and proximal feedback remain absent.
