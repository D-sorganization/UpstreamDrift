# M1 Matched Fixture and Reduction Errors

**Inertia unqualified.** This WP3 record for #18196 separates an algebra
check on identical two-link models from the error introduced by reducing
a [synthetic articulated source](m1_reduction.md). The prescribed hub
cannot react to a changed club or torque. Out-of-plane dynamics, two-hand
internal loads, ground reaction, flex and proximal feedback are absent.

## Matched Two-Link Algebra

The independent MuJoCo fixture uses world x right, y up, +Z hinges and
projected gravity along −y. Two slides and a rotation carry the prescribed
hub. The shoulder and wrist are relative hinges with viscous damping.
Both link COMs lie on local −y. Only the central Z inertia enters planar
motion. The carrier's unit mass and inertia affect the reaction rows alone.

At every evaluation set the complete position and velocity, and supply
acceleration (p″x, p″y, β″, 0, 0) to MuJoCo inverse dynamics. Its last
two efforts b include all hub, gravity, velocity and damping loads. Solve
the free 2 × 2 block Mqq q″ = τ − b from MuJoCo's dense inertia. The
carrier never integrates or tracks a target through a penalty servo.

The test compares this solution with the existing
[WP1 equations](planar_hub_dynamics.md) at 13 states, two parameter sets
(default and extracted), and four hub conditions (stationary, translation,
rotation without translational acceleration, combined). Input torques are
(5.3, −1.2) N m. For each component require |Δa| ≤ 10⁻¹⁰ rad/s² +
10⁻⁸ |a MuJoCo|. In 104 comparisons with MuJoCo 3.8.0 the largest
absolute differences were 1.78 × 10⁻¹⁴ and 4.27 × 10⁻¹⁴ rad/s²
(shoulder and wrist). This tests algebra only.

## Synthetic Reduction Errors

Use all 13 samples of the WP2 closed chain with its moving elbow and tilt.
For each full-model q, v, a use MuJoCo inverse dynamics to get the required
shoulder and wrist hinge efforts τs. Positive hinge axes must have positive
dot product with the plane normal and intersect their respective sites to
within 10⁻⁹ m. Checking the lead body group alone once admitted the elbow
in place of the shoulder. A regression test now exercises that case.

Both source arms follow compatible prescribed angles. Across the 13 samples
the maximum second-grip position mismatch was 2.23 × 10⁻¹⁶ m or less.
The largest difference between MuJoCo inverse effort and unconstrained
recursive Newton–Euler effort was below 3 × 10⁻¹² in SI generalized-force
units. This trajectory therefore exercises loop geometry with negligible
constraint loading. It cannot quantify the loss of internal grip forces.

The comparison assigns those scalar efforts directly to the two M1 joints.
This explicit convention omits elbow work and the second grip. Project the
site motion to get q, q′ and q″ in the M1 coordinates. Torque residual is
M1 inverse effort at that state minus τs. One-step acceleration error is
the M1 forward acceleration under τs minus projected q″ at the same instant,
resetting to the source at every sample. There is no accumulated integration,
fit or feedback-assisted tracking. Inverse replay is a consistency check.
It provides no evidence of physical accuracy.

| Quantity | Shoulder RMS | Wrist RMS | Shoulder Max Absolute | Wrist Max Absolute |
| --- | ---: | ---: | ---: | ---: |
| Torque residual (N m) | 0.639869 | 0.228736 | 1.318454 | 0.481058 |
| One-step acceleration error (rad/s²) | 0.594378 | 1.108951 | 1.152654 | 2.139414 |

The signed tip distance to the fitted plane has RMS 0.044703 m and maximum
absolute value 0.076159 m. The [JSON record](../../tests/engines/pendulum_models/python/double_pendulum_model/m1_reduction_report.json)
contains signed samples, times and SHA-256 hashes of the source and WP2 export.
All summaries weight samples equally. There are no acceptance thresholds for
these reduction errors.

## Reproduction

Use the pinned environment described in [WP2](m1_reduction.md). The first
command writes the report to stdout. Tests regenerate it, check matched
motion and repeat the source comparison with tilt and elbow motion removed.

```sh
python3 -m src.engines.pendulum_models.python.double_pendulum_model.m1.report
python3 -m pytest tests/engines/pendulum_models/python/double_pendulum_model/test_m1_matched.py
```
