# Swing Variation Realizability and Torque Scaling

## Solver Evidence

Use `swing_comparison.variation_gates.check_realizability` on a loaded solver
bundle. Record its `content_sha256()` with the residuals at solve time. Supply
that stored digest, one `Residuals` per sample in order, and `PhysicsLimits`
calibrated for the same model. The digest identifies the trajectory. It cannot
authenticate the producer or prove that the residuals were computed correctly.

The solver supplies nonnegative maxima for each frame in consistent SI frames.

| Gate | Quantity compared to its inclusive limit |
| --- | --- |
| Shaft | Maximum absolute passive joint equation residual (N m) |
| Grip | Maximum distance between corresponding grip anchors (m) |
| Contact | Maximum of zero, tension and excess tangential force over the Coulomb limit across contacts (N) |
| Momentum | Norms of external force minus linear momentum rate (N) and external moment minus angular momentum rate (N m) about a common fixed world origin |
| Joint | Each body coordinate against its own lower and upper bounds (m or rad in bundle order) |
| Strength | Absolute joint torque against its positive capacity (N m in actuator order) |

Missing frames, invalid limits, unloaded samples and fixture inputs raise
`ValueError`. Each failed check returns a zero-based sample index and gate name.
An empty tuple means only that the supplied checks passed at sampled times.
Keep the original validity badge and load-sharing attribution. Neither continuous
feasibility nor a particular golfer's strength follows from these checks.

## Comparing Torques

`torque_scaling(baseline, variant, gravity_nm)` reports the ratio of absolute
peak torques per actuator. A baseline peak at or below 1e-9 N m gives a null
ratio (display as “n/a”). Runs must share the baseline, source, shaft model and
channel dimensions. Preserve the fixture watermark for synthetic comparisons.

A reference requires both requested arc scales to equal one, identical sampled
body coordinates and top index, matching phases and uniform elapsed-time
scaling (relative tolerance 1e-9, absolute 1e-12 on normalized axes). Shaft
positions and the geometric impact sample may differ even on the same
prescribed path. Divide baseline duration by variant duration for α.
Apply `α² (τ − g) + g` to each signed baseline torque using the corresponding
gravity torque before taking absolute peaks. When α = 1 use the original
torque directly. Subtracting and re-adding 2000 N m of gravity to a
4e-8 N m signal gave a spurious peak ratio of 1.00000079. Deviation is the measured peak
minus that reference peak in N m. Without gravity or matching paths, only
measured ratios are available. Elasticity, damping and load redistribution
can change the observed peaks even when the body path is unchanged.

Run `python3 -m pytest tests/unit/swing_comparison/test_variation_gates.py`.
The synthetic double-tempo case gives a measured peak of 11 N m and a
reference peak of 10 N m. An early strength violation once hid a missing
capacity during iteration. Dimensions are now checked before comparisons.
