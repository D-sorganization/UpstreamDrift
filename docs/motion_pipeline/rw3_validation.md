# Held-Out RW3 Validation

Use registered, unmodified twelve-sensor trajectories, independent static trials
and the [paired grip calibration](rw3_grip.md). In the MuJoCo engine package run

```python
from src.engines.physics_engines.mujoco.python.rw3_validation import Trunk, validate

trunk = Trunk(pelvis0, upper0, pelvis_lateral, ub3_m, ub4_m)
report = validate(swings=trials, mask={"LHand"}, direct_deg=angles_by_id,
                  trunk=trunk, fit=refit, cutoff_hz=8, static_errors_deg=errors)
```

Run again with an empty mask and each sensor family. Each fold leaves one swing
out of training. Only raw, visible test poses reach the fitter. No test mounts,
metadata, wrist points or knuckles travel with them. Check acquisition provenance
separately since renamed exact duplicates are detectable but overlapping clips may escape.

## Attribution

Supply a fresh, stateless `refit(training, test, relax_frames, weight)` callback.
Use training only for tuning. For frame i, `test.objective(ik, static, i, cov)(q)`
returns WP-3 residuals and derivatives with all six rows per hidden sensor removed.
Scale both by √weight before appending grip priors. Return `Prediction` with fitted
angles B, angles reconstructed from projected sites C, all predicted sensor rotations
in sorted order, and minimum signed joint clearance per frame. Use the same clock
and convention for direct A, B and C in `ANGLES` order, flexion and radial positive.

1. Compare wrapped AB, AC and BC in degrees and principal SO(3) errors per sensor.
   X is the change since neutral in horizontal upper minus pelvis heading around
   world +Z. Rotate local ub4−ub3 by UprBody and the local lateral by Pelvis.
   Confirm a transverse pair in metres. LAC and RAC never define this turn.
2. Relax limits only at baseline margins ≤2°. Record the chosen expansion.
3. Repeat that refit at 0.1× and 10× sensor weight. Keep all four results.
4. Compare each p95 absolute error with independent paired static discrepancies
   in `CHANNELS` order. Pass through static p95, review through twice that, fail
   above. Inspect the floor itself. The 5/10° wrists, 3/6° X, 2° clubface and
   5° orientation checks are separate advisories. Worst is per baseline metric.

World angular rate differences use SO(3) increments then one common fourth-order
forward/backward Butterworth filter, equivalent to filtering both before subtraction.
Even padding reduced synthetic 40 Hz edge leakage at 8 Hz from 44 to <0.1°/s.
Avoid aliased motion. Near-zero seeds stalled bounded refits, so wrist seeds below
1e−7 rad in norm start at zero. Reproduce with
`python3 -m pytest tests/unit/engines/mujoco/test_rw3_*.py`.
These synthetic IK checks establish neither anatomical accuracy nor dynamic fidelity.
