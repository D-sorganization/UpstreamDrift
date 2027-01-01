# Bilateral Grip Frame Refit

Run `biomechanics.grip_refit.refit_study` after WP2 (#17982). Supply an
independent address calibration of hand poses in club coordinates, a uniformly
sampled N × D joint trajectory in radians, the trail side, an impact index
and a frame-local forward kinematics function. For each hand use the mean
translation and chordal mean rotation at address. Reject orientations at
least 90° from their mean. Fit these frames once, before any solver run.

Return `GripObservation` from FK with left then right physical hand poses
(club-from-hand 4 × 4 matrices in metres), wrist angles in the
[WP2 convention](../motion_pipeline/rw3_wrist.md), and clubhead translation
and principal rotation errors against the same targets (m and rad).
Use calibrated frames and the flexible-shaft model. Do not infer anatomical
pronation from club pose alone.

Sparse least squares minimizes the sum over all frames of

- squared change from the seed in radians and WP2 C2 penalties for both hands
- squared head errors normalized by 5 mm and 1°
- squared hand separation and geodesic rotation from the address fit,
  normalized by 3 mm and 3°, scaled on the trail side by relative stiffness
- WDev² plus the roll weight times pro_sup², in radians
- the smoothing weight times the squared second differences of all joint
  columns, without extending either end of the trajectory.

The default relative trail stiffness, roll weight and smoothing weight are
1, 0.25 and 1. They are engineering study settings, without subject calibration.
Three fresh solves from the same seed respectively remove trail spring cost,
equalize roll and deviation weights, and remove smoothing. Never compare costs
computed with different weights as a common score. All four fits use the same
raw WP2 checks at every frame and the same inclusive impact bounds. Only the
full fit can qualify for WP4. Solver convergence alone carries no verdict.

Reproduce with `python3 -m pytest tests/unit/biomechanics/test_grip_refit.py`.
The 654-frame synthetic case injects an endpoint failure. A rotation vector
norm initially rejected exactly 3° by one floating-point step. Using the
rotation magnitude directly preserves the tested boundary without slack.
This kinematic study gives no forward-dynamics or subject-specific guarantee.
