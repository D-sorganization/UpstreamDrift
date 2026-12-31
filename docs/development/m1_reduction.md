# M1 Trajectory Reduction and Export

**Inertia unqualified.** WP2 of #18196 supplies the
[prescribed planar hub](planar_hub_dynamics.md) for teaching and exploration.
The reproducible example is an articulated synthetic source with nine
coordinates and a second grip. It has no subject calibration. No measured
trajectory, fit, tracking claim or claim about full-body accuracy follows.

## Inputs and Coordinates

Call `extract(trajectory, body_map)` in
`src.engines.pendulum_models.python.double_pendulum_model.m1.reduction`.
Pass self-contained MJCF text and MuJoCo arrays in SI and the world frame.
Supply one reference qpos of length nq, N increasing times in seconds,
N × nq qpos, N × nv qvel and N × nv qacc. Use normalized quaternions.
Supply four sites in order (hub, rigid hub-down marker, wrist and club tip).
List the lead bodies, club bodies and excluded trail bodies separately.
Every retained body must have positive mass. Other bodies drive the prescribed
hub or are omitted. No inertial parameters come from trajectory fitting.

The example sets the reference qpos to zero, so both links extend down
the world −Z axis and the elbow is straight. The source has two translations,
turn and tilt, a shoulder, elbow and wrist, and two trail joints. An equality
connects the shaft to the trail chain. Thirteen samples span 0.6 s.
`synthetic.py` defines each coordinate as A sin(ωt + δ) with analytic
derivatives. The source XML, amplitudes, frequencies and phases are public
synthetic inputs. For other sources choose and record a compatible lock pose.

## Reduction

1. Fit the fixed plane to all world tip positions by least squares (shared
   SVD fitter). Use the tip centroid as origin. Orient the unit normal n
   with its largest absolute component negative. Set x parallel to n × g,
   y = n × x. Reject an ambiguous normal, collinear points, and vanishing
   gravity projection. Keep signed distances n · (tip − origin) and their
   RMS in metres. The engine receives |g| and the inclination from vertical.
2. Hold omitted joints at the supplied reference when evaluating inertias.
   Rotate each principal COM tensor into the plane basis and translate to
   the corresponding proximal site using the shared spatial inertia
   construction. Sum the 6 × 6 matrices for lead and club separately.
   Each projected site separation defines a length L and direction e.
   Preserve mass m, longitudinal first moment mc = e · Σ mᵢrᵢ and hinge
   inertia I₀ = Σ (nᵀIᵢn + mᵢ|n × rᵢ|²). Use COM ratio c/L and effective
   central inertia I₀ − mc² in the existing solver. This discards lateral
   first moments. Require 0 < c ≤ L, positive effective inertia and a
   positive-definite mass matrix at both aligned extrema, where the
   determinant reaches its minimum. Viscous damping defaults to zero here.
3. Drop the second grip and all trail mass. Only the lead shoulder and a
   single relative wrist hinge remain. At each original state use site
   velocity Jv and acceleration Ja + J̇v. After projection, a direction
   r = (x,y) has angle atan2(x,−y), rate (r × v)/|r|² and acceleration
   (r × a − 2ω r · v)/|r|². Subtract hub from arm and arm from club.
   Angles start in [−π,π) and unwrap with motion below π per sample.
   A projected length at or below 10⁻¹² m is undefined and raises.

## Reproduction and Evidence

From the repository root with the pinned Tools dependency and dev lock installed,
run the following commands. The first command prints the export to stdout.

```sh
python3 -m src.engines.pendulum_models.python.double_pendulum_model.m1.synthetic
python3 -m pytest tests/engines/pendulum_models/python/double_pendulum_model tests/shared_contracts/test_m1_export_drift.py
```

The always-on shared contract test regenerates the export in memory and compares
it with [the complete record](../../tests/shared_contracts/fixtures/m1_synthetic.json).
The source hash covers the exact UTF-8 MJCF. The extractor revision hashes
the LF-normalized projection and reduction sources in that order. JSON uses
sorted keys, ten decimal places at most and canonical zero to absorb SVD
roundoff. Calculations use unrounded values. Drift requires investigating the
change and regenerating the record deliberately. The engine tests check locked
spatial moments, analytic rates and accelerations, angle wrapping, invalid
inputs and the excluded-mass rule.

A prescribed hub cannot respond to altered torques or club properties.
The reduction loses proximal feedback, two-hand internal loads, ground
reactions, shaft flex and out-of-plane motion. Inverse replay only checks
consistency. Sweeps and optimization warm starts remain outside this release.
