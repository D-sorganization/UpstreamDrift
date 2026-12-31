# SwingLab Plane Analysis

[Plane analysis](../../src/motion_capture/swinglab_viewer/planes.mjs) consumes
one measured clubhead track from `buildTrack`. Supply the recorded sample rate in
Hz and inclusive Top and Impact frame indices. Recompute after an event edit.
The kernel has no DOM, playback clock, or rendering dependency.

```js
const track = buildTrack(parsed, clubheadLabel);
const result = analyzePlanes(track, {
  sampleRate: parsed.sampleRate,
  top,
  impact,
});
```

## Functional Swing Plane

The plane passes through the mean position in metres. One-sided Jacobi SVD
rotates the three centered position columns until orthogonal. The shortest
column gives the normal in the rotated basis and its norm divided by the square
root of the sample count gives perpendicular RMS distance in metres. Orient the
normal along the sum of consecutive centered cross products, following
`biomechanics.conventions.fit_functional_swing_plane`.

The result reports the native interval in seconds and measured count. Any gap
invalidates the fit. A separation of the two smallest singular values no greater
than one millionth of the largest, or failure to converge in 20 sweeps, leaves
the plane undetermined. This also rejects near-collinear and stationary paths.

## Instantaneous Swing Plane

A centered quadratic Savitzky–Golay fit uses five consecutive measured positions.
For sample rate f, the velocity weights are f times [-2, -1, 0, 1, 2] / 10
and the acceleration weights are f² times [2, -1, -2, -1, 2] / 7.
The first and last two frames and windows containing gaps have no derivatives.

The local osculating plane passes through the measured clubhead. Its normal
follows velocity cross acceleration. Require speed above 1e-6 m/s, curvature
above 1e-6 per metre, sine of the included angle above 1e-6, all three
successive turns agreeing with the normal, and a relative bend-to-residual gate.
Each five-point quadratic fit leaves two residual degrees of freedom per axis
(cubic `[-1, 2, 0, -2, 1]` and quartic `[1, -4, 6, -4, 1]` orthogonal basis
projections). Each frame reports `residualM` (per-axis RMS fit residual across
six degrees of freedom), `perpResidualM` (per-degree RMS residual in the four
degrees of freedom normal to `v`, the quantity the gate uses), and `bendM`
(half-window lateral deflection `2 * ||v x a|| / (||v|| * f²)`). To reject
noise-dominated transition windows without penalising along-track jerk, the
perpendicular residual is pooled across valid immediate neighbours `[i-2..i+2]`
and `bendM` must exceed `6` times that local noise floor. Otherwise derivatives,
`residualM`, `perpResidualM`, and `bendM` remain available with a null normal so
callers can explain why the plane was withheld. This single-track estimate has
no shaft or hub measurement.

## Execution-Zone Plane and Club Kinetics

`src/motion_capture/swinglab_kinetics.py` works on NaN-marked `(N, 3)` paths in
metres, with +Z up and +X toward the target. It fits only measured samples.

- **Execution zone:** the frames around a downswing seed with the clubhead below
  the grip. They run from shaft horizontal in the downswing (P6) to shaft
  horizontal in the follow-through (P8), after Kwon et al. (2012).
- **Functional plane:** the orthogonal least-squares fit above. At least two
  thirds of the window must be measured. That share is an engineering default.
  Inclination is measured from horizontal. Direction is the plane's level line
  against the target, right positive, and is `None` until the frame is confirmed.
- **Instantaneous plane:** the five-point fit and noise gates described above.
- **Club presets:** the driver, 3-wood, 7-iron and sand wedge of the club
  database. Mass, balance point and principal inertia combine the head, shaft
  and grip solids of `club_models`. They are typical values, not the player's club.

For preset mass m and balance point c, on the line from clubhead to mid-hands h
with unit vector u, the wrench the golfer applies at the hands is

- F = m (c″ + g ẑ), the net force with the weight removed
- T = I (u × u″) − (h − c) × F, the net couple

where I is the mean of the two transverse inertias. With clubhead velocity v and
plane normal n, t = v / |v| and r = n × t. The tangential, radial and normal parts
of F are its projections on t, r and n. The radial part is positive toward the
center of curvature. The three parts sum to F.

Every wrench carries the source `Derived (Club Preset)`. Limits:

- Two points fix the shaft line only. Spin about the shaft, with an axial inertia
  near 1% of the transverse one, is left out of the couple.
- The clubhead path must be at the head center and the shaft is taken as rigid.
- Ball contact is not modelled, and a five-point stencil smears the impact frames.
- No recorded force has been compared. The checks are synthetic only.

## Reproduction

Run `python3 -m pytest tests/unit/motion_capture/test_swinglab_kinetics.py` for the
exact plane, helix, force reconstruction and rigid-club wrench checks.

Run `node --test tests/unit/motion_capture/swinglab_planes.test.mjs`.
Synthetic cases cover inclined paths, time scaling, perpendicular error, gaps,
degeneracy, direction reversal, input validation edge cases, and noisy downswing
tracks (0.1 mm and 1.0 mm per-axis marker noise). A magnitude-only curvature
check initially accepted a window straddling an inflection, and pure `1e-6`
guards previously emitted noisy transition normals; the turn agreement and
relative bend-to-residual checks reject both.
