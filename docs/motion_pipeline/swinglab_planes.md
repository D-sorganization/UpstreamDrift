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
above 1e-6 per metre, sine of the included angle above 1e-6, and all three
successive turns agreeing with the normal. Otherwise derivatives remain
available with a null normal. These numerical guards do not establish sensor
accuracy. This single-track estimate has no shaft or hub measurement.

## Reproduction

Run `node --test tests/unit/motion_capture/swinglab_planes.test.mjs`.
Synthetic cases cover inclined paths, time scaling, perpendicular error, gaps,
degeneracy and direction reversal. A magnitude-only curvature check initially
accepted a window straddling an inflection. The turn agreement check rejects it.
