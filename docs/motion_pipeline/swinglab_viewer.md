# SwingLab Viewer

An offline WebGL page for recorded swings: one HTML file, no server, no network.
Build it from the repository root, then open or share only the resulting file:

```bash
node src/motion_capture/swinglab_viewer/build.mjs SwingLab_Viewer.html
```

The [RW3 viewer](rw3_quickstart.md) remains the tool for channel plots, statistics
and CSV export. Both read files with the same parser.

## Reading a Swing

- Open or drop an `.rw3` file with X, Y, Z channels and known units. A failed import
  keeps the previous swing on screen.
- Drag to orbit and scroll to zoom. The vertical axis is assumed to be +Z.
- Hover a trace or the status rail to see the frame, time, position or gap.

## Course Backdrops

The **Backdrop** selector switches between **Studio Dark** (default), **Studio Light**
and **Parkland Fairway** without reloading. Parkland Fairway is a lightweight procedural
environment — an equirectangular sky dome with a distant tree line, a mowed-stripe fairway
plane and a green with flag at the horizon — built from synthetic canvas textures, with no
network or private capture data. The choice persists in `localStorage`
(`swinglab.backdrop.v1`) and is restored on the next open; an unreadable stored value
falls back to Studio Dark.

## Gaps Are Never Drawn as Measured

A trace ends at a missing frame and a new one starts at the next measured frame. A
joint without a position is hidden, with every bone that needs it.

| Rail Color    | Meaning                                                             |
| ------------- | ------------------------------------------------------------------- |
| Green         | Every selected joint was measured                                   |
| Amber stripes | A gap of 1 to 5 frames, filled by interpolation                     |
| Red           | A longer gap, a gap at either end, or a short gap that was not safe |

The rail shows the worst joint unless one is selected. **Next gap** jumps to the next
break and wraps to the first.

## Short-Gap Interpolation

`gap_fill.mjs` fills gaps of 1 to 5 frames. Filled spans are drawn as separate amber
lines and amber joints, and hover text calls them interpolated.

- **Method:** a cubic Hermite curve through the frames beside the gap. End slopes are
  second-order one-sided differences, shortened to three chords at most to bound any
  overshoot. A club pose uses the same cubic on the rotation vector from the
  frame before the gap, then rebuilds the hosel from the rigid shape.
- **Refused:** no recorded sample rate; fewer than two measured frames beside the gap;
  more than 75 m/s for the club, 20 m/s for the body or 80 rad/s of club rotation; a
  loss of at least 15% starting at or above 20 m/s, treated as impact; or a velocity
  across the gap that does not fit those beside it. Hover text gives the reason.
- **Confidence:** 1 for a measured point, or the share of agreeing markers for a club
  pose. It falls with distance from a measurement. It is a display weight, not a
  probability.
- **Limitation:** the limits are engineering defaults, checked on synthetic paths only.

## Rigid Club Fit

`rigid_fit.mjs` turns labelled club markers into one club pose per frame.

- **Club frame:** origin at the grip marker, +Z to the hosel marker, +X to the marker
  farthest off the shaft. Lengths are metres.
- **Calibration:** the mean shape over at least 10 frames that contain every marker,
  aligned by least squares. It is refused when the RMS spread or the change in
  grip-to-hosel length exceeds 10 mm, or when the markers are collinear.
- **Fit:** the Kabsch least-squares rotation, solved in Horn's quaternion form, on the
  largest set of markers that agree within 10 mm. The set needs three markers, one of
  them at least 10 mm off the line of the others, and most of the visible markers.
- **Result:** the grip and hosel come from the calibrated shape, so their distance is
  constant. A lost or displaced head marker is left out. It never shifts an average.
- **Limitation:** a shaft bends. When the head leaves the rigid shape by more than the
  tolerance, the frame has no pose (`NOT_RIGID`). The 10 mm values are engineering
  defaults, checked on synthetic data only and not calibrated against a recorded club.

## Biomechanics and Evidence

Expand **Biomechanics and Evidence** and scrub the recording. The panel
replaces unsupported values with a reason. It never fills a gap or uses
the playback clock for timing.

- **PRIOR_DRIVEN** angles assume a Z-up recording with +X toward the ball.
  They assume each sensor points forward along local X and left along
  local Y. These are estimates, since RW3 does not certify anatomical calibration.
- **CONSTRAINED** quantities use observed geometry or rotation increments.
  Sensor noise and sampling rate still affect them.
- **UNOBSERVABLE** means the numeric value is absent. Duplicate channel
  names suppress the entire panel.

### Angle Conventions

Each angle needs finite positions and two unit sensor axes orthogonal
within 0.001. Normalize X and form the proximal axis from the normalized
cross product of X and Y. The anterior, proximal and right axes follow
the [capture conventions](../motion_capture/swing_capture_conventions.md).
For the pelvic ZXY decomposition, tilt is positive anterior and obliquity
positive right side down. X-Factor is the signed horizontal turn from
pelvis to thorax about world +Z, without address subtraction.

Arm angles follow the ISB thoracohumeral YXY profile in
`biomechanics/joint_conventions.py`. Decompose the arm in the thorax
frame on the negative middle branch. Report plane, positive elevation
and internal rotation in degrees. Reverse plane and rotation on the left.
Suppress the triple when the plane is indeterminate. Singular tilt and
vertical lateral axes also suppress the affected readout.

### Shaft and Sequence

Shaft bend is the perpendicular distance in mm from `ShaftMid` to the
chord from `ShaftGrip` to `ShaftTip`. The projection must lie strictly
inside that chord. A single Club sensor cannot establish curvature.

For pelvis, upper body, both upper arms and club, compute the rotation
angle between adjacent frames from the trace of the relative rotation.
At a fixed sample rate its maximum also maximizes angular speed. Sort
the interval midpoints in ms from the first frame. Equal times indicate
simultaneous peaks. This covers the entire recording, including follow-through.
A missing track, inconsistent sample count, missing clock, half turn or
nonunique maximum within 1e-7 radians suppresses the sequence.

Run `node --test tests/unit/motion_capture/swinglab_metrics.test.mjs` for
analytic rotations, known offsets, tied peaks and missing evidence.
These synthetic checks do not validate a physical mounting.
