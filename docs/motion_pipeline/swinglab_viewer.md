# SwingLab Viewer

An offline WebGL page for recorded swings: one HTML file, no server, no network.
With Python and NumPy installed, build it from the repository root, then open or share only the resulting file:

```bash
node src/motion_capture/swinglab_viewer/build.mjs SwingLab_Viewer.html
```

The [RW3 viewer](rw3_quickstart.md) remains the tool for channel plots, statistics
and CSV export. Both read files with the same parser.

## Reading a Swing

- Open or drop an `.rw3` file with X, Y, Z channels and known units. A failed import
  keeps the previous swing on screen.
- Drag to orbit and scroll to zoom. Head and foot markers set Up automatically, with Y_SCREEN then +Z as fallbacks. Check Up and Target before confirming.
- Camera presets are placed from the shoulder line over the first tenth of the
  recording. **DTL** looks from the trail side, taken from the club's direction at its
  fastest. **Impact** looks at the lowest club sample. Without both upper-arm sensors
  the facing is assumed, and the camera buttons say so.
- **Traces** lists each joint. The eight hues stay at least 25 CIE76 units apart under
  simulated protan, deutan and tritan vision, with a darker set on the light backdrops. More than six traces only show a warning.
- Playback runs at 0.1× to 1×. **Hide controls** keeps over 85% of the window clear.

| Key           | Action                         |
| ------------- | ------------------------------ |
| Space         | Play or pause                  |
| Left or Right | Step one frame                 |
| R             | Reset the camera               |
| H             | Hide or show the full controls |

- Hover a trace or the status rail to see the frame, time, position or gap.

## Studio Figure

Select **L/R tint** to distinguish the left limbs (steel blue) from the right
limbs (clay). The neutral view uses a gray torso and charcoal limbs. The key
light and its shadow region cover the full measured swing, including the club.

The figure connects recorded centers. Limb widths, shoe shapes and the cap
direction are visual guides. They do not measure anatomy or gaze. Head height
is the largest simultaneous vertical head-to-foot separation divided by 7.5,
clamped to 18–27 cm. Without a positive separation the viewer uses 22 cm.
Missing endpoints hide the connecting limb. The rail remains the reference
for measurement quality.

## Course Backdrops

The **Backdrop** selector switches between **Studio Dark** (default), **Studio Light**
and **Parkland Fairway** without reloading. Parkland Fairway is a lightweight procedural
environment — an equirectangular sky dome with a distant tree line, a mowed-stripe fairway
plane and a green with flag at the horizon — built from synthetic canvas textures, with no
network or private capture data. The choice persists in `localStorage`
(`swinglab.backdrop.v1`) and is restored on the next open; an unreadable stored value
falls back to Studio Dark.

The fairway is painted behind the swing, so a club that passes below the lowest body
sensor stays visible, as it does over the studio grid
([before and after](18114/before-after.png)).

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

## RW3 Address Planes and Ground Projections

Choose Up and Target in the frame controls and select **Confirm**. Open
**Spine-axis X-Factor** and set **Address** to a zero-based frame with
measured Pelvis and UprBody positions. Top and Impact are optional for these
overlays. The inspector has separate controls for signed path and sway.

- **Address Planes** shows a vertical depth plane and a horizontal height
  plane through each address center. Teal marks the pelvis and pink the chest.
- **Ground Projections** shows a grid, a blue line parallel to the target
  through the address pelvis, vertical drops and measured trails. The gold
  segment joins both projected centers. Its length includes depth separation
  and does not measure signed sway gap.

After the frame rotation, +X points toward the target and +Z points up.
Projection keeps X and Y in metres and replaces Z with the viewer floor,
estimated from the lowest measured non-club track. This estimate can differ
from the physical ground. Missing samples break the trail and hide the
affected drop and connector. In split view the overlays follow the primary
recording only.

Verify with the synthetic demo and
`node --test tests/unit/motion_capture/swinglab_centers.test.mjs`.

## Spine-Axis X-Factor and Axial Peaks

Open the **Spine-axis X-Factor** panel. Scrub to identify the zero-based Address, Top and Impact frames in that order.
Enter them and choose the lead arm. Each imported file starts with blank inputs.
The synthetic demo uses frames 0, 131 and 172 with a left lead arm. It shows
how to read the controls. Its segment rates have no physiological meaning.

- **X-Factor** is the signed angle between the Pelvis and UprBody sensor X
  axes projected perpendicular to the line from the pelvis to the thorax.
  Positive follows the right-hand rule about that line. The viewer uses
  atan2 of the signed cross product and dot product, unwraps adjacent
  frames and subtracts the Address angle. The value follows playback.
- **Stretch** is the largest extra rotation in the direction of the Top
  separation from Top through Impact, including both endpoints. For example,
  a change from −30° to −45° gives 15° of stretch. A zero Top angle leaves
  the direction undefined. Opposite rotation earns no extra stretch.
- **Axial peaks** list the pelvis, thorax, selected upper arm and club by
  peak time. Each interval uses the rotation vector of the current sensor
  basis times the transpose of the previous basis, projected onto the
  normalized sum of the two unit spine directions. Multiply by the recorded
  sample rate to obtain degrees per second. The first largest absolute
  value retains its sign and midpoint frame. Equal frames indicate a tie.
  Zero axial motion has no peak. These are raw interval rates without smoothing.

The calculation assumes consistent sensor mounting, common position units,
uniform sampling and turns below 180° per interval. It uses the RW3 X and Y
direction cosines, accepting 0.001 drift in length and orthogonality before
reconstructing the right-handed basis. Duplicate columns, a singular projection
or a torso gap prevent continuous separation. An invalid downswing orientation
or absent clock suppresses the sequence. No interpolation or assumed playback
rate supplies missing measurements. Sensor separation is a proxy for anatomical
rotation. Noise and undersampling can change peak order.

Run `node --test tests/unit/motion_capture/swinglab_axial.test.mjs` to verify
tilt invariance, signed wrap crossings, stretch, peak timing and missing data.

## Compare Swings From One Player

For each recording, save a local JSON file like this one beside the capture.
Enter a consistent player code, the corresponding club marker name and ten
reviewed, increasing, zero-based frame indices for P1 through P10.

```json
{
  "player": "A",
  "capture": "first.rw3",
  "club": "Club",
  "pins": [0, 12, 24, 38, 49, 57, 65, 78, 91, 110]
}
```

Use two or more distinct sectioned AMM RW3 or C3D recordings. The C3D reader
requires the native adapter or ezc3d. For additional measured or derived
curves, add a `curves` object to each file. Use identical metric names with
units, such as `Wrist FE (deg)`, `Wrist RUD (deg)`, `X-Factor (deg)`,
`Pelvis (deg/s)`, `Thorax (deg/s)` or `ISP normal (N)`. Each value is an array
with one number or `null` per native frame. Check the sensor location, axis
conventions, filtering and event definitions across trials before comparing.

```bash
python3 -m src.motion_capture.swinglab_viewer.swing_variability first.json second.json --output comparison.json
```

Choose **Open comparison** in the rebuilt viewer. Select a metric and drag
the phase slider to inspect counts, mean and sample SD. The file contains
aggregate values and metric names. Keep names free of personal details.

### Calculation and Limits

- Club speed is the norm of the marker velocity in m/s, using centered
  differences and one-sided endpoints. It represents the tracked point.
- Each successive pin pair spans ten equal intervals on the 0–100% axis.
  Linear interpolation preserves gaps. At least two observations are required
  for a mean and SD (divisor n − 1). Bands show ±1 and ±2 SD.
- Noise is the pooled RMS of residuals from a quadratic five-frame
  Savitzky–Golay fit on native samples between P1 and P10. Skip incomplete
  windows. Fast motion can increase this estimate. It cannot establish how
  much variation comes from the player.
- The top five landmark differences use SD divided by the RMS of all
  available aligned values for that metric. Ties use pin number then label.
  CV is SD divided by absolute mean, unavailable at zero and unstable near
  zero. Range is maximum minus minimum.

## Checking a Capture

Open **Validation Inspector** and select a joint on the rail. The default follows
the joint with the worst gap status. The inspector counts missing XYZ positions
across all joints and frames, and counts nonfinite cells across all columns.
Playback can use a fallback rate. The inspector shows only the recorded rate.

- **Max link drift** is the largest peak-to-peak change in distance between
  connected body sensors with at least two joint observations. Club links are
  excluded. Sensor placement and joint motion can both change this distance.
- **Peak residual** uses nonnegative `Residual` samples in the file's length
  units at observed positions. A missing channel reads **Unavailable**.
- **Triad** shows the raw included angle and virtual edge lengths at the
  current frame. Following the [motion pipeline](../../src/shared/python/motion_pipeline/pose_contracts.py),
  multiply each RW3 direction column (Xx through Xz and Yx through Yz) by
  100 mm before any correction. An orange joint marks a squared length ratio
  outside 1 ± 0.0001 or an absolute dot product above 0.0001 in unit-edge
  coordinates. A zero edge has no angle. Missing channels give no verdict.

Choose perpendicular **Up** and **Target** directions from the recording setup
and click **Confirm Axes**. The blue arrow shows the target in capture coordinates.
The camera and floor keep their original orientation. Changing either direction
or opening another capture clears confirmation.

**Path** is the angle of the Club sensor's displacement from the previous to
the next frame, projected onto the horizontal plane. Positive angles run from
target toward up × target. Endpoints, gaps and zero horizontal motion have no
path. **Sway** measures Pelvis displacement along the target from frame zero
in millimetres. Both positions must be observed. These readings describe
sensor motion and require no interpolation or anatomical calibration.

Run `node --test tests/unit/motion_capture/swinglab_inspector.test.mjs` to
check the synthetic geometry, missing samples and sign conventions.

## Comparing Swings at the Same Event

Open **Event pins & ghost comparison** on a recording of at least ten frames.
Choose an event such as P4 (Top) or P7 (Impact) and drag its slider to the
observed frame. **Guide** marks an evenly spaced starting point, with no event
detection implied. **Edited** pins stay fixed while unedited guides redistribute
between them. The slider reserves one frame per intervening event to keep P1
through P10 in order. **Reset pins** restores both sets of guides.

Choose **Open ghost RW3** for a pink overlay, drawn over the solid figure. Use recordings with the same
spatial origin and axes. Set the same event on each slider, then scrub or play.
Between consecutive pins the viewer maps the fraction of the main interval to
the corresponding ghost interval and displays the nearest recorded frame.
Outside the main P1–P10 interval the ghost is hidden. A ghost joint with a short, interpolated gap is amber,
as on the main skeleton; longer dropouts stay hidden.

Frame numbers start at zero. Each time uses that recording’s sample rate
and shows **no clock** if unknown. Alignment changes only the displayed frame.
Opening another main recording clears the edits and overlay.
Changing or confirming the **Up** and **Target** axes keeps them, and turns the
ghost together with the main recording.

## Comparing Two Players Side by Side

Open the other recording with **Open ghost RW3**, or choose **Synthetic reference**
for a generated stand-in (not tour or player data). Set the P1–P10 pins on both.
**Side by side** draws Player A and the reference in two views (stacked on a tall
screen) with one camera angle, each centred on its own golfer. Clear it to return
to the overlay. Scrubbing keeps the two on the same P-to-P phase. In this mode a
file dropped on the reference view replaces the reference.

**Landmark deltas** lists Player A, the reference and A minus reference at P1–P10:

- Club sensor speed (central difference, m/s).
- X-Factor, which depends on aligned sensor mounting.
- Lead and trail wrist bend (unsigned, needs forearm and hand orientations).
- FSP inclination from horizontal, fitted from the P4 to the P7 pin and shown at
  P7. It depends on those pins and on the confirmed Up axis.
- ISP force components, unavailable until a force source exists (#17936).

A dash means the recording does not support the value. Reference files are
`.rw3` only; the browser viewer has no C3D reader yet.

## Calibrating Club Delivery

Open **Club delivery** and pause on a frame where the clubface is square to
the target. Use a recording with +Z up, a rigid Club sensor at the clubhead
and a known face loft at that frame. Select the horizontal target axis and
lead side, enter the reference loft in degrees, then choose **Use current frame**.
The synthetic demo can illustrate the controls, but has no physical calibration.
**Edit** clears the reference, as does loading another recording.

The viewer refuses calibration unless the **Up** selector reads +Z, because the
delivery math reads source coordinates.

The readings follow the scrubber. They describe that frame, without identifying
impact. Right of target is positive, as in Shot Pattern Analysis. All positions
use the recording's declared units.

- **Face angle and dynamic loft** are derived. With unit target T, up Z and
  reference loft a, the square normal is T cos(a) + Z sin(a). Store it in
  the reference Club basis and rotate it with the current Club basis.
  Face angle is atan2(right, forward) of that normal. Loft is atan2(up,
  horizontal length). A vertical normal has no face angle.
- **Club path** uses the same azimuth for the centered Club displacement.
  A horizontal displacement under 1e-8 m has no reliable heading.
- **Lead arm lag** is inferred from the angle between UprArm to Hand and
  Hand to Club on the selected side. A straight extension gives zero.
  This assumes a shoulder proxy and a hand on the grip. It cannot measure
  shaft flex or isolate a wrist joint.
- **Wrist rates** describe changes in unsigned bend between the local X
  directions of ForeArm and Hand on each side (for example, LForeArm and
  LHand). Use sensors aligned along both segments. These are sensor rates,
  not clinical flexion or deviation. Any sample outside 1° through 179°
  suppresses the rate near the parallel or antiparallel singularity.

Rates use the next minus previous bend times half the recorded sample rate
in Hz. Path and rates need three consecutive samples and a real clock.
Missing channels, gaps or degenerate vectors suppress the affected values.
The X and Y direction cosines must be unit and perpendicular within 0.001.
Normalize X, reconstruct Z from X cross Y, then Y from Z cross X.
Duplicate columns prevent calibration. No smoothing or gap filling is applied.

Run `node --test tests/unit/motion_capture/swinglab_delivery.test.mjs` to
check known yaw, pitch, both wrist rates and missing data. These synthetic
checks do not verify the mounting or reference pose in a physical capture.

The side panels open one at a time: this one, the Validation Inspector, the event pins,
the biomechanics panel or the Spine-axis X-Factor panel. On a window up to 720 pixels
wide, an open panel hides the other panels and the camera and trace options, and the
swing is drawn in the space below it. Close it to choose another panel. Only the
Validation Inspector keeps the playback options, because it needs the joint picker.

## Comparing Local Cohorts

Save a UTF-8 CSV beside the captures. Use pseudonyms and consistent, unique
marker names. Reserve `Reported · ` for imported summaries. Include units in
optional numeric headings and leave missing values blank.

```csv
file,player,group,club,Peak grip force (N)
one.rw3,P01,Low handicap,Driver,315
two.c3d,P02,Pro,Driver,
```

Run `python -m src.motion_capture.swinglab_cohort index.csv cohort.json` with
a new output name. The importer reads only under the index directory. Keep
the v1 JSON private. It includes the player, group, club, format and metrics
but omits paths and raw frames.

On phones tap **Controls**. Select **Cohort → Open JSON** (16 MiB per batch selection).
A successful import replaces the view. **Export** saves the combined data
locally. Select any pair of metrics, then tap a point to identify the capture.

- Derived marker speed is the Euclidean distance between successive measured
  positions in metres times the sample rate in Hz. Peak and mean use valid
  intervals only. Gaps are never bridged. Peaks are sensitive to tracking noise.
  Reported values come from the CSV. Positions alone cannot establish forces.
- Each complete capture contributes once, including repeats. The dashed line
  fits Y on X by least squares with an intercept. R² is Pearson r squared.
  Spearman ρ uses average tied ranks. Constant axes have undefined correlation.
- The table summarizes paired Y values by group using sample SD and linearly
  interpolated quartiles. Rings flag either coordinate outside the pooled
  quartiles by more than 1.5 IQR (at least four pairs). Flags stay in the fit.
  Counts below five trigger a caution. Mixing clubs, repeated players or small
  groups can produce misleading associations. These are descriptive estimates.

## Driver Forward Kinematics

Export the reference driver geometry from the repository root with MuJoCo installed.
Choose a new filename. Keep the SHA-256 printed by the command with the consuming
application so it can check the exact file before parsing it.

```bash
python3 -m src.engines.physics_engines.mujoco.python.swinglab_manifest driver.json
```

The offline bundle includes `loadKinematics` from `kinematics.mjs`. Code in the
same module can evaluate one complete pose with the bundled Three.js and Web Crypto.

```js
const solve = await loadKinematics(manifestText, pinnedHash);
const { bodies, frames } = solve(nativePositions);
const clubheadMetres = frames.Clubhead.slice(12, 15);
```

The `swinglab-kinematics/1` manifest records the canonical source digest and the
compiled `full_body_skinned_flex_v2` driver tree. Supply all 52 finite native
coordinates by joint name. The three pelvis translations use metres and all
remaining joints use radians. The loader rejects swapped units. Eight
coordinates describe bending about two axes on each of four shaft links.
The two femur offsets locate the hip centres relative to the pelvis.

World is body zero. Each body inherits its parent's world transform, then applies
its local translation and scalar-first quaternion. In compiled order, apply each
coordinate minus its reference along the local axis or about the local anchor.
Named frames such as Grip and Clubhead inherit their body's final transform.
Outputs are column-major 4×4 matrices in the MuJoCo world frame.

Run `python3 -m pytest tests/unit/motion_capture/test_swinglab_kinematics.py`
to compare all body and frame origins within 0.1 mm and rotation entries within
1e-10 against MuJoCo at rest and in 12 seeded poses. These are geometric tests.
The solver does not estimate missing channels, enforce grip closure or validate a
physical swing. The measured-trace viewer continues to show gaps.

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
and internal rotation in degrees. Mirror a left arm across the sagittal
plane before decomposing it, so both sides read 0° plane in abduction and
90° in forward flexion. Negating the left angles instead is 180° wrong.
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

## Export the Fitted Avatar

From the same checkout and Python environment as the kinematic manifest, run

```bash
python3 -m src.engines.physics_engines.mujoco.python.swinglab_skin avatar.glb
```

The exporter compiles the public reference driver with its default appearance.
It creates a new file and stores the SHA-256 of the exact WP1 manifest bytes in
`extras.manifest_hash`. Positions use metres. Body nodes carry world transforms
under a single Z-up to Y-up rotation for standard glTF viewers. SwingLab uses
the native transforms directly. Rigid visual meshes, including all five shaft
sections, follow their parent bodies. Only normals use mesh quantization.

For each skin vertex, keep the four largest MuJoCo weights and normalize their
sum. Each joint maps the bind point by its world matrix times its inverse bind.
Where weights were dropped, solve the reduced affine blend at q0 for the bind
point that preserves the full blend's position there. Other poses can differ.

Run `python3 -m pytest tests/unit/motion_capture/test_swinglab_skin.py` to
compare every vertex against MuJoCo's scene update. Maximum allowed errors
are 0.001 mm at q0 and 1 mm in the asymmetric pose, with RMS below 0.1 mm
and rigid shaft coordinates within 0.001 mm. These synthetic checks assess
surface geometry only. They do not validate dynamics or recorded motion.

## Coaching Guides and Notes

Open **Coaching** under **Controls** on phones. Pick a joint or enter XYZ in metres.
Choose a guide or note, optionally tag P1–P10 and select **Add at frame**.
Click the frame to return. **All frames** keeps the guide visible across playback.
**Extended line** continues one segment length beyond both points, for shaft or spine angles.
A **Shaft** plane contains the anchor, the end point and the selected target direction.

**Save JSON** before changing axes or files. **Load JSON** replaces up to 100 entries
and requires matching file contents and axes. Keep notes and capture digests private.

Convert Intel C3D positions to RW3 (+Z up, gaps and sample rate retained, no analog data).

```bash
python3 -m src.motion_capture.swinglab_coaching swing.c3d swing.rw3
```

### Load the Avatar Offline

Choose **Avatar and Fit → Open GLB**, or drop the exported GLB on the page.
**Anatomical** remains the default. Choose **Skeleton** for just the measured
centres and links. **Fitted** shows the loaded model with a persistent badge.
Without a fitted trajectory the badge reads **Fitted · Reference pose**.
The static q0 preview is centred on the first measured pelvis or, if
unavailable, the capture bounds. Fitted playback uses unshifted world
positions. A missing fitted
frame hides the avatar. An unweighted residual above 25 mm dims it. This is
a display warning, not an acceptance threshold for motion analysis.

The viewer reads only the SwingLab layout, up to 16 MB. The build embeds
the small WP1 manifest (`driver.json`, with surrounding whitespace removed)
and its SHA-256. It never embeds the GLB. At load time the viewer verifies
the exact manifest, matches the GLB pin and body order, and uses WP1 world
transforms to animate the body nodes. Other assets are rejected without
replacing the current one. The digest identifies compatible geometry. It
does not authenticate the author of a local file.

### Compare Fitted and Measured Frames

With the intended RW3 loaded, choose **Avatar and Fit → Open sidecar** or
drop a JSON file (up to 32 MB). The indicator changes from **MEASURED** to
**FITTED_CANONICAL** or **FITTED_PREVIEW**. Clear the fit to return to the
recording. Loading another capture or changing the display axes clears it too.

Use the WP3 v1.0 schema from `motion_pipeline/ik/fitted_canonical_exporter.py`.
The model pin and all 52 columns must match the embedded manifest in order.
The three translation columns of `q_rad` are metres. Use the recording's
display world (+Z up) and seconds relative to frame zero. At the recording's
sample rate each time must round to a distinct frame within WP3's six-decimal
precision. A model hash and a clock cannot identify a trial. Check the
calibration ID and recording before interpreting the overlay.

- The frame readout is the sidecar's **unweighted residual in mm**.
- Cyan points are original, valid measurements. Orange points are FK
  landmarks. Each connector length is 1,000 times the Euclidean distance
  in metres. Pelvis, upper body, head and club use Hip, Hub, Head and
  Clubhead. Arms and hands use shoulder and wrist frames. Shins and feet
  use tibia and calcaneus origins. These display comparisons omit sensor
  mounting offsets and can differ from the reported solver residual.
- Missing timestamps and masked frames hide the fitted geometry. Interpolated
  poses are labelled. Filled RW3 samples never enter a measured pair.

Run `node --test tests/unit/motion_capture/swinglab_sidecar.test.mjs` for
clock, schema, gap, provenance and distance checks.

### Preview IK in the Browser

Load a recording, check its axes, then choose **Avatar and Fit → Preview IK**.
The viewer fits the valid positions described above in the display world.
**Save JSON** writes the result locally in the same v1.0 layout under
`FITTED_PREVIEW`. Preview accepts up to 20,000 frames to stay within the
32 MB import budget. Loading a different capture cancels a pending fit.

The solver minimizes unweighted squared landmark distances using an analytic
geometric Jacobian and damped least squares (λ = 0.025). For measured
minus predicted positions r in metres, solve (JᵀJ + λ²I) Δq = Jᵀr by
Cholesky factorization. The solver limits each step to 0.15 m or rad per
coordinate and accepts only improvements. It starts at the reference
pose with measured pelvis translation when available. It allows up to
48 initial iterations, then up to six per consecutive frame.
Fewer than three observed landmarks mask that frame and reset the solver.
Masked rows carry reference coordinates and zero as placeholders.
Six iterations from rest left a 941 mm first-frame RMS on the built-in
demo. Allowing 48 on restart reduced this to 93 mm. The demo regression
requires less than 200 mm on its first frame. Synthetic tracks generated
from the pinned driver must stay below 1 mm across all 240 frames.

The displayed RMS is in millimetres. The preview omits sensor offsets,
joint limits, orientation constraints and dynamics. Several poses can
explain the same measurements. Use it for visual inspection only.

The numeric step reuses the FK workspace and its matrix and vector buffers.
JSON storage and UI updates are outside this loop. Run the following checks
from the repository root. Both enforce a 95th-percentile solve time below
16.67 ms per frame after warmup. This measures IK compute time alone.

- `node --test tests/unit/motion_capture/swinglab_preview.test.mjs`
- `node --test tests/unit/motion_capture/swinglab_preview_chromium.mjs`
  with Playwright and Chromium installed.
