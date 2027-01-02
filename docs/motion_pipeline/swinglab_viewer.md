# SwingLab Viewer

An offline WebGL page for recorded swings: one HTML file, no server, no network.
With Python and NumPy installed, build it from the repository root, then open or share only the resulting file:

```bash
node src/motion_capture/swinglab_viewer/build.mjs SwingLab_Viewer.html
```

The [RW3 viewer](rw3_quickstart.md) remains the tool for channel plots, statistics
and CSV export. Both use the same RW3 parser.

## Reading a Swing

- Open or drop an `.rw3` file with X, Y, Z channels and known units or an Intel
  `.c3d` file (integer or floating-point POINT data in mm, cm or m, up to 32 MiB).
  The C3D reader skips analog samples. A failed import keeps the previous swing on screen.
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

## Motion Layers

Open **Motion Layers** on the playback toolbar. On a phone, choose **Controls**
first. Start with the synthetic demo and pause at a frame you want to hold.

1. Choose **Chest Held, Arms and Club Move**, **Pivot Moves, Arms Held to
   Chest**, or **Full Swing**. Freeze at the current source frame or a P1–P10
   pin. Guide pins divide the recording and edited pins use your own frames.
2. Choose **Add take**. Each preset plays the whole recording once at its
   native rate. **Takes** adds another pass, jumps to a take, or removes the
   last one. The existing scrubber, speed, step keys and status rail follow
   the replay. A rewind starts a hard cut. The trace never joins two takes.
3. Toggle **Source ghost** to compare the pink source with the recomposed
   motion. The ghost follows the moving clock at the nearest recorded frame.
   If both clocks move it follows the arms. It hides when the clocks agree.
   The hand and club traces start selected where those labels are available.
4. **Export JSON** saves a labelled, `kinematic_replay: true` marker record
   with both clocks, the take index, cut flags, registration result and
   display positions in metres, Z up. Source status codes are 0 for tracked,
   1 for gap-filled, 2 for an unfilled short gap and 3 for a dropout. Missing
   positions are `null`. **Exit replay** restores the original frame, pins,
   traces and comparison. Loading a new capture discards the takes.

### Understanding the Split

The pivot clock controls legs, pelvis, trunk and head. The arms clock
controls recognized shoulder, arm, hand and club markers. These include
`LUprArm`, `RShoulder`, `LElb`, `RForeArm`, `LWRA`, `RHand`, `Club`,
`Clubhead`, `Shaft`, `Grip` and `Hosel`. Other markers stay with the pivot.
Check the source labels first. The source must have a rate and at least two
frames. This view applies the [Python pose rule](motion_layers.md) to points.
For a thorax pose H, a distal point at time d moves by `H(p) × inverse(H(d))`,
where p is pivot time. Between samples the viewer interpolates positions
linearly and thorax rotations along the shortest arc.

RW3 can provide the measured `UprBody` position and its X/Y direction columns.
For marker-only data the viewer labels the thorax **estimate** and registers
each frame to the same centred first-frame cluster. Use at least three
non-collinear markers from C7, T10, CLAV, STRN, Sternum, Thorax1–4 or Chest1–4.
The viewer uses every recognized chest marker. All must be measured in every
frame. At least one thorax marker must sit 50 mm or more from the line
through the farthest pair in every frame. This fivefold margin over the
residual limit rejects narrow clusters where a small error can rotate the
arms substantially. It does not establish an angular accuracy bound.
Unknown marker labels disable the split so an unassigned arm or club marker
cannot silently follow the body clock. Each marker's registration error and any reported tracking residual
must stay within 10 mm. This conservative screening threshold is a viewer
choice. A failure disables both splits and gives the reason, including the
frame when known. Full Swing still works on a valid clock.

### Loading a Python Replay

The [v1 archive](motion_layers.md) stores coordinates and clocks. It omits
the recording identity, marker geometry and video rate. Convert it locally
with the frame rate used to schedule the replay. For a 30 fps replay run

```bash
python -m src.motion_capture.swinglab_viewer.replay_json OUT.npz clocks.json --fps 30
```

Open the **matching source recording**, then choose **Motion Layers → Load
v1 clocks** and select `clocks.json`. The converter preserves the manifest and
all six arrays. The browser checks the v1 contract and clock bounds, applies
the two clocks to the loaded recording, and shows the fitted grip residual
with a warning above 5 mm. Verify the source yourself. The viewer cannot
identify a different capture of the same duration. Imported schedules are
read-only. Exit replay to start a new list.

The viewer accepts ordinary thorax splits, including the named `thorax` cut
from `MotionLayerReplay.build_golfer`. A lumbar cut, a released grip, or a
thorax position hold requires fitted-model information the marker viewer
cannot reproduce from the two clocks. The dialog explains why it cannot
load such a replay and keeps the current view.

The display is a **Kinematic replay**. The fitted joint vector stays in the
input record. The viewer computes no dynamics, collision checks or marker grip
residuals. Exported display points are for inspection only and cannot replace
the Python joint archive.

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

## Club Display

For an RW3 Club sensor, SwingLab interprets zero-based Digitize Points slots
0 and 1 as the grip and shaft end and slots 2 through 5 as face corners.
A zero offset is valid for a shaft endpoint and means unset for a face corner.
C3D uses named landmarks. Three distinct, non-collinear corners are needed
to draw a face. The connector runs from the shaft end to the nearest corner.

**Shaft + face** shows both features. **Shaft only** omits the face and
connector. **Face markers** shows a face without a usable shaft, and
**Markers only** leaves just the available markers. Stroke widths are
illustrative. These display landmarks add no exported channels.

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
`.rw3` only. The main view also accepts Intel C3D files.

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

## Mixing Body and Arm Clocks

Choose **Swing & Grip** and clear **Link** to hold either clock while moving the other.
Playback and the transport follow the last clock moved. Use arrow keys while a
slider has focus. **Reset** restores both clocks to that source frame.
The fitted golfer keeps its native materials during isolation. Arms-only
display retains the thorax attachment. **Save pose** exports one labelled
kinematic replay sample in display metres with both source times in seconds.
The same thorax gate and rigid carry as Motion Layers apply. Source samples
and annotations remain unchanged. A failed split leaves full playback available.

## Local Swing Library

Double-click `Open-SwingLab.cmd` beside the bundled HTML with Python 3.10+
installed. In a source checkout, build the page first with the command above
and put it beside the launcher. Put RW3 and Intel C3D files in `references`
beside the launcher or set `SWINGLAB_REFERENCES` to an external directory.
Restart the launcher to refresh the available files. Close the console to
stop the loopback server. Each session uses opaque slots, no-store responses,
and a new URL. Keep that URL and any local exports private.

Select a swing and a reference. Pick **Overlay** or **Side by side**.
Drag in additional captures or use **Open swing**. Unsupported or unreadable
files are reported separately. With no usable library the viewer supplies
two synthetic examples. Files above 32 MiB are excluded by the launcher.

### Comparison Timing and Frames

Each recording uses its inferred display axes, in metres with Z up. Subtract
the difference between the two display centres to align the overlay.
Anatomical left and right, stance and target orientation still need inspection.
The canonical golfer is fitted kinematically to recorded landmarks. There is no force calculation or physical validation.

Without manually edited pins, the display estimates P7 from the largest
valid consecutive club displacement, leaving room for all ten events. P4
uses the highest valid prior club sample at least three frames earlier.
These guides assume uniform sampling and can be wrong with gaps, outliers,
multiple swings or a misplaced club sensor. Missing evidence falls back to
the evenly spaced guides. Any manual event edit takes precedence for that
recording. The estimates never set confirmed report or metric inputs.

At each primary frame, interpolate its fraction between adjacent event pins
onto the corresponding reference interval and round to a native frame.
Playback outside the reference window hides the ghost. Verify the estimates
and set pins in **Analysis** before interpreting differences.
Reproduce with the synthetic library and `node --test tests/unit/motion_capture/swinglab_library.test.mjs`.

## Analytics Feature Port Status

The launcher and CLI build this same page (#18529, #18533). Recorded channels
and computed or inferred values keep separate labels; a fitted pose is never a
recorded skeleton. The recorded skeleton and club are visible initially. The
scene overlay checkbox can hide those samples, while fit status stays on the
stage. Reference markers remain pink over the native-material fitted ghost.

| Analytics Feature                                                  | Unified Page Status                                                                          |
| ------------------------------------------------------------------ | -------------------------------------------------------------------------------------------- |
| RW3 and Intel C3D import, drag and drop, failed-import restoration | Ported; Open Swing and local library                                                         |
| Local references, overlays and split views                         | Ported; Swing & Grip and Event Pins                                                          |
| Native clock, speed, stepping and keyboard controls                | Ported; playback toolbar                                                                     |
| Camera presets, orbit and zoom                                     | Ported; camera toolbar and workspace                                                         |
| Joint traces, status rail, gap jumps and interpolated samples      | Ported; Traces and playback toolbar                                                          |
| Axis confirmation, triads, signed readings and integrity           | Ported; Validation Inspector                                                                 |
| Source P1-P10 guides and manual pins                               | Ported; Event Pins; guides remain inferred                                                   |
| Metrics, delivery and axial rotation                               | Ported; separate analytics panels; existing provenance badges retained                       |
| Motion Layers, mixed clocks, isolation and replay import/export    | Ported; Motion Layers and Swing & Grip; labelled Kinematic Replay                            |
| Coaching notes, cohorts and offline comparisons                    | Ported; Coaching, Cohort and Open Comparison                                                 |
| PNG, video and player report export                                | Ported; Export                                                                               |
| Side tint and three backdrops                                      | Ported; display controls                                                                     |
| Bounded per-hand grip, club roll and Square at Address             | Added; Grip and Club Face; inferred or user-adjusted values                                  |
| Native wrist/forearm bounds and physical fit acceptance            | Not qualified by browser tests; native admission and independent observations still required |

Reset Grip changes the live view. Save explicitly replaces locally saved grip
settings; Reload restores the saved settings. No recording is stored with them.
Playback excludes synchronous fitting time and caps a stalled animation tick at
500 ms, so slow fitting pauses display time rather than jumping ahead. This can
reduce effective playback speed under load; it is not a timing benchmark.

The browser suites run with pinned Playwright in the required unit gate.
`SWINGLAB_REQUIRE_BROWSER=1` rejects skipped browser tests; local installations
without Playwright retain their optional browser behavior. Run the suites with
`node --test tests/unit/motion_capture/swinglab_*browser.test.mjs`.

Marker glyphs use a 22 mm display radius and draw over the fitted meshes for
legibility. Glyph size is not anatomical geometry or a measured body dimension.
