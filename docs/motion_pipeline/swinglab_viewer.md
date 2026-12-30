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
joint without a measurement is hidden, with every bone that needs it.

| Rail Color    | Meaning                                                   |
| ------------- | --------------------------------------------------------- |
| Green         | Every selected joint was measured                         |
| Amber stripes | A gap of 1 to 5 frames with measurements on both sides    |
| Red           | A longer gap, or one at the start or end of the recording |

The rail shows the worst joint unless one is selected. **Next gap** jumps to the next
break and wraps to the first.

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

## Spine-Axis X-Factor and Axial Peaks

Scrub to identify the zero-based Address, Top and Impact frames in that order.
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
