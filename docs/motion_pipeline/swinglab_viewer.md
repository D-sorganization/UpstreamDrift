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
