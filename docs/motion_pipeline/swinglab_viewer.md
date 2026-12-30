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
