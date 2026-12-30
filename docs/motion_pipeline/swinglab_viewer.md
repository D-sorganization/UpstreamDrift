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

## Comparing Swings at the Same Event

Open **Event pins & ghost comparison** on a recording of at least ten frames.
Choose an event such as P4 (Top) or P7 (Impact) and drag its slider to the
observed frame. **Guide** marks an evenly spaced starting point, with no event
detection implied. **Edited** pins stay fixed while unedited guides redistribute
between them. The slider reserves one frame per intervening event to keep P1
through P10 in order. **Reset pins** restores both sets of guides.

Choose **Open ghost RW3** for a pink overlay. Use recordings with the same
spatial origin and axes. Set the same event on each slider, then scrub or play.
Between consecutive pins the viewer maps the fraction of the main interval to
the corresponding ghost interval and displays the nearest recorded frame.
Outside the main P1–P10 interval the ghost is hidden. Missing joints stay hidden.

Frame numbers start at zero. Each time uses that recording’s sample rate
and shows **no clock** if unknown. Alignment changes only the displayed frame.
Opening another main recording clears the edits and overlay.
