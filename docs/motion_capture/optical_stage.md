# Inspecting Optical Markers

Open **Motion Capture**, upload a C3D recording and open **View settings**
below the stage. On small screens, close the Capture Controls drawer first.

## Set the Camera

The first visible frame sets a fixed centre and scale. Later frames can
move out of view. Pause on a representative frame and choose **Fit frame**
to centre on the currently shown points. This resets the orbit camera.
**Original framing** restores the legacy origin and zoom.

Axes select the horizontal and vertical coordinates for the 2D view and
rotate the same lab coordinates into the orbit view. The 3D view starts at
an oblique angle. The three mappings are (X, Y, Z), (Z, Y, −X) and
(X, Z, −Y). These are rotations of the display. They do not define a swing
plane or infer the target direction.

## Read the Observations

- Use **Body markers only** on the bundled driver or iron to hide equipment
  and lab markers. Select **Z · Y up** for a view across the stance.
  Turn **2D labels** off for a cleaner outline.
- The body option requires all 28 canonical names and a unique label list.
  Teal represents left limbs, amber right limbs and pale blue the core.
  Links show the repository's 26 possible marker connections. They cannot
  establish anatomical joint centres.
- The count shows visible markers out of all supplied labels. A zero
  confidence, missing coordinate or invalid point removes the observation
  and every dependent link. The raw joint list remains available. A measured
  position at the origin is valid.
- The threshold includes positive observations at the selected minimum.
  C3D playback encodes presence as one and absence as zero. A 100% reading
  in that source says nothing about measurement precision.

## Keeping Links in Sync

The small browser asset `ui/src/components/markers/body.json` contains
triples of start name, end name and group. The contract test
`tests/unit/api/test_optical_links.py` compares it against
`default_body_segments(canonical_body_marker_names())` in motion matching.
If that table changes, repeat the export in canonical order.
