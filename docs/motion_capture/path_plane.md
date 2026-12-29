# Inspect a Recorded Path Plane

In **Motion Capture → Review Local 3D Clip**, load a `kinematics-3d/1` file
with positions in metres. **Inspect path plane** is available in the shared 3D
viewer when there are at least three frames. It opens below the playback range.
The measurement stays on the device.

## Compare Two Paths

1. Select a point, such as a wrist marker. Use the frame control and **Set Start**
   and **Set End** to isolate the movement of interest. Narrow the interval to at
   most 16,384 frames.
2. Inspect **Face-on** for path shape. Choose **Edge-on** to see the actual
   perpendicular departures. Rotate the view to separate overlapping sections.
   The dashed line is the projection onto the plane. The disc represents the
   display grid and uses the same spatial scale in every direction.
3. Scrub **Distance plot frame** or select **Largest deviation** to pause on a
   recorded frame. The distance plot scales to its own range, in millimetres.
   Read the units before comparing plots. An isolated excursion warrants
   checking the source observation.
4. **Pin plane** keeps the selected point, interval and plane orientation.
   Change the tracked point to a club marker, or refit the wrist over a shorter
   interval. **Plane separation** is the smaller angle between the two planes,
   from 0° for parallel planes to 90° for perpendicular planes. Two planes can
   have the same inclination to ground and still face different directions.
   Closing the panel or replacing the clip releases the pin.

## Understand the Fit

The fit uses all samples in the inclusive range, even when the scene has
**Smooth Motion** enabled. The clip must already contain complete positions.
The viewer cannot identify samples that were interpolated before export.

The browser applies a one-sided Jacobi SVD to the centered position matrix.
The right singular vector with the smallest singular value gives the unit
normal to the orthogonal least-squares plane through the centroid. This follows
`biomechanics.swing_plane_analysis.fit_plane`. The reference implementation
and analytical fixtures cover non-horizontal motion.

A stationary point, a line, or a tie in the two smallest singular values
cannot define a unique plane. The numerical rank and tie tests use a tolerance
of 1e-8 times the largest singular value. Short or nearly straight paths can
still be unstable. Three noncollinear points always fit exactly.

- Inclination is the acute angle between the normal and the clip's up axis.
- Signed distance is the dot product of the centered position and the unit
  normal. The normal points toward positive up. For vertical planes the largest
  component is chosen positive when the up component is below 1e-12 in magnitude.
- RMS distance gives the root mean square of those distances. Largest distance
  uses the greatest absolute value, choosing the earliest frame on an exact tie.
- A fit describes only the selected point and interval. A club marker cannot
  establish a sweet-spot path, face angle or coaching target on its own.
  [Research on swing planarity](https://pubmed.ncbi.nlm.nih.gov/22900396/)
  gives context on differences between points and clubs.

## Reproduce an Observation

**Save plane CSV** writes the active fit. Rows contain the one-based clip frame,
seconds from clip start, zero-based joint index, up axis, XYZ in metres,
signed distance in millimetres, centroid in metres, and unit normal.
The CSV omits free-text point names. Retain the original clip in a secure
location to identify the selected point by index. The download contains
motion data and should be treated as sensitive.
