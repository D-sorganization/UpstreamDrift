# Grip and Head Motion

Open **Motion Capture**, choose **C3D File Import**, upload a clustered trial and select **Compare grip and head**. Try `data/C3D_TA_Driver.c3d` and `data/C3D_TA_Iron.c3d` separately. The reader must preserve the source length declaration. Readers that cannot confirm units, including the current native adapter, leave this view unavailable. The Python ezc3d path preserves declared units.

The display compares two observed triangles. The grip sites are `Marker_3:3:1` through `Marker_3:3:3`. The head sites are `Marker_2:2:1` through `Marker_2:2:3`. All six names must be present. Use a recording with up to 16,384 frames.

## A Short Review

1. Choose **Largest offset**, then **Largest turn**. In the bundled driver these occur on frames 436 and 478 with the default reference. The display counts from one.
2. Tap a plot, or focus the frame slider and step with the arrow keys. Compare the two triangle fit errors at the same instant.
3. Choose **Use frame as reference** on a complete sample. This recalculates both rotations and the centroid offset. Use **Reset reference** for the first available pair.
4. Step through the gap around frame 546. A missing triangle prevents a relative comparison. The remaining triangle can still report its own fit error.
5. Press Escape to return to the existing recording.

## What the Plots Measure

For each triangle, the proper-rotation least-squares fit maps the reference triangle centered at its centroid onto the current centered triangle. For grip rotation `G`, head rotation `H`, current centroid separation vector `d` and reference separation `d0`, the departure in reference coordinates is `Gᵀ d − d0`. Its length gives head offset. Projection onto the unit direction of `d0` gives the signed component along the span. The length of the remaining perpendicular component gives the unsigned distance across the span. The turn is the shortest rotation angle between `G` and `H`.

The RMS plots describe the triangle fits separately. A nearly rigid cluster can move on its mount. A small angular error at the grip can also move the predicted head appreciably. These measurements cannot separate mount movement and tracking error from club deformation. The view supplies no clubface calibration, stiffness, torque or strike time.

The API uses seconds, metres, radians and zero-based reference indices. It preserves timestamps from the recording. It leaves missing and effectively collinear triangles unfilled. Numerical rank checks reject a second singular value at or below one micrometre or one ten-thousandth of the largest singular value of the centered triangle. These checks govern orientation observability and do not certify measurement quality.

[Research on grip and clubhead kinematics](https://doi.org/10.1080/02640414.2016.1157262) motivates keeping these observations separate. This display does not reproduce that study's instrumented shaft measurements.
