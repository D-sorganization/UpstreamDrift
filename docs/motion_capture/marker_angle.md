# Inspect a 3D Marker Angle

Open **Motion Capture → Review Local 3D Clip** and select a kinematics JSON
file with at least three points. Use **Marker Angle** below the playback controls.

1. Choose a first point, vertex and second point. For a lead arm, try the shoulder,
   elbow and wrist markers in that order. Choosing an occupied point swaps the two
   assignments. Confirm the order before reading the result.
2. Select **Included Angle** for the interior angle (straight is 180°), or
   **Bend From Straight** for its supplement (straight is 0°). The dial draws
   the selected angle against a horizontal reference. Its orientation is schematic.
3. Stop on a recorded pose and select **Pin Angle**. The gold line marks this
   reading. A positive change means the displayed angle increased since the pin.
   Switching conventions reverses the sign of that change. Changing a marker
   clears the pin. Collapsing the panel preserves it for this recording.
4. Set a playback range and jump to the minimum or maximum within it. Exact ties
   use the first measured occurrence. A pin outside the range still works as a
   reference. The line breaks at every undefined sample.

The trace measures the two rays in three dimensions using the cross product
magnitude and dot product. It ignores camera orientation and interpolated poses.
At any frame where a ray has zero length or a coordinate difference overflows,
the reading is undefined. A very short ray magnifies marker noise.

Marker placement and skin movement affect the result. For example, a 155°
included angle gives 25° of geometric bend. Estimating elbow flexion requires
joint centres or an offset model. This tool does not apply the motion matching
model's offset corrections.
