# Pin a Pose and Trace One Joint

Open a tool result that uses the shared `kinematics_3d` viewer. On a phone,
select **Scene**. The default **Orbit in 3D** camera remains available.

1. Choose a plane in **Camera**. The first axis increases to the right and
   the second increases upward. If the recording's declared up axis is
   visible, it is the vertical one. The last choice gives a plan view
   from above: **XY** for Z up and **ZX** for Y up.
2. Select **Trace Joint** and **Trail Length**. A ring marks that joint.
   The green path connects recorded samples ending at the current frame.
   Its label gives the inclusive frame range. Choose **Off** to remove it.
3. Pause or scrub to a checkpoint and choose **Pin Pose**. The pin is
   amber, with dashed connections and hollow markers. The current pose
   uses solid lines. Scrub, play or step to compare them.
4. Read elapsed milliseconds and X, Y and Z offsets in metres. Positive
   means later or further along the positive source axis. The 3D value
   is the straight-line distance between the two positions, including
   motion hidden in this projection. For example, perpendicular offsets
   of 0.03 m and 0.04 m give a displacement of 0.05 m.
5. **Go to Pin** pauses at the saved frame. **Pin Pose** replaces it.
   **Clear Pin** removes it. Changing the joint, camera or phone tab
   keeps the pin. Loading a new document resets the view.

## Measurement Limits

The scale bar applies to the visible plane. Both axes have equal scale.
The view fits the entire recording once per plane, so a moving point
cannot recenter the picture. Source coordinates are used directly.
Direction labels such as “toward the target” require calibration.

The time window includes at most `floor(frame_rate_hz * milliseconds / 1000)`
prior samples, clipped at the start of the recording. With 240 Hz and
100 ms this gives up to 25 points including the current one. The viewer
assumes a uniform clock under the existing kinematics contract. Use
contiguous valid frames. A recording with missing samples needs explicit
handling before export. Never close a gap by simply dropping rows.
