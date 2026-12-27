# Compare Two Projections of One Swing

Open **Motion Capture → Review Local 3D Clip**, choose a
[kinematics JSON clip](slow_motion_review.md) and select **Paired Views**.
Both panels draw the same pose with parallel projection and one physical
scale. They share the original playback controls. The cameras stay fixed
throughout playback, including when you trim the repeat window.

## Set the Target Direction

Set the direction of play using the capture's coordinate convention.
Zero degrees points along +X. Positive angles rotate about the positive up
axis. At +90° the target points along +Y for Z-up clips or −Z for Y-up clips.
No ball location or handedness is inferred. Until aligned, read the views
as perpendicular coordinate projections.

- **Face-On** shows motion toward the target as movement to screen right.
- **Down the Line** looks toward the target and shows rightward movement
  as seen from behind. For a Z-up clip at 0°, screen right is −Y.
- Both panels share height. One grid interval equals the labeled scale bar.
  The drawings show no perspective or depth ordering.

## Inspect a Joint

Select a focus joint. Pause at a known position and choose **Pin Pose**.
The dashed amber reference stays in place as the solid pose advances.
The green ring and guides locate the selected point. Change the joint or
adjust the target direction to inspect the same two frames from another
perspective. Use **Clear Reference** to remove the comparison.

Signed distances in metres describe the selected joint's displacement from
the pinned sample to the labeled recorded frame. They do not measure travel
along a curved path. Smooth Motion interpolates the drawings between samples.
Pause to pin a recorded sample. Leaving Paired Views clears its reference.
