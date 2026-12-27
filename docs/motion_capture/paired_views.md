# Review two projections on one swing clock

Open **Motion Capture → Review Local 3D Clip** with a validated
`kinematics-3d/1` document. Select **Paired Views**. On phones use the third
tab. On larger screens press the same button again to return to the orbit
and coordinates. Leaving the paired panel clears its pin and controls.

## Read a change in hand position

1. Check the capture axes against the intended target. Zero degrees means
   +X. Positive angles turn about the declared up axis. At +90° the target
   points along +Y for Z-up clips or −Z for Y-up clips.
2. Choose a joint. Pause at a known event and select **Pin Frame**.
   The amber dashed pose stays at that recorded sample.
3. Step forward. The solid marker moves with the clip. Read displacement
   from the pin in metres. Positive horizontal values go right in each
   panel. Height increases upward. Changing the joint or angle recomputes
   both poses together.
4. Use **Set Start** and **Set End** to loop a section. Smooth Motion
   interpolates the drawing only. Pinning and measurements always use the
   preceding recorded sample during interpolation.

Both views have the same fixed scale over the full clip for the selected
angle. The grid label gives the spacing in metres. The horizontal axes
are the target and its cross product with up. Neither identifies the
ball, handedness, a camera location or a swing fault. Without a known
alignment these are simply two perpendicular views of the capture.

## Check the signs

For Z-up coordinates and a zero-degree target, a point moving from
(1, 1, 1) to (2, 3, 4) metres reads +1 along, −2 across and +3 up.
Turning the target to +90° gives +2 along, +1 across and +3 up.
