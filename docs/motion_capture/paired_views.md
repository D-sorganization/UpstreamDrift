# Review Two Projections on One Swing Clock

Open **Motion Capture → Review Local 3D Clip** with a validated
`kinematics-3d/1` document. Select **Paired Views**. On phones use the third
tab. On larger screens press the same button again to return to the orbit
and coordinates. Leaving the paired panel clears its pin and controls.
Turning a phone or resizing the window keeps them.

## Read a Change in Hand Position

1. Check the capture axes against the intended target. Zero degrees means
   +X. Positive angles turn about the declared up axis. At +90° the target
   points along +Y for Z-up clips or −Z for Y-up clips. Select
   **Left-Handed** for a left-handed golfer. Otherwise Face-On shows
   that golfer's back.
2. Choose a joint. Pause at a known event and select **Pin Frame**.
   The amber dashed pose stays at that recorded sample.
3. Step forward. The solid marker moves with the clip. Read displacement
   from the pin in metres. The arrow above each panel points toward
   positive horizontal values. Height increases upward. Changing the
   joint or angle recomputes both poses together.
4. Use **Set Start** and **Set End** to loop a section. Smooth Motion
   interpolates the drawing only. Pinning and measurements always use the
   preceding recorded sample during interpolation.

Both views have the same fixed scale over the full clip for the selected
angle. The grid label gives the spacing in metres. The horizontal axes
are the target and its cross product with up. Neither identifies the
ball, handedness, a camera location or a swing fault. Without a known
alignment these are simply two perpendicular views of the capture.

With the target set, Face-On looks at the golfer's chest with the target
on the right for a right-hander and on the left for a left-hander. Down
the Line looks toward the target from behind the ball. Left-Handed turns
only the Face-On picture. It never changes a measurement.

## Track a Marker Across Both Views

Enable **Joint Guides** to draw crosshairs through the focus joint and
a scale bar spanning one grid interval in each projection. Pin a sample
and move to a second pose. The green line joins the pinned marker to its
displayed position. It shows projected displacement. The path between
samples may curve.

During smooth playback that line can end at an estimated position.
Pause to check against the recorded changes below the panels. Switch
handedness and check that the horizontal guide displacement reverses
only in Face-On. Clearing the pin leaves the crosshairs in place.

## Check the Signs

For Z-up coordinates and a zero-degree target, a point moving from
(1, 1, 1) to (2, 3, 4) metres reads +1 along, −2 across and +3 up.
Turning the target to +90° gives +2 along, +1 across and +3 up.
Left-Handed leaves all six numbers unchanged.
