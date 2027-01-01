# Follow a Pair of Markers in 3D

Open **Motion Capture → Review Local 3D Clip**. Use a continuous
kinematics recording with at least two frames and two markers. Select
**Scene** on a phone, then **Swing Ribbon** below playback.

1. Choose the two markers. For example, use a grip marker and a second
   marker near the clubhead. Confirm their locations from the capture
   notes. The first path is turquoise and the second is amber. Selecting
   the same marker swaps the two paths.
2. Step forward and rotate the camera. Older paths fade. Turn off
   **Fill Ribbon** to inspect only the edges. Use **Show Floor Grid** to
   bring back the floor and scene axes. The ribbon hides the floor by
   default. An explicit floor choice applies with the ribbon open or closed.
3. Choose **Crossbars** to connect the markers at equal time intervals
   counting back from the current recorded frame. At 360 Hz a spacing of
   five frames is 13.89 ms. Larger projected gaps can reflect both motion
   and camera angle. Rotate the view to check.
4. Mark a loop with **Set Start** and **Set End**, then play at 0.1×.
   The ribbon ends at the recorded frame in the data table. During
   **Smooth Motion** the skeleton can advance partway to the next sample.

## Check the Clock

With a 360 Hz clip at frame 61, choose 100 ms history. Frames 25 through
61 provide 36 intervals, or 37 samples per marker. Choose five-frame
crossbars. They fall on frames 61, 56, 51, 46, 41, 36, 31 and 26. Set the
loop start to frame 56 and scrub to 61. Only two bars should remain.
Returning to the loop start leaves a single sample.

The window uses whole recorded intervals, stops at the review start and
shows at most 512 intervals. The display reports any cap. Never remove
missing rows to create a continuous path. The colored surface connects
the measured points with triangles. Its shape does not establish a
fitted swing plane, a rigid shaft, clubface orientation or contact.

## Compare the Two Endpoints

Select **Save A** for a repeatable camera angle. Choose **Focus Second
Marker**. In [Marker Styling](marker_styling.md), try rose at 40% size
to separate the highlighted point from the amber path. Choose **Focus
First Marker** and compare the other end at the same instant. The
highlight stays with the named marker if you later swap the paths.

Use **Marker Links** to remove a visual connection to the selected marker.
Its name should disappear from the neighbor list. Choose **Undo Link Edit**
to bring it back. Check the frame number and recorded span, orbit, then
choose **Recall A**. The readings and history should be unchanged.
**Floor and Axes** and **Show Floor Grid** control the same floor.
**Reset Styling** restores the floor, even while the ribbon is open.
The Scene and Data **Show Grid** controls use this setting too.
