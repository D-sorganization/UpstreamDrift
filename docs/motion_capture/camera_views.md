# Remember Two Camera Views During Swing Review

Open a local 3D clip in Motion Capture. On phones select the Scene tab.
The camera controls appear under the orbit view when it is ready.

1. Orbit until the whole motion is visible and select **Save A**.
2. Pan to a landmark, zoom in and select **Save B**.
3. Pause at a recorded frame. Switch between **Recall A** and **Recall B**.
   The frame, review interval and joint table stay unchanged.
4. Select **Reset Camera** for the initial view. Both saved views remain
   available. Saving into an occupied slot replaces that view.

Recall applies immediately. To compare a single instant while using
Smooth Motion, pause before switching. The controls store only the
perspective camera position, orbit centre, crop and zoom in memory. Opening the
Data tab or turning a phone redraws the scene from its initial view and
keeps both saved views. Replacing the clip or leaving the review clears
them. A saved camera does not establish a target line or change any
measured joint coordinate.

## Follow One Marker From a Fixed Camera

1. Save the full swing in A. Pause at the top and choose **Set Start**.
   Seek to the estimated strike and choose **Set End**.
2. In **Frame Marker**, choose a named wrist marker. **Center Here**
   moves the pivot to its recorded position, keeping the viewing
   direction and distance. Orbit around that position or zoom manually
   for a closer look. The camera stays there when you step forward.
3. Choose **Fit Marker Path** to include the wrist samples across the
   whole selected interval. Save this view in B. Play slowly, then
   switch between A and B. Try narrowing the interval and fitting again.

The fit allows room for a sphere around the marker's sampled positions
at the current screen size. It can leave other markers outside the
frame. Changing the interval, zoom, phone orientation or window size
may require another fit. If the interval is too wide, shorten it or
turn the phone sideways. The original camera remains available with
**Reset Camera**.

**Center Here** uses the sample in the table, even while Smooth Motion
shows an intermediate pose. The path fit uses recorded samples only.
Neither button adds a trajectory or estimates motion between samples.
