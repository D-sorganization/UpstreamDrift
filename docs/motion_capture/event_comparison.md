# Compare Two Local Swing Clips by Event Time

Open **Motion Capture → Review Local 3D Clip** or a 3D kinematics result.
Choose **Compare Local Swing** below the transport and select a second
`kinematics-3d/1` JSON clip. The browser reads it locally and shows its file
name above the landmarks. Closing comparison or replacing either recording
clears the comparison selections.

## Align a Pair

1. Confirm that both clips use metres and that their declared up axes
   match the capture setups. Select physically equivalent landmarks. A
   wrist marker and a joint centre can move differently.
2. Find a known event in the primary swing. Pause and press **Mark Current
   Frame**. Set **Reference Event Frame** to the equivalent one-based frame
   in the second clip. Both start at frame 1. Use a separately verified
   frame for the reference. The tool does not locate impact.
3. Scrub or play. The solid line follows the primary recording. The dashed
   line represents the reference. The left and right ends of the time
   axis cover the union of both recordings in milliseconds from the event.
   Dotted lines mark the event and zero displacement.
4. Choose **Height Change** for signed vertical motion or **Horizontal
   Displacement** for straight-line distance from each event position in
   its own horizontal plane. A return to the starting point reads zero
   even when the hand has travelled a long path.

## Interpret the Cursor

The readings use recorded samples even during smooth playback. At +10 ms
a 50 Hz reference may have samples at 0 and +20 ms. The earlier sample
wins that tie and the offset reads −10 ms. Beyond the reference interval
the comparison shows no reference value. Long traces retain the endpoints,
event and each display bucket's minimum and maximum. The cursor always
reads the full recording.

Use a verified professional clip only with appropriate permission and a
known event, marker definition, club and shot context. The display keeps
the recorded time and length scales. It does not infer playing level,
normalize for body size, establish identical technique or rank a swing.
