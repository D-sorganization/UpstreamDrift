# Compare Two Optical Swings

Open **Motion Capture → Compare optical swings**. Choose a reference (A) and a player recording (B) on the local device. Closing clears both selections. This tool reads marker exports locally and does not start a capture or upload a file.

## Align a Pair

1. Set each up axis from the capture system. The bundled driver and iron use **Y** up in the raw source. Use **Z** for exports already converted to Z up. TRC does not declare the vertical axis.
2. Choose a **Stance frame** with both feet planted near address. The initial choice is the first frame with both ankle markers present. Check the reported width and the forward direction in **Overhead**. Use matching conventions and handedness.
3. Scrub each **Zero frame** to the same visible event or enter its source frame number. The sliders set independent anchors. A coach can repeat the comparison with a different event, such as the top of the backswing. Record how each anchor was chosen. A club speed maximum alone cannot verify ball contact.
4. Select **Hide alignment** for more room. Choose **Side by side** to inspect timing, then **Overlay** to inspect a marker. Adjust the opacity of A. **Front**, **Right**, **Overhead**, orbit and elevation all preserve a common orthographic scale.
5. The lower slider moves in elapsed time over the shared interval. The A arrows move one reference observation at a time. Return to zero at any point. The original frame numbers and times appear above the image.

## Interpret the Measurement

Each recording keeps its size. The origin is the midpoint of its two ankle markers at the stance frame. The horizontal X axis points from the left ankle to the right ankle. Forward is the cross product of up with X. The grid passes through the ankle midpoint, above the physical ground. The frame stays fixed as the player moves. Toe markers and head height help flag orientation mistakes. Neither the ankle line nor the toes establish a calibrated target line.

The white connector projects the selected pair into the viewing plane. The numerical distance uses all three coordinates in millimetres. The signed components are B minus A. They include differences in body proportions, clothing, marker placement, setup and timing. A large separation alone does not identify a swing fault.

**Smooth playback** uses linear interpolation between adjacent observations. Both source frame numbers appear for each interpolated pose. Turn it off for the nearest raw observations. Exact ties use the earlier sample. Missing coordinates suppress individual points and links. A skipped frame number or interval exceeding 1.5 nominal periods leaves a clock gap.

## Prepare Marker Files

Use tab-separated OpenSim TRC v4 exports from the repository's [TRC writer](../../src/shared/python/motion_matching/trc_io.py) or [motion pipeline sink](../../src/shared/python/motion_pipeline/sinks/trc_sink.py). Keep the original clock and labels. Each file may have a different sample rate. Supported units are metres and millimetres. The browser accepts up to 16 MiB, 256 marker columns and 500,000 marker observations per file. Preserve three cells per point. Empty or NaN coordinates mark the point unavailable.

The comparison requires `LAnkleOut` and `RAnkleOut` in both exports. Select a stance with a horizontal ankle separation of 0.05 to 2 m. Shared point names must represent equivalent landmarks. The viewer skips `Marker_0:0:0`, the unreliable `RShoulderTop` and unassigned `Uname*` labels in this capture convention.

The drawing connects surface markers. The head outline uses the top, front and side cluster. The shaft connects the centres of the complete three-marker clusters numbered 2 and 3. A dotted guide connects the wrist midpoint and shaft cluster. These are visual guides. No inverse kinematics or joint-centre estimation runs in the viewer.
