# Offline RW3 Viewer Quick Start

Open `rw3_viewer.html` in a modern browser. The single file works offline.
To make a copy from the repository root, run
`node src/motion_capture/rw3_viewer/build.mjs` and share only the resulting HTML.
Recipients need neither Node nor UpstreamDrift.
For a WebGL view with a gap status rail, see the [SwingLab viewer](swinglab_viewer.md).

1. Start with **Synthetic demo**. Play the swing, change speed, or move the frame slider. Click the plot to jump to a frame.
2. Choose **Open RW3 file** or drop a sectioned text export anywhere on the page. Check the source indicator. A failed import leaves the previous capture visible.
3. Compare observed and declared counts. An extra row stays in the recording. Inspect malformed rows before trusting a curve. An assumed playback rate only animates the view.
4. Drag to orbit. Choose **Pan** and drag to translate. Use the wheel or +/− to zoom. A camera preset resets the view. DTL means down the line. Turn on trails, local axes or labels as needed.
5. Select a channel and choose **+ Add**. Hover for a reading. Remove a series with ×. The five traces share a numerical scale, so compare like units. Speed requires XYZ positions, known units and a recorded sample rate.
6. Filter the sample inspector by item and column. Scroll sideways for wide rows. Click a row to seek or use **Statistics** for per-column ranges, means, sample standard deviations and missing counts.
7. Export all samples, just the plotted series, or a JSON summary. Frame indices start at zero. Missing CSV readings stay blank.

Keep recordings and exports private. Even column labels can identify a participant.
Import CSV as text when labels come from an untrusted source. Close the tab to clear the view.
