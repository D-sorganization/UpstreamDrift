# Check Event Timing

In **Biomechanics**, open **Compare Two Swings** and select two compatible GolfMetrics JSON results. Choose an event and a scalar channel. Move the cursor to a feature of interest and choose **Check event timing**.

- Rows move the reference event (A). Columns move the player event (B). Each shift counts samples on that recording's own clock. Positive means later. The centre cell uses the original events.
- Choose ±1, ±2 or ±3 samples. Each cell subtracts A from B at the cursor's elapsed time from the two adjusted events. Select a cell to inspect both zero-based event and reading indices. Choosing a cell leaves the original plot unchanged.
- Try **−1 A** or **+1 A** to step the plot along the reference timestamps. **Zero** returns to the original event. Changing the plot channel, window or event closes the panel.
- **Save timing grid** exports a JSON snapshot of the scenarios, readings, reasons for missing observations, channel, units, cursor and selected shifts. Keep the original files for provenance. The snapshot contains measurements and custom labels.

## Interpret the Grid

If both signs appear, even the direction of the comparison depends on the event placement. One sign across all available pairs describes only these alternatives. Check coverage, marker definitions, calibration and recording conditions. This is a sensitivity exercise. It cannot determine the correct event, estimate confidence or establish a coaching target.

At a cursor of −50 ms and a shift of +1 on A, find the timestamp one sample after the original reference event and subtract 50 ms. Read the closest recorded observation, taking the earlier one on a tie. Repeat independently for B with its own shift. A sample spans about 4.17 ms at 240 Hz and 2.78 ms at 360 Hz.

Both the cursor and the grid read from the full recordings. Near the chart edge, the nearest observation can fall beyond the displayed window. The cursor labels its time **Outside window** and leaves its marker off the chart. Widen the window to see it.

The grid also checks for gaps in the recording clock. Missing anchors or values, extrapolation and times strictly inside gaps longer than three median sampling intervals give ×. An observation exactly on a gap boundary can still be used. Only available differences contribute to the range.
