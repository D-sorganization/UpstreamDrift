# Inspect Several Signals on One Time Axis

Open **Biomechanics** in the analysis panel and load a trial. Choose channels and colors, then open **Signal strips**. This view fits the visible samples independently of the explorer's Y limits.

1. Set **Time origin** to an event, such as impact. Only named events that exactly match recorded timestamps are offered. Confirm the event estimate before interpreting a difference.
2. Try **±250 ms**. The times above the strips show the actual first and last included samples. Changing the origin or interval moves both indicators to the origin.
3. Select **Pin sample** at an instant of interest. Drag horizontally along any strip to select the closest observation, or step one sample at a time. The slider steps by sample and the chart places samples by elapsed time.
4. Read the solid cursor against the dashed purple pin. Each row shows the cursor value and its difference from the pin in that row's units. A gap at either instant leaves the difference blank.
5. Clear **Same scale per unit** to see small movements within a single row. Independent ranges can make small changes look large. A constant signal has padded limits.
6. Use **Save figure** to download a vector image for the lesson. Review channel names, definitions, frames and event labels before sharing. Hover over a row to see its full description. Export raw observations separately from the explorer.

Lines stop at missing values and intervals exceeding three times the median sampling interval of the full trial. This gap rule is a display heuristic. On dense recordings each horizontal pixel column retains the first, lowest, highest and final samples of each continuous run in time order. The cursor reads the original data even when a point is omitted from the drawing.
