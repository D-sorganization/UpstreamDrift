# Inspect Pressure Movement and Vertical Force

Open **Analysis Tools → Ground Reaction** for a run with a centre of pressure trace. Choose **Inspect pressure movement** above the static charts. The control appears when at least one valid X/Y pair and a strictly increasing sample clock are available.

## Follow a Load Change

1. Select **Model** or a loaded **Plate** overlay under **Pressure source**. Check the plate qualification and clock alignment before comparing measurements.
2. Leave **Map focus** on **All traces**. The circles identify individual feet. The diamond is the combined model centre of pressure when provided. The line chart below shows the vertical force in newtons. Each line uses the corresponding map colour.
3. Use **Jump to event** or drag the sample slider to inspect a change in loading. The cursor shows where the current sample falls in elapsed time. The slider steps by observation, so its thumb can differ from the cursor on an uneven clock. The arrow buttons and keyboard arrow keys advance one original sample at a time.
4. Choose one foot under **Map focus** to see the path within that foot at a larger scale. Compare a 50 ms trail with a 300 ms trail. Toggle sources at this sample to examine the same instant in each. The chart range updates to the displayed forces.
5. Play at quarter speed or change speed and press **Play** again. At the final sample, pressing **Play** restarts the sequence.

## Read the Display

- The map is a top view of world X and Y. The grid uses the same distance on both axes. Each focus uses a fixed viewport across time and sources. Use the scale under the map when comparing views. World axes do not imply a target direction or which foot leads.
- A centre of pressure locates a resultant force. It does not describe a pressure distribution under the shoe, the centre of mass or a shear force. A low-load foot can have a known vertical force and no valid position.
- Solid traces are model outputs. Dashed traces are plate overlays on the model clock. The inspector keeps plates separate and does not manufacture a measured net point. Use the original plots below to review uncertainty.
- A jump selects the closest sample and displays the signed time difference from the named event. Earlier samples win exact ties. Names beginning with `force.` are plate events. Check their source before relating them to swing phases.
- Missing observations break the relevant line. A clock jump larger than 1.5 times the median sample period breaks both plots and pauses playback before the jump. Step forward to resume on the next recorded interval. Events strictly inside a gap or outside the recording are unavailable.
