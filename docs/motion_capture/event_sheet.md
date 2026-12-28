# Compare Recorded Swing Events on a Printable Sheet

Open **Analysis Tools → Biomechanics and Convention Plots → Compare Two
Swings**. Load two [GolfMetrics exports](trace_review.md) as Reference
Clip (A) and Player Clip (B). Choose a shared scalar channel. Check
the channel definition, calibration, handedness and event definitions.

## Choose the Lesson

Open **Event Sheet**. The current alignment event is selected initially.
Pick up to ten events. Changing **Align At** resets the origin of each
clock while keeping the selection. Closing the sheet or replacing a file
clears the choices.

The rows follow A's event order. A circle and a diamond show readings
on a common scale across all selected events. Equal readings overlap.
When all readings are equal, the shared value sits in the middle.
The preview scrolls horizontally on narrow screens. Read the compact
cards below it on a phone.

The two marks in a row can occur at different elapsed times. For example,
a top at −250 ms for A and −320 ms for B means B took 70 ms longer to
reach the chosen origin from the top. The difference column subtracts
A's reading from B's. Use a linear metric. Wrapped headings require
circular statistics.

## Save the Evidence

Save SVG for printing or JSON for analysis. JSON includes zero-based
sample indices, signed milliseconds from each anchor and the full
recorded values. A null reading means a gap. A null difference indicates
a gap or an unrepresentable subtraction. Moving the plot cursor or
narrowing its time window does not change the chosen event samples.

Check channel, frame and event labels for identifying details before
sharing. Neither file establishes the identity or skill level of a
reference golfer. Keep the original exports to verify provenance.
