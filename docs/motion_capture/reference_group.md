# Compare an Event Across Reference Golfers

In **Biomechanics Explorer → Compare Two Swings**, open the **Player Clip**
and choose **Reference Group**. The single Reference Clip is independent.
A player export needs at least one scalar channel and a named event.
Use the [local GolfMetrics format](trace_review.md).

## Build a Group

Select all the swings for **one** reference golfer together. Repeat for
each additional golfer. Remove and reselect a batch to correct its contents.
The tool assigns a number to each batch. It cannot detect two batches
belonging to the same person or two camera views of a shot.

Files stay in memory in this browser. Closing Reference Group, replacing
the Player Clip or clearing the clips removes the comparison. A change to
the separate Reference Clip leaves the group in place.
The limits are 16 MiB per file, 32 MiB total and 60 reference swings.
Identical clocks and all identical scalar series trigger a duplicate
warning even when the file name or provenance differs. Two very short
constant recordings can also trigger this conservative check.

## Read the Evidence

Choose a channel and an event. Expand each golfer to check the source,
calibration and values. A missing event, an incompatible channel or a gap
at the event excludes that reading. The comparison checks units, definition,
coordinate frame, world frame and convention. It uses the exact recorded
sample at each event. It never substitutes a nearby value.

Verify event definitions, equipment, handedness, landmark definitions,
calibration and the independence of the golfers. Use a linear scale.
Wrapped headings near −180° and +180° require circular statistics and
are unsuitable here. A warning appears when angles in degrees or radians
span more than half a turn. It cannot catch every wrapped channel. Confirm
the selection again after a change.

With three or more contributing golfers, the plot shows the middle half
of their medians. It uses linear interpolation at rank p × (n − 1) with
zero-based indexing of the sorted observations. Each golfer contributes
one value. The player stays outside the reference distribution.

| Golfer | Example readings in m/s | Median in m/s |
| --- | --- | --- |
| 1 | 1, 2, 3, 4, 5 | 3 |
| 2 | 9 | 9 |
| 3 | 13, 17 | 15 |

Here the group median is 9 m/s and the middle half spans 6 to 12 m/s.
These synthetic values demonstrate weighting. A small convenience group
cannot establish a population range, a professional standard or an
individual goal. Verify professional status and usage permission separately.
