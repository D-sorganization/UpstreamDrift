# Link Marker Speed and Travel to the Review Range

Open a [local 3D clip](slow_motion_review.md) with two or more frames.
Set the playback range and choose **Marker Speed**. Pick a point and
choose the horizontal projection axis. The vertical axis follows the
capture. Switch between metres per second and miles per hour as needed.

## Follow an Interval

The ring shows the current recorded point. The white segment connects it
to the preceding point. At the start of the range there is no preceding
interval. Scrub with **Path Frame** or jump to the earliest interval
with the maximum measured speed. Either action pauses the main replay.

The color scale and bar heights run from zero to the selected maximum.
A rising bar means a larger three-dimensional displacement per sample.
A fast segment can project to a single point when motion is perpendicular
to the displayed plane. Switch the horizontal axis to check.

Each drawing contains at most 360 time bins. In a long capture the
fastest measured segment represents each bin. Gaps between drawn segments
can result from this reduction. The summary and cursor always use the
full set of recorded samples in the range.

## Interpret the Readings

The speed ending at sample i is the 3D distance between samples i − 1 and
i multiplied by the recorded rate. Path length sums those distances.
The mean divides path length by elapsed time. At 2 Hz, moving one metre
and returning one metre takes one second. The net displacement is zero,
the recorded path is two metres and the mean is 2 m/s.

Check that the sample rate is a physical clock. A slowed video rate,
tracking noise, missing markers encoded as zero or a gap between joined
clips can produce misleading results. Sparse sampling can miss curvature
and reduce apparent speeds. Smooth playback never changes these values.
A maximum can occur at a different time from impact. A marker can also
be located away from the club face or centre of mass.
