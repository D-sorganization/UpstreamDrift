# Compare Sustained Peaks

## Start With a Recording

Open [Compare Two Swings](trace_review.md) in Biomechanics Explorer.
Use two exports of a continuous scalar quantity in the same units and
coordinate convention. Verify the source, calibration, club, event and
handedness before interpreting a difference. Avoid wrapped angles or
categorical codes. The comparison uses the signed values as supplied.
For example, −2 is higher than −9.

Choose the alignment event and search window. Open **Sustained peaks**.
The sample row shows the highest individual reading in each recording.
Select **25 ms** to find the highest time average across a complete 25 ms
interval. Increase the duration to see how much of a short spike persists.
Each trace gets its own search. B minus A compares the two peak values,
which may occur at different times. The cursor on the original plot still
compares readings near the same event-relative time.

## Read the Interval Chart

The upper bar belongs to A and the lower bar to B. The circle and square
mark interval centers. The dashed vertical line is the selected event.
The axis fits all eligible peak intervals and stays fixed as you change
duration. The values below include start and end times in milliseconds.
The selected difference is also available here on narrow screens.

An **At boundary** flag means the winning interval reaches an end of the
eligible data. A missing reading, a long sample step, the recording edge
or the search window can all limit a peak. **Tied** shows the earliest
equal optimum. A dash means that the comparison lacks support. Widen the
window or inspect the input clock before changing the gap policy.

## How It Works

The search retains only measured points inside the selected window.
A null always breaks a run. The **Largest step** control sets an upper
limit for the time between consecutive readings. The default is 10 ms.
For each duration the limit is also capped at half that duration.
At 60 Hz the nominal step is 16.67 ms. A 20 ms limit could support a
50 ms average but cannot support a 25 ms average. Timestamps alone
cannot identify every omitted frame.

Within each run, adjacent points define straight segments. The average
is the area under those segments divided by duration. As a fixed window
moves, the derivative of its area is the signal at its right edge minus
the signal at its left edge. This difference changes linearly until
either edge passes a measured point. Checking those boundaries and any
interior change from positive to negative finds the continuous maximum
without resampling. The sweep uses a rolling trapezoidal integral.
Times within 0.00000001 ms of a boundary are treated as coincident and
peak values within a relative 1e−11 are treated as ties.

For a triangular pulse with readings 0, 5, 10, 5 and 0 at −8, −4, 0,
4 and 8 ms, the best 10 ms interval runs from −5 to 5 ms and averages
6.875. Both endpoints are interpolated. Decimal precision describes the
model calculation. It cannot increase the precision of the capture,
establish ball contact or determine an optimal duration for a golfer.
