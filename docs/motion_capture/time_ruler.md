# Pin a Replay Ruler at a Recorded Event

Open a [local 3D recording](slow_motion_review.md), find the event and
choose **Pin Time Ruler**. The replay pauses on the current recorded
frame and uses it as zero. The bar stays at the top while you scroll
down the review. The original timestamp still counts from clip start.

## Find the Nearest Recorded Sample

The warm line marks zero. The dot follows the current recorded sample.
Enter a signed number of milliseconds in **Offset (ms)** and press
Enter or choose **Go to Offset**. The middle reading shows where you
actually landed. Equal distances select the earlier recorded sample.

For example, at 100 Hz, an offset of +205 ms lands 20 samples after
zero at +200 ms. An offset of −205 ms lands 21 samples before zero at
−210 ms. Playback speed and smoothing have no effect on this clock.
Verify the recording rate and event definition before comparing times.

## Revise the Window

**Set Zero Here** changes the time origin. Narrowing the playback
range leaves zero in place and hides its line if it falls outside the
window. The endpoint labels show rounded times. A jump outside the
actual interval leaves the range unchanged. Use **Reset Range** to
reach a sample outside that window.

**Unpin Time Ruler** removes the reference. Opening another recording
also clears it. A single frame has no interval to measure.
