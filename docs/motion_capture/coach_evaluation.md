# Evaluate Swing Displays With a Coach

Start with a question the player can answer from a replay. For example,
“Did the hands slow before the club changed direction?” Ask the player
to point to the evidence, then repeat the task with a second view. Record
how often the coach has to explain a label, a missing reading or the
chosen clock. A more attractive chart can still make that task harder.

The [review map](#review-map) links independent experiments. A pull
request describes a proposed change. Check its current status before
assuming that a particular control has shipped. The first exercise works
with [Compare Two Swings](trace_review.md) on its own.

## Five Minutes With Two Known Signals

Run this example in a fresh working directory with the repository's Python
environment available. It writes two synthetic GolfMetrics exports. The
files contain the same triangular speed pulse on different sample clocks.
The second clock begins seven seconds later. One observation is missing.
The strike is an assigned event for this exercise.

```python
import json
from pathlib import Path

import numpy as np

from src.shared.python.biomechanics.golf_trajectory import GolfMetrics, MetricChannel


def example(name, rate, origin):
    strike = rate // 10
    index = np.arange(2 * strike + 1)
    speed = 10.0 - 100.0 * np.abs(index - strike) / rate
    if name == "player":
        speed[strike + rate // 20] = np.nan
    pulse = MetricChannel(speed, "m/s", "Synthetic triangular pulse", label="Speed")
    report = GolfMetrics(
        times=origin + index / rate,
        channels={"speed": pulse},
        summaries={},
        unavailable={},
        source=f"Synthetic {name}",
        world_frame="lab",
        events={"strike": strike},
        calibration_id="teaching-example",
    )
    with Path(name + ".json").open("x", encoding="utf-8") as output:
        json.dump(report.to_dict(), output, allow_nan=False)


example("reference", 250, 0)
example("player", 200, 7)
```

1. In **Biomechanics Explorer**, open **Compare Two Swings**. Load
   `reference.json` as A and `player.json` as B. Choose the ±100 ms window.
   The peaks should coincide at zero, each reading 10 m/s. The difference
   should be zero. The event indices are 25 and 20.
2. Use the arrow keys to step forward one sample on A. A reads 9.6 m/s
   at +4 ms and B reads 9.5 m/s at +5 ms. The −0.1 m/s difference comes
   from the clocks. Ask the coach to find the two offsets.
3. Drag to +50 ms. B should show a gap. A measured zero at the end of
   the pulse has a different meaning. Swap the files and verify that the
   gap follows the recording.
4. With the sustained peaks prototype, use the 10 ms step limit and
   choose 25 ms. The best complete interval is centered at zero and
   averages 9.375 m/s for both. At 200 ms only A can supply a complete
   interval. Withhold the difference. The original plot should still work.
5. In the **Event Sheet** prototype, save the strike as JSON and SVG.
   Move the cursor to the gap and save the sheet again. The strike
   readings, zero offsets and sample indices should stay unchanged.
   The cursor inspects a time. The sheet reads recorded event samples.

## Choose a Starting Point

- **A lesson from two recordings**. In the combined comparison draft,
  choose **Try Driver and Iron**, then **Choose Review Tools → Timing**.
  Check the midpoint from top to impact. Both recordings land on sample
  436, but the iron takes about 8.66 ms longer to reach that point.
  Under **Lesson**, include top and both impact estimates in the event
  sheet. Set **Align At** to **Tour Baseline Impact**. The first impact
  estimate should be 2.78 ms earlier in the driver and 5.57 ms earlier
  in the iron. Ask which estimate the player would put on a handout
  and how they would describe the uncertainty. The two trials use
  different clubs and cannot establish an equipment effect.
- **3D playback**. Use the local TRC span branch to open the 30-frame
  example supplied with the repository. Choose +Y and save the complete
  span. Use the same file as a reference against itself before trying
  another player. On the marker link branch add and remove a connection.
  On the P1–P10 branch mark one frame and check its sample index after
  export. Evaluate each change separately.
- **Follow the wrist**. Choose the linked ribbon draft to use the
  combined viewer with marker styling. Pick the shoulder and wrist on
  the same arm. Pause, **Save A** and **Focus Second Marker**. Check the
  wrist's neighbors before and after a visual link edit. Undo the edit,
  orbit and **Recall A**. Ask the player to show where the wrist was five
  frames ago. The shoulder-to-wrist ribbon skips the elbow, so use a
  separate elbow marker to discuss its position.
- **Keep the wrist in view**. In the fixed camera draft, save the whole
  swing in A. Mark the top and estimated strike as the loop limits.
  In **Frame Marker**, select the wrist and **Fit Marker Path**, then save
  B. Play the loop twice, once in each view. Ask which body landmarks the
  player needs to see to explain the wrist path. Try a longer interval
  and fit again if the marker leaves the screen.
- **Take home a session**. Use the printable session draft to load a
  reference and three or more repeats with the same two events. Choose
  **Compare Paired Changes**. Check the exclusions before confirming
  the comparison. Under **Check Endpoint Timing**, try one sample and
  then three. Ask which rows still have complete coverage. Select a row
  and choose **Prepare Session Handout**. Preview the focused trial, then
  include every swing. The session median should stay fixed. Check the
  cue and labels for names and print with browser headers turned off.
- **Read both elbows**. Use the local optical exporter on a Y-up clip
  with the required shoulder, elbow and wrist markers. Check the event
  estimates against the video. Open the export and a saved example in
  the two-channel draft. Plot right elbow angle horizontally and left
  vertically. Turn on **Equal Axis Scales**. At a crossing, step through
  consecutive samples and use the time plot to identify the pass.
  Check for gaps before interpreting a change in direction.
- **A video lesson**. In the combined video draft, trace the club and
  pin the same position as a still. Add a cue at that player time.
  Reopen the cue and check the shown frame against the pinned still.
  If the camera pans, ask which part of the path could be camera motion.
- **Two stills or one sequence**. On the still alignment branch, open
  the same clip twice. Pin the same instant in both views. Align two
  fixed marks, then check a third. Repeat three times to estimate the
  effect of mark placement. On the exposures branch, open a stationary
  camera recording at 800 ms with five pictures 40 ms apart. Verify the
  earliest request is at 640 ms. Check each still before interpreting
  the composite. At 30 frames per second, try 5 ms spacing and look for
  duplicate pictures.
- **Change the reference**. Open Session Map with the same set of
  attempts against two different references. Read the middle column.
  Check the sign, units and supported count for each. Try zero timing
  tolerance and inspect the missing cells away from the event. Ask the
  player which statements depend on the reference or timing tolerance.
- **Recheck a personal range**. Load just the player clip. Open
  **Personal Event Range** and choose limits with the player. Start with
  one sample on either side, then try three. Check which original values
  explain the result. Save the plan and load it against another clip.
  Change the measurement unit in a test copy of the plan and verify that
  the application refuses to apply it.
- **Test the recording rate**. In the club rotation report, compare
  the halfway time over a 75 ms window at native resolution and a lower
  common rate. Try every possible starting sample. If the sign reverses,
  keep the range and show the original traces before discussing timing.
- **A matching result**. Open the receipt comparison. Check the actual
  input and marker definitions before interpreting errors. The reported
  candidate identifier can describe a model or bundle. The capture label
  can be a club type. Neither establishes that the two runs processed the
  same recording. Both runs must name a model profile. With either
  profile missing, verify the comparison hides paired fit readings and
  differences. Look up each receipt individually.
- **A reference cohort**. Use the event distribution with one import per
  golfer. Use five synthetic readings of 1 through 5 for the first golfer, one
  reading of 9 for a second and readings of 13 and 17 for a third. Their
  three medians are 3, 9 and 15. Check that the group median is 9 even
  though the first golfer supplied most of the swings.

## Check a Recording Before Discussing a Fit

Use the individual proposals below. A control described in one branch
can be absent in another. Try the recording and the exported picture
in the same lesson when evaluating a combined build.

1. In the desktop **Matched Swing Browser**, choose **Find Runs by
   C3D**. Try the bundled driver and iron recordings. Compare the count
   of exact matches with the number of runs that identify their original
   recording. Choose one engine. Does the coach still see the overall
   count while narrowing the table? Check the verdict before interpreting
   the fit. A match identifies the declared input. Judge fit quality separately.
2. Select a multi-image animation. At a narrow window width choose
   **Player height** of 320 pixels. Pause and drag the divider to widen
   the player. Check that the axes, verdict, marker legend and plotted
   points remain accessible. Use Select All on the receipt path to copy
   the full identifier. Find an example with no animation and verify
   that the prior image disappears.
3. Choose quarter speed. **Pin image** near the point to discuss.
   Resume playback, then return to the pinned image. Step backward and
   forward. Compare the image number with any chart labels. A GIF can
   show every sixth observation. In that case GIF image 26 could show
   measurement index 150. Use the source clock to quote a time.
4. Choose **Save Image** and a new filename. Open the PNG at native
   resolution. Check that no browser controls appear in the image.
   Inspect the chart itself for private annotations before sharing it.
   Keep the recording, measurement method and verdict in the lesson notes.

## Check a Measurement Across Views

- In **Video Analyzer**, use **Line Motion** on a stationary clip.
  Place the line where the glove crosses a contrasting background.
  Start **Capture Playback**, then stop and inspect the strip.
  Verify a change against the corresponding picture. A pixel change
  alone does not identify which body part crossed the line.
- For **Compare Lengths**, draw two strips of tape on the same flat
  board facing the camera. If the reference spans 100 pixels and the
  second strip spans 50, try a two-pixel endpoint radius. Expect a
  central ratio of 50% and bounds near 44.2% and 56.3%. Increase the
  radius to 12.5 pixels. The interval now permits equal lengths.
- In **Compare Two Swings**, choose **Compare Paths** for compatible
  world positions. Step on each recording's clock. Change projection
  and check that the three-dimensional distance from the event stays
  constant at the same sample. A change in the plotted span can be a
  change in viewing angle.
- On the displacement sheet, compare a 100 ms interval and a 200 ms
  interval ending at the same event. Move each endpoint independently
  by one sample. Keep the point definition, actual elapsed time and
  missing-data count with each conclusion. Straight-line displacement
  can be small even when the path loops through a large region.

## Check Two Views and Two Clocks

Save each of these synthetic one-joint recordings as a separate JSON
file. The exaggerated distances make sign and axis mistakes easy to see.
They have no clinical or performance meaning.

**Primary** uses a 100 Hz Z-up frame.

```json
{"schema_version":"kinematics-3d/1","frame_rate_hz":100,"up_axis":"z",
 "joints":[{"name":"Hand","parent":null}],
 "frames":[[[1,1,1]],[[2,3,4]],[[3,3,5]],[[4,3,6]]]}
```

**Reference** uses a 50 Hz Y-up frame with a different origin.

```json
{"schema_version":"kinematics-3d/1","frame_rate_hz":50,"up_axis":"y",
 "joints":[{"name":"Hand","parent":null}],
 "frames":[[[10,6,4]],[[12,10,2]]]}
```

Open **Motion Capture → Review Local 3D Clip** with the primary file.
Test each feature on the corresponding branch in the review map.

- **Paired Views**. Pin frame 1 and step to frame 2. At zero degrees,
  look for +1 m along the target, −2 m across and +3 m up. Rotate to
  +90°. Only the first two readings should change, to +2 m and +1 m.
- **Compare Local Swing**. Load the reference. Leave both events at
  frame 1. At primary frame 2 the reference sample is 10 ms earlier.
  At frame 3 both clips read +4 m of height change at +20 ms. At
  frame 4 the reference has ended. Check whether the player notices
  the missing comparison without prompting.
- **Pin Time Ruler**. Use frame 2 as zero and enter +5 ms. At 100 Hz
  this is halfway between two frames. The earlier sample wins, so the
  cursor stays at zero. Try −5 ms and look for frame 1 at −10 ms.
  Choose **Out and Back** at 0.1×. The signed time should increase
  and then decrease as the recording plays in both directions.
- **Discuss the result**. The equal heights at +20 ms cannot establish
  that the two swings followed the same path between samples. Ask the
  player which observation would require a higher-rate reference.

## Read the Angle Convention

Open the following synthetic recording in the three-marker angle branch.
The middle point B is the vertex. These points describe a geometry test.

```json
{"schema_version":"kinematics-3d/1","frame_rate_hz":100,"up_axis":"y",
 "joints":[{"name":"A","parent":null},{"name":"B","parent":null},
           {"name":"C","parent":null}],
 "frames":[[[1,0,0],[0,0,0],[-1,0,0]],[[1,0,0],[0,0,0],[0,0,0]],
           [[1,0,0],[0,0,0],[0,0,1]]]}
```

1. Open **Marker Angle**. At frame 1 choose **Pin Angle**. The
   included angle is 180°. The points form a straight line.
2. Step to frame 2. C coincides with B. The angle is undefined, so the
   trace should break. The pin still refers to frame 1.
3. At frame 3 the two rays meet at 90°. The change reads −90°.
   Select **Bend From Straight**. The change now reads +90°.
   Ask the player to explain the change in sign before interpreting
   measurements from their own recording.

## A Lesson in Three Passes

| Pass | Coach task | What to observe |
| --- | --- | --- |
| Watch | Mark an event and replay a short loop. Change speed, then step backward to the mark. | Check that image, timestamp and measurements return to the same sample. Try the phone drawer and a keyboard. |
| Explain | Show one signal and one visual guide. Ask the player to identify what moved and by how much. | Repeat with the reference hidden. Record the player's units, side and time anchor. Watch for unintentional scale changes. |
| Compare | Change one variable, such as the camera direction, event placement or smoothing window. | Write down which conclusions survive. Keep a conclusion provisional if its sign changes within plausible marking uncertainty. |

Give each option the same clip, starting position and task. Alternate
which view comes first. Count wrong-side and wrong-frame readings, time
to the correct sample, unintended actions, and whether the player can
describe the result without help. Repeat with a gap, a left-handed clip
and a slower capture. Retain the coach's preferred layout and the one
cue they would put on the printed report.

## Check the Reference Before Comparing Players

- Establish the recording identity and the run that actually processed
  it. Check the raw count, observed rows, sample rate, missing channels,
  units, handedness, club and capture convention. A successful file
  read alone cannot establish a successful match.
- For sectioned RW3 data, preserve the original rows when the declared
  count differs. Investigate the discrepancy before indexing events.
  A sensor axis needs a known mounting and calibration to become an
  anatomical axis. Keep the fit verdict and observation coverage visible.
- Align comparable events. Distinguish a marked strike, a last sample
  before measured contact and a speed maximum. Use both directions of a
  one-sample perturbation. Compare actual elapsed time before interpreting
  a phase-normalized plot.
- Prefer a same-player baseline first. For a professional comparison,
  keep the club, view, method, event definitions and recording speed
  comparable. Count players as well as swings. Reduce repeated views of
  one shot before aggregating by player so one prolific source cannot
  dominate. Label a single optical driver as one reference.
- A camera projection loses depth. Check the same elbow from a second
  view before interpreting a lead–trail difference. Changing a coordinate
  frame, marker triplet or angle definition changes the question.
- Keep recordings, individual results and exported study files in the
  authorized data store. Use synthetic data when filing reproducible bugs.

## Public Product and Research Notes

Vendor pages describe workflows. They do not validate metric equivalence
or fix an appropriate target for an individual golfer.

| What the source describes | How to test it here |
| --- | --- |
| [Gears](https://www.gearssports.com/golf-swing-biomechanics/) and [Onform](https://onform.com/sports/golf/) show synchronized comparisons and multi-angle replay. | Anchor two recordings, change playback speed and check that a reverse step removes future trail points. |
| [V1](https://v1sports.com/v1-golf-app) and [Swing Profile](https://www.swingprofile.com) describe drawing, traces and sequence views. | Pin a pose and verify the annotation after letterboxing, resizing and printing. |
| [Sportsbox Coach](https://www.sportsbox.ai/coach) describes player goals and comparisons. | Name the reference, preserve units and give the coach control over which comparisons appear. |
| [Swing Catalyst](https://swingcatalyst.com/dual-pressure-plates-the-ground-tells-the-truth) distinguishes load distribution and center of pressure. | Use recorded foot forces and a center trace. A point and a resultant force cannot reconstruct a sole pressure image. |
| [TrackMan club path](https://www.trackman.com/blog/golf/club-path) and [face to path](https://www.trackman.com/blog/golf/face-to-path) use physical right and left. | Try a left-handed positive in-to-out source. The overhead arrow should point left. Check the tracked point and instant before comparing numbers. |
| [TrackMan spin loft](https://www.trackman.com/blog/golf/spin-loft) describes a 3D angle. | Change horizontal face orientation while keeping attack and dynamic loft fixed. Avoid inferring spin loft from a vertical drawing alone. |

For pose timing, [GolfDB](https://arxiv.org/abs/1903.06528) illustrates
the sensitivity of event labels at video rates. A single annotated frame
at 30 fps spans roughly 33 ms. Check recording speed and duplicate views
before using such annotations in a reference library.

[Different X-factor methods](https://pubmed.ncbi.nlm.nih.gov/23463985/)
can yield different values. The [angular velocity component](https://pubmed.ncbi.nlm.nih.gov/31741482/)
can also change apparent sequencing. Keep shoulder-line and trunk measures
separate and record which rotation component supplied each peak.
[Planarity varies with the tracked point](https://pubmed.ncbi.nlm.nih.gov/22900396/).
[Shaft stiffness experiments](https://pubmed.ncbi.nlm.nih.gov/26967490/)
also illustrate why grip and head motion need separate labels.

## Review Map

Start with the clock, input checks and navigation. Test each feature on
its own branch, then test the interactions used in a real lesson. Review
the marker documentation split before combining the optical chapters.
The tablet details fix matters at widths from 1024 through 1279 pixels.

### Check Dependencies Before Review

The closed [playback bundle #17718](https://github.com/D-sorganization/UpstreamDrift/pull/17718)
provides historical context. Review the individual playback changes.
The closed [original receipt comparison #17722](https://github.com/D-sorganization/UpstreamDrift/pull/17722)
allowed differences with missing profiles. Use #17781 for that exercise.

These draft branches depend on work outside the main branch. Check their
current bases and the complete diff before testing or integrating.

- #17755 targets #17718 and serves as a demonstration of the archived
  bundle. #17757 targets #17714 for saved cameras.
- #17762 targets #17742 for the optical examples.
- #17771 targets #17712. #17774 targets #17771. #17779 targets #17774.
  Test this sequence from the event distribution through paired changes,
  endpoint shifts and printing.
- #17776 targets #17764 for the mobile test fixture.

### Set up the Workspace

| Task | Pull requests |
| --- | --- |
| Run overlapping mobile audits | [fixture port contention #17776](https://github.com/D-sorganization/UpstreamDrift/pull/17776) |
| Check mobile startup | [Lighthouse fixture #17764](https://github.com/D-sorganization/UpstreamDrift/pull/17764), [dashboard accessibility #17767](https://github.com/D-sorganization/UpstreamDrift/pull/17767), [deferred 3D engine #17769](https://github.com/D-sorganization/UpstreamDrift/pull/17769) |
| Keep controls reachable | [compact menu #17581](https://github.com/D-sorganization/UpstreamDrift/pull/17581), [tablet details #17605](https://github.com/D-sorganization/UpstreamDrift/pull/17605), [keyboard return #17661](https://github.com/D-sorganization/UpstreamDrift/pull/17661), [mobile simulation #17664](https://github.com/D-sorganization/UpstreamDrift/pull/17664) |
| Check launch and capture | [launcher manifest #17617](https://github.com/D-sorganization/UpstreamDrift/pull/17617), [lazy video analysis #17632](https://github.com/D-sorganization/UpstreamDrift/pull/17632), [iron clock #17601](https://github.com/D-sorganization/UpstreamDrift/pull/17601), [capture clock #17645](https://github.com/D-sorganization/UpstreamDrift/pull/17645) |
| Verify input identity | [RW3 table audit #17569](https://github.com/D-sorganization/UpstreamDrift/pull/17569), [marker documentation split #17668](https://github.com/D-sorganization/UpstreamDrift/pull/17668), [request-specific readings #17677](https://github.com/D-sorganization/UpstreamDrift/pull/17677) |

### Build a Video Lesson

| Task | Pull requests |
| --- | --- |
| Build a lesson from a trace | [combined video #17748](https://github.com/D-sorganization/UpstreamDrift/pull/17748) |
| Start with clean detections | [clip isolation #17618](https://github.com/D-sorganization/UpstreamDrift/pull/17618), [OpenPose coordinates #17623](https://github.com/D-sorganization/UpstreamDrift/pull/17623), [landmark scores #17620](https://github.com/D-sorganization/UpstreamDrift/pull/17620) |
| Check the clock | [confidence timeline #17615](https://github.com/D-sorganization/UpstreamDrift/pull/17615), [timed forces #17613](https://github.com/D-sorganization/UpstreamDrift/pull/17613), [measurement sync #17653](https://github.com/D-sorganization/UpstreamDrift/pull/17653) |
| Annotate the motion | [guides #17579](https://github.com/D-sorganization/UpstreamDrift/pull/17579), [hand and club traces #17627](https://github.com/D-sorganization/UpstreamDrift/pull/17627), [pinned angles #17622](https://github.com/D-sorganization/UpstreamDrift/pull/17622), [both sides #17673](https://github.com/D-sorganization/UpstreamDrift/pull/17673) |
| Compare positions | [dual video #17567](https://github.com/D-sorganization/UpstreamDrift/pull/17567), [wipe and blend #17633](https://github.com/D-sorganization/UpstreamDrift/pull/17633), [player-weighted tempo #17669](https://github.com/D-sorganization/UpstreamDrift/pull/17669) |
| Share a lesson | [print a sequence #17585](https://github.com/D-sorganization/UpstreamDrift/pull/17585), [ordered cues #17643](https://github.com/D-sorganization/UpstreamDrift/pull/17643), [saved layouts #17635](https://github.com/D-sorganization/UpstreamDrift/pull/17635) |

### Compare Timing and Signals

| Task | Pull requests |
| --- | --- |
| Compare like moments | [timing sheet #17560](https://github.com/D-sorganization/UpstreamDrift/pull/17560), [aligned traces #17562](https://github.com/D-sorganization/UpstreamDrift/pull/17562), [repeatability #17576](https://github.com/D-sorganization/UpstreamDrift/pull/17576), [signal strips #17637](https://github.com/D-sorganization/UpstreamDrift/pull/17637) |
| Change one timing assumption | [smoothing #17582](https://github.com/D-sorganization/UpstreamDrift/pull/17582), [rotation window #17607](https://github.com/D-sorganization/UpstreamDrift/pull/17607), [event shifts #17641](https://github.com/D-sorganization/UpstreamDrift/pull/17641), [quiet threshold #17671](https://github.com/D-sorganization/UpstreamDrift/pull/17671), [sustained peaks #17675](https://github.com/D-sorganization/UpstreamDrift/pull/17675) |
| Review support and delivery | [foot loads #17586](https://github.com/D-sorganization/UpstreamDrift/pull/17586), [paired shots #17649](https://github.com/D-sorganization/UpstreamDrift/pull/17649), [impact directions #17678](https://github.com/D-sorganization/UpstreamDrift/pull/17678) |

### Inspect a Reconstruction

| Task | Pull requests |
| --- | --- |
| Fit the wrist across a loop | [fixed marker camera #17757](https://github.com/D-sorganization/UpstreamDrift/pull/17757) |
| Follow two markers | [swing ribbon #17750](https://github.com/D-sorganization/UpstreamDrift/pull/17750), [marker styling #17753](https://github.com/D-sorganization/UpstreamDrift/pull/17753), [linked ribbon #17755](https://github.com/D-sorganization/UpstreamDrift/pull/17755) |
| Navigate the recording | [slow motion #17558](https://github.com/D-sorganization/UpstreamDrift/pull/17558), [reverse replay #17732](https://github.com/D-sorganization/UpstreamDrift/pull/17732), [pinned trails #17578](https://github.com/D-sorganization/UpstreamDrift/pull/17578), [marker gaps #17647](https://github.com/D-sorganization/UpstreamDrift/pull/17647), [stance overlay #17588](https://github.com/D-sorganization/UpstreamDrift/pull/17588) |
| Check a match | [recorded and fitted markers #17573](https://github.com/D-sorganization/UpstreamDrift/pull/17573), [observed residuals #17656](https://github.com/D-sorganization/UpstreamDrift/pull/17656), [error map #17657](https://github.com/D-sorganization/UpstreamDrift/pull/17657) |
| Inspect the result | [matched replay #17593](https://github.com/D-sorganization/UpstreamDrift/pull/17593), [GIF decoding #17595](https://github.com/D-sorganization/UpstreamDrift/pull/17595), [turn at events #17597](https://github.com/D-sorganization/UpstreamDrift/pull/17597) |
| Compare body definitions | [separation #17591](https://github.com/D-sorganization/UpstreamDrift/pull/17591), [coordination #17600](https://github.com/D-sorganization/UpstreamDrift/pull/17600), [relative orientations #17625](https://github.com/D-sorganization/UpstreamDrift/pull/17625), [rotation directions #17651](https://github.com/D-sorganization/UpstreamDrift/pull/17651) |
| Inspect a path | [planes #17603](https://github.com/D-sorganization/UpstreamDrift/pull/17603), [waist positions #17609](https://github.com/D-sorganization/UpstreamDrift/pull/17609), [hand paths #17630](https://github.com/D-sorganization/UpstreamDrift/pull/17630) |
| Follow the club | [delivery strobes #17640](https://github.com/D-sorganization/UpstreamDrift/pull/17640), [head relative to grip #17659](https://github.com/D-sorganization/UpstreamDrift/pull/17659), [rotation components #17665](https://github.com/D-sorganization/UpstreamDrift/pull/17665) |

### Compare Recordings and Prepare Reports

| Task | Pull requests |
| --- | --- |
| Compare 3D recordings | [paired projections #17708](https://github.com/D-sorganization/UpstreamDrift/pull/17708), [event-aligned clips #17710](https://github.com/D-sorganization/UpstreamDrift/pull/17710) |
| Inspect video detail | [local magnifier #17700](https://github.com/D-sorganization/UpstreamDrift/pull/17700) |
| Read a time series | [cursor ties #17682](https://github.com/D-sorganization/UpstreamDrift/pull/17682), [grip force and moment components #17684](https://github.com/D-sorganization/UpstreamDrift/pull/17684), [wrist and forearm events #17688](https://github.com/D-sorganization/UpstreamDrift/pull/17688), [timing of motion buildup #17690](https://github.com/D-sorganization/UpstreamDrift/pull/17690) |
| Prepare a lesson | [open a report package #17692](https://github.com/D-sorganization/UpstreamDrift/pull/17692), [reuse plot choices #17702](https://github.com/D-sorganization/UpstreamDrift/pull/17702), [save a lesson PDF #17694](https://github.com/D-sorganization/UpstreamDrift/pull/17694) |
| Verify report identity | [selected match #17686](https://github.com/D-sorganization/UpstreamDrift/pull/17686), [custom plot IDs #17696](https://github.com/D-sorganization/UpstreamDrift/pull/17696) |
| Check the underlying model | [native preload tests #17698](https://github.com/D-sorganization/UpstreamDrift/pull/17698), [historical grip replay #17704](https://github.com/D-sorganization/UpstreamDrift/pull/17704) |
| Exercise the training dialog | [active modal regression #17706](https://github.com/D-sorganization/UpstreamDrift/pull/17706) |
| Inspect recorded motion | [marker speed and travel #17726](https://github.com/D-sorganization/UpstreamDrift/pull/17726), [reusable marker links #17728](https://github.com/D-sorganization/UpstreamDrift/pull/17728) |
| Control framing and motion | [two cameras #17714](https://github.com/D-sorganization/UpstreamDrift/pull/17714), [rotating segments #17716](https://github.com/D-sorganization/UpstreamDrift/pull/17716) |
| Save a marked sequence | [P1–P10 sheet #17720](https://github.com/D-sorganization/UpstreamDrift/pull/17720) |
| Check an export or a fit | [local TRC spans #17724](https://github.com/D-sorganization/UpstreamDrift/pull/17724), [compare matching receipts #17781](https://github.com/D-sorganization/UpstreamDrift/pull/17781) |
| Weight each reference golfer equally | [event distribution #17712](https://github.com/D-sorganization/UpstreamDrift/pull/17712) |
| Navigate by signed time | [pin a time ruler #17734](https://github.com/D-sorganization/UpstreamDrift/pull/17734) |
| Compare three points | [three-marker angle #17738](https://github.com/D-sorganization/UpstreamDrift/pull/17738) |
| Follow a session from analysis to print | [paired changes #17771](https://github.com/D-sorganization/UpstreamDrift/pull/17771), [endpoint timing #17774](https://github.com/D-sorganization/UpstreamDrift/pull/17774), [printable session #17779](https://github.com/D-sorganization/UpstreamDrift/pull/17779) |
| Read both arms from a local trial | [optical arm exporter #17762](https://github.com/D-sorganization/UpstreamDrift/pull/17762), [two-channel plot #17760](https://github.com/D-sorganization/UpstreamDrift/pull/17760) |
| Open two measured example files | [driver and iron #17742](https://github.com/D-sorganization/UpstreamDrift/pull/17742) |
| Compare progress between events | [phase checkpoints #17740](https://github.com/D-sorganization/UpstreamDrift/pull/17740) |
| Build a handout from the examples | [combined comparison #17744](https://github.com/D-sorganization/UpstreamDrift/pull/17744) |
| Check time above an event threshold | [event bands #17746](https://github.com/D-sorganization/UpstreamDrift/pull/17746) |
| Print an event comparison | [recorded event sheet #17730](https://github.com/D-sorganization/UpstreamDrift/pull/17730) |
| Keep the host appearance | [launcher style isolation #17736](https://github.com/D-sorganization/UpstreamDrift/pull/17736) |
| Compare individual frames | [align swing stills #17794](https://github.com/D-sorganization/UpstreamDrift/pull/17794), [swing exposures #17797](https://github.com/D-sorganization/UpstreamDrift/pull/17797) |
| Compare a practice set | [session map #17796](https://github.com/D-sorganization/UpstreamDrift/pull/17796) |
| Check timing at a common rate | [club rotation sampling #17786](https://github.com/D-sorganization/UpstreamDrift/pull/17786) |
| Check interchange and rendering | [C3D axes and units #17787](https://github.com/D-sorganization/UpstreamDrift/pull/17787), [active plotting tests #17790](https://github.com/D-sorganization/UpstreamDrift/pull/17790), [grip model fragments #17791](https://github.com/D-sorganization/UpstreamDrift/pull/17791) |
| Test a personal interval | [personal event range #17799](https://github.com/D-sorganization/UpstreamDrift/pull/17799) |
| Check tool controls | [route test reliability #17801](https://github.com/D-sorganization/UpstreamDrift/pull/17801) |
| Inspect video evidence | [line motion #17803](https://github.com/D-sorganization/UpstreamDrift/pull/17803), [compare lengths #17805](https://github.com/D-sorganization/UpstreamDrift/pull/17805) |
| Compare position changes | [world paths #17807](https://github.com/D-sorganization/UpstreamDrift/pull/17807), [displacement sheet #17809](https://github.com/D-sorganization/UpstreamDrift/pull/17809) |
| Trace a fit to its input | [recording lookup #17814](https://github.com/D-sorganization/UpstreamDrift/pull/17814) |
| Inspect a desktop animation | [adaptive playback #17816](https://github.com/D-sorganization/UpstreamDrift/pull/17816), [image cue #17818](https://github.com/D-sorganization/UpstreamDrift/pull/17818), [PNG export #17820](https://github.com/D-sorganization/UpstreamDrift/pull/17820) |
