# Shoulder Plane and Bilateral Connector Review

The headless review command extends the shared `momentum.overlays` geometry
from #18500. It renders joint-centre studies for #18494 without depending on
the separate momentum renderer or importing Qt. Matplotlib uses `Agg`.

```powershell
python3 -m scripts.render_shoulder_review --pose INPUT.npz --out LOCAL_OUTPUT --label Golfer
```

Use `--connectors shoulders hips` to select links or `--connectors` alone to
hide every connector. The oval and highlighted shoulders remain visible.
Two PNGs show address, top, delivery and impact where those events exist,
with one fixed world-space framing per track and a shared turn/tilt trace.
Every figure is visibly stamped **PROVISIONAL INERTIA**. Missing joints,
nonfinite coordinates, invalid event indices and degenerate shoulder planes
fail before any figure is created. Matplotlib is an optional render dependency.

The layout from #18572 fills each sheet with the event row across the full
width and gives the event stills a tighter fixed world framing. Each vertical
event line on the trace is labelled with its event name above the trace panel;
events that round to the same sample share one label. The time-axis label and
the two footer lines each keep their own vertical band.

## Shoulder Openness Check at Impact

After rendering, the CLI prints a local shoulder-openness check (#18572). It
reads the fitted archive: a data check, not a renderer defect test, and it
never changes what the sheets draw. Its convention matches the spec frame
(world Z up, golfer faces -X, target line -Y, anatomical left toward -Y), so
positive turn is open toward the target for a right-handed golfer.

- `shoulder_openness_at_impact` reports shoulder-line and hip-line openness at
  the impact event relative to the first input frame, and their absolute
  separation (the line X-factor convention).
- `check_shoulder_openness` compares that separation with the cited tour row
  `x_factor_impact` (Meister et al. 2011, Table 3 hard swings: 33 +/- 6 deg,
  ten male professionals with their own 5-iron) through the swing report
  package's reference table (`metric_flags`), whose 95% prediction interval
  here is about 18.8 to 47.2 deg.
- `--club` selects the club; only clubs with their own row in
  `reference_ranges.csv` have a range, and another club reports
  `no_reference` instead of borrowing the 5-iron row.
- Meister et al. report the pelvis leading through the downswing and the upper
  torso at impact relatively parallel to the intended line of flight (Figure 3
  professional mean near square). A near-square shoulder line at impact is
  therefore consistent with the cited tour data; the separation and the hip
  line carry the check. Archive joint centres (upper-arm and thigh origins)
  are proxies for the acromion and ASIS landmarks of the cited definition.
- The printed numbers are private capture measurements: keep them in the local
  terminal, never in issues, pull requests or figures. Without an impact
  event the CLI prints "unavailable".

## Input and Geometry Contract

Inputs use the dynamics archive's `t`, `joint_child`, `joint_pos`, `ev_names`
and `ev_frames`. World coordinates are metres, Z up; times are seconds.
Fractional exporter event indices select the nearest sample (`numpy.rint`,
ties to even); the maximum timing quantisation is half a local sample step.
Left/right are anatomical. Hip, knee, shoulder and elbow centres are the
origins of `thigh`, `shank`, `upper_arm` and `elbow_forearm`, respectively,
with `l_`/`r_` prefixes. Wrists are the `hands_grip` and `r_wrist_link` origins,
not the forearm twist joints. No moments or inertias enter this calculation.

The shared `shoulder_board` constructs an oval centred between the shoulders,
with its major axis along the shoulder line. Its normal is the trunk vector
from mid-hips projected perpendicular to that line. The major radius is 0.65
times shoulder width; the minor radius is 0.38 times the major radius.
This is an inferred kinematic plane, not a measured scapulothoracic plane.
The shared `shoulder_series` computes unwrapped azimuth relative to the first
input frame and signed left shoulder elevation above horizontal, in degrees.
The first frame need not equal the named address event; the trace says so.

## Evidence and Limits

`tests/unit/momentum/test_shoulder_review.py` uses synthetic archives only:
anatomical mapping, finite/shape/time/event contracts, optional connector
selection, headless image dimensions plus stamp metadata, labelled trace event
lines, separated header, time-axis label and footer bands, unclipped larger
event stills, and the openness check against the cited Meister et al. (2011)
range. Open the rendered images for visual review; image existence does not
qualify model dynamics.
Private captures, figures, source paths and derived values stay outside Git
and PRs. Fitted joint centres are labelled adjusted; the shoulder plane is
labelled inferred. Independent wrist and clubface angles are absent.
These schematics omit the skin, hands, feet and club; they are joint-centre
diagnostics. Native avatar appearance and dynamic acceptance require their
own evidence. Barb's visual review remains required for delivery acceptance.
