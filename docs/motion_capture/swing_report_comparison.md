# Swing Report Command and API

One service reports a swing and compares two (#17825). The `swing-report` command
and the API call the same functions, so they give the same numbers. The
quantities and their error bounds are defined in
[Swing Capture Conventions](swing_capture_conventions.md).

## Usage

```bash
swing-report before.json --out before-report.json
swing-report before.json --compare after.json --out comparison.json
swing-report driver.json --compare iron.json --pairing shot_type
```

Differences are the `--compare` input minus the first input. `--out` writes the
full JSON result and never overwrites a file. Exit codes: `0` success, `1` the
content breaks its contract, `2` usage or unreadable input.

| Route                          | Body                                 | Result              |
| ------------------------------ | ------------------------------------ | ------------------- |
| `POST /swing-report/capture`   | `input`                              | Swing report        |
| `POST /swing-report/compare`   | `baseline`, `comparison`, `pairing?` | Comparison JSON     |
| `POST /swing-report/portfolio` | `document`                           | Portfolio page data |

The routes take documents only. They never open a file named in a request.

## Inputs

- **Swing report** (`kind: swing`): saved with `--out`. Holds the capture
  manifest, the peak order in each sequence convention, the curves, and the lines
  for 3D playback.
- **Capture manifest**: `swing-report-manifest-v1`. Event values only, so a
  comparison has no curves.
- **Averaged reference** (`kind: averaged`): event values with bounds, for
  comparison only. Curves, sequence metrics and values without an event are
  refused, because averaging blurs the timing between swings.
- **Capture declaration** (`kind: capture`, command only): names a motion file
  and states what cannot be read from it.

```json
{
  "kind": "capture",
  "label": "Driver",
  "source": "driver.c3d",
  "landmarks": {
    "segments": {
      "pelvis": { "up": ["PELB", "PELT"], "right": ["PELL", "PELR"] }
    },
    "clubhead": "HEAD",
    "up_axis": "+Z"
  },
  "context": {
    "handedness": "right",
    "address_s": 0.0,
    "impact_s": 1.1,
    "finish_s": 1.4,
    "plane_window_s": [0.9, 1.1],
    "rotation_limit_rad": 0.01
  }
}
```

`source` is relative to the declaration. `.rw3` files are still refused until
their schema is verified (#17412).

An averaged reference looks like this:

```json
{
  "kind": "averaged",
  "schema_version": "1.0.0",
  "label": "Synthetic Average",
  "sample_count": 12,
  "events": { "Top": { "from_impact_ms": -270.0, "limit_ms": 15.0 } },
  "metrics": {
    "lead_flexion_top": {
      "units": "deg",
      "value": 5.0,
      "bounds": [1.0, 9.0],
      "provenance": "measured",
      "event": "Top"
    }
  }
}
```

## Portfolio

A portfolio holds several reports and says which to compare. The route checks it and
returns the data for one page: each report, the tilt of its swing plane, every
comparison, and the wrist labels.

```json
{
  "kind": "portfolio",
  "schema_version": "1.0.0",
  "title": "Driver Review",
  "reports": [
    { "id": "before", "report": {}, "video": null },
    { "id": "after", "report": {}, "video": null }
  ],
  "comparisons": [
    { "baseline": "before", "comparison": "after", "pairing": null }
  ]
}
```

- `report` is an embedded document of any kind above except a declaration. File names
  are refused.
- `video` is null, or `media` (an embedded MP4 or WebM as a `data:` address) and
  `impact_s`, the time of Impact in the video.
- A portfolio takes at most 50 reports and 50 comparisons, and each pair once. Its
  videos together take at most 64 MiB of base64 text, about 48 MB of video. The web
  API also limits a request to 10 MB.

### Offline Page

```bash
swing-report before.json --compare after.json --html review.html
```

`--html` writes one new file that opens without a network: a card for each swing with
its key numbers, limits and sources, and a card for each comparison. A swing card
opens the swing's own page, which has an address to bookmark. Its tabs show the peak
order in each convention, wrists, X-Factor, shaft, and every metric or the reason it is
missing. The sequence opens on the swing plane, and one click reads it in another
convention. The page blocks every script but its own, and embedded numbers keep seven
digits. An existing file is never replaced.

### Reading the Curves

Choose Address, Top, P6 or Impact, use the slider, or select a point on a chart.
Every chart follows the same elapsed time. The dashed line marks Impact at zero
milliseconds. The cursor keeps its time when you switch tabs or conventions.
The front projection uses the nearest available recorded frame on the elapsed
clock. Its timestamp is shown separately from the interpolated chart values.
Convention Lab shows all four projections together. Clear a checkbox to see an
overlapping line. The scale and numeric readings stay fixed when you hide a line.

Angular velocity is in degrees per second. Wrist and X-Factor angles are in degrees.
The wrist labels follow the report, including positive ulnar deviation for uncocking.
This is the opposite sign to the radial-positive RW3 decomposition.
The cursor interpolates only between adjacent finite samples. A gap breaks the
line. If the curves were downsampled separately, use the event table for the
original measurements. Events outside the curve clock are disabled.

## 3D Playback

A swing report carries `playback`: world lines in metres with Z up, to a tenth of a
millimetre. A line runs through the points that define each captured segment, and
the club ends at the clubhead. For a MuJoCo fit, pass `lines` to
`capture_from_mujoco` and list the flexible-shaft bodies under `club` to include the
bending shaft. A missing point is null. The lines are for drawing only, and reports
saved without them still load. `playback` has its own `elapsed_ms`, counted from the
start of the capture like the curves, so the lines may be sampled differently.

## Comparison Rules

- **Time:** Impact is zero in both swings. Time is never stretched, and each
  curve sample also carries both elapsed times.
- **Events:** the timing limit is one frame of each swing, or the declared
  `limit_ms` of an averaged reference.
- **Metrics:** the bounds of a difference run from the lowest comparison minus
  the highest baseline to the highest comparison minus the lowest baseline.
- **Curves:** the comparison is interpolated linearly onto the baseline's frames
  where the two overlap. The limit adds, for each swing, the orientation error
  and the largest change to a neighboring frame, because Impact is known only to
  one frame.
- **Shading:** `exceeds_uncertainty` for a metric and `exceeds` for a curve
  sample are true only when zero lies outside those limits. Pages must shade
  from these fields and not decide again.
- **Percent:** given for peak speeds and speed gains only. A signed angle has no
  meaningful zero.
- **Missing values:** a difference that cannot be made carries its reason,
  including unequal units or events.

## Limitations

- One swing may hold at most 65,536 frames and 128 curves. The command and both
  routes refuse a larger one; the routes answer 422 (#17870).
- The bounds cover declared orientation error and frame timing. They are not
  statistical confidence intervals and say nothing about swing-to-swing
  variation; comparing single swings does not show a lasting change.
- The bounds of an averaged reference are whatever its author declared.
- Metric bounds treat Top and Impact as exact, as in the manifest. Only events
  and curves allow for a one-frame timing error.
- Validation uses synthetic motion only. No real capture has been assessed.

## Reproduction

```bash
python3 -m pytest tests/shared/reporting/swing_report/test_capture_report.py
python3 -m pytest tests/shared/reporting/swing_report/test_capture_comparison.py
python3 -m pytest tests/shared/reporting/swing_report/test_capture_cli.py
python3 -m pytest tests/shared/reporting/swing_report/test_portfolio.py
python3 -m pytest tests/unit/api/test_routes_swing_capture_report.py
```
