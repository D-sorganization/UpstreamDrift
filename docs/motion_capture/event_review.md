# Review Speed Event Sensitivity

Use this study when a small change to the quiet threshold moves the start
of the swing or a slow transition looks like a new start. The study calls
the existing one-dimensional detector without changing its defaults. It
uses one continuous speed magnitude at a time. Compare like signals only.

## From a 3D Reconstruction

After obtaining a complete `SwingSeries` from
`src.motion_capture.reconstruct.analytics.swing_series`, use the sample rate
of the reconstruction. In this example the recording was sampled at 240 Hz.

```python
from pathlib import Path

from src.motion_capture.reconstruct.event_report import event_html
from src.motion_capture.reconstruct.event_review import SpeedTrial

trial = SpeedTrial.hand_3d("Wrist midpoint", series, fps=240)
with Path("event-study.html").open("x", encoding="utf-8") as stream:
    stream.write(event_html([trial]))
```

The hand adapter is for 3D wrist midpoint speeds in m/s. It rejects
reconstruction padding with unavailable uncertainty. Do not pass the 2D
series that uses box heights per second. Inspect the original observations
for occlusion or smoothing artifacts before interpreting the timing.

## From a Speed File

Use one UTF-8 CSV per trial, up to 2 MB each. Supply the exact header
`time_s,speed` followed by 3 to 20,000 time and magnitude pairs. Use enough
digits that each interval times the sample rate equals one within 0.00001.
All samples must be finite and speeds nonnegative with a positive peak.

```bash
python -m src.motion_capture.reconstruct.event_report first.csv second.csv \
  --fps 240 --unit rad/s --out speed-review.html
```

Supported units are `m/s`, `rad/s`, `deg/s` and `1` for relative magnitudes.
Choose a rate from 1 to 2,000 Hz. The command takes one rate and unit for
all files. In Python, `SpeedTrial.from_speed` accepts paired clock and speed
arrays with explicit `fps` and `unit` for each trial. A study holds up to 12
distinctly labeled trials. No gaps are filled. Never delete missing rows
and reindex the remaining samples to make an incomplete swing look continuous.

## Read the Report

1. Begin with the detector defaults of 5% of peak speed for 150 ms. Use
   **Zoom to bottom 10%** to inspect the threshold, quiet interval and
   any other slow periods in the recording.
2. Select **Start**, **Low** or **Peak** and step through neighboring samples
   with the slider. The readout shows source seconds and elapsed milliseconds
   from the speed peak. Sample numbers are zero-based.
3. Select a cell or use the arrow keys to change settings. All trial bars use
   the same time scale and end at each trial's own speed peak. Select another
   trial to inspect it at the current setting. The displayed spread uses only
   settings with a supported ratio.
4. **Export CSV** saves every setting in input order, including candidate
   indices, times, empty ratios and rejection codes. The one-based trial
   number identifies a recording without exposing its filename. **Print**
   retains the selected setting. The HTML includes labels and the full speed
   records. Treat all outputs as sensitive.

## Timing Convention

Rows sweep 1% to 8% of each trial's peak. Columns sweep 50 to 250 ms in
50 ms steps. The detector rounds the duration to a whole sample count
with ties to even, requiring at least one sample. The proposed start is
the last frame of the last qualifying run strictly below the threshold
before the peak. The low is the minimum strictly between that start and
peak, searching back at most half a second from the peak with a minimum
search width of two samples.

The split is (low − start) / (peak − low) on this uniform clock. The
study withholds it for a missing quiet run, a boundary peak, a tied peak
or minimum, a minimum on the left search boundary, or either interval
spanning at most two samples. Those short intervals could disappear if
each endpoint moved by one sample. A dash preserves the detector's
original candidates for review.

The test grid is a sensitivity exercise. Its values cannot establish
takeaway, club reversal, ball contact, skill level or a statistical
confidence interval. A wrist-speed peak can occur well before contact.
Use synchronized video or other independent evidence to adjudicate events.
