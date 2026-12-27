# Comparing Tempo and Peak Timing

Start with two compatible `SwingMotion` records in the same convention.
Choose the same club and handedness. A reference can be a player's earlier
attempt or a comparable reference capture. Document the choice in the labels.

```python
from pathlib import Path

from src.shared.python.swing_comparison import compare

report = compare(reference_motion, player_motion)
sheet = report.to_html(
    reference="Driver · Baseline",
    player="Driver · Retest",
    segments=("pelvis", "thorax", "lead_arm", "club"),
    note="Compare the gap between the pelvis peak and the club peak.",
)
Path("timing.html").write_text(sheet, encoding="utf-8")
```

Open the file in a browser and print or save as PDF. The sheet uses no
scripts or network resources. Labels and the note are included in the file.
Keep personal information out of copies intended for wider distribution.

## Interpretation

- The two tempo bars show each swing's backswing and downswing shares.
  The durations below them distinguish equal ratios at different speeds.
- A circle represents A. A diamond represents B. Each point shows when the
  segment's angular speed peaked, in milliseconds relative to that swing's
  estimated impact. The vertical dashed line marks zero. A positive B − A
  means the second peak occurred later relative to impact.
- For each segment, the offset is `1000 × (peak_time_s − impact_time_s)`.
  Subtraction precedes rounding. An event shifted by a constant recording
  offset has the same relative time. Sampling rate and detection uncertainty
  limit the meaningful precision. One 240 Hz frame lasts about 4.17 ms.
- The underlying detector uses club motion as an impact proxy. The sequence
  search extends slightly past estimated impact. Pelvis and thorax use yaw.
  A shoulder line can include scapular motion. Different thorax proxies
  suppress that row's comparison. The arm uses the left-side direction
  proxy, which may use an elbow when the wrist is absent. The club uses the
  shaft direction. Verify lead side and marker availability before coaching.
- A missing or flat signal has no reliable peak timing. Existing upstream gap
  processing still applies. The comparison describes two swings and makes
  no inference about force, cause, population norms or expected improvements.

## Reproduction

Run `python3 -m pytest tests/unit/swing_comparison tests/integration/swing_comparison`. The public driver test
adds five seconds to a copy's recording clock. All four peak differences
must remain zero. The tests also cover a post-impact peak, mismatched
proxies, missing signals and escaping of coach-entered text.
