# Swing Portfolio

One page for reviewing swings and comparing them (#17826). The offline HTML file and
the web app draw the same page data with the same renderer. All values and verdicts
come from the [swing report service](swing_report_comparison.md); the page does not
recompute them.

## Usage

```bash
swing-report before.json --html before.html
swing-report before.json --compare after.json --html comparison.html
swing-report portfolio.json --html index.html
```

The HTML file needs no network and no other file. `--html` never overwrites a file.
In the web app, open Analysis Tools, then Swing Portfolio, and choose reports saved
with `--out`. The chosen baseline is compared with every other report.

| Route                               | Body       | Result            |
| ----------------------------------- | ---------- | ----------------- |
| `POST /swing-report/portfolio`      | `document` | Page data         |
| `POST /swing-report/portfolio/html` | `document` | Offline HTML file |

## Portfolio File

```json
{
  "kind": "portfolio",
  "schema_version": "1.0.0",
  "title": "Driver Review",
  "reports": [
    {
      "id": "before",
      "report": "before.json",
      "video": { "source": "before.mp4", "impact_s": 1.2 }
    },
    { "id": "after", "report": "after.json", "video": null }
  ],
  "comparisons": [
    { "baseline": "before", "comparison": "after", "pairing": null }
  ],
  "what_if": { "dispersion": null, "sensitivity": null }
}
```

- `report` takes anything `swing-report` reads. File names are relative to the
  portfolio and work in the command only. The files must lie in the portfolio's
  folder or below it. The routes accept embedded documents and refuse file names.
- A portfolio takes at most 50 reports and 50 comparisons, and each pair once.
- `video` must be `.mp4` or `.webm` and play at real speed. `impact_s` is the time of
  Impact in the video. A slow-motion export needs converting first.
- `what_if` holds results from a simulation, or the name of a JSON file with them.
  Each names its swing and must say `"provenance": "simulated"`:
  - `dispersion`: `report`, `label`, and `shots_m`, a list of landing points as
    `[right, forward]` in metres.
  - `sensitivity`: `report`, `label`, and `rows` with `parameter`, `change`,
    `units`, `metric`, `metric_units`, `delta` and `bounds`.

## Views

- **Portfolio:** links to every swing, comparison and the two What-If tiles.
- **Swing card:** key numbers with source and residual, 3D playback, video,
  dispersion, and one playhead shared by every plot. The badge says whether
  conventions (a), (b) and (d) agree on the peak order.
- **Comparison:** both swings play together with Impact at zero. The baseline is
  solid and the comparison dashed. Strong shading and full-strength rows mark
  differences beyond the uncertainty of both; the rest is faint and says so. An
  averaged reference shows event values only.
- **Biomechanics tabs:** a quantity that was not captured says why.

![Swing Card at 1280 Pixels](evidence/swing_portfolio/swing-card-1280.png)

![Comparison at 1280 Pixels](evidence/swing_portfolio/comparison-1280.png)

![Swing Card at 390 Pixels](evidence/swing_portfolio/swing-card-390.png)

## 3D Playback

A swing report now carries `playback`: world lines in metres with Z up, to a tenth of
a millimetre. A line runs through the points that define each captured segment, and
the club ends at the clubhead. For a MuJoCo fit, pass `lines` to
`capture_from_mujoco` and list the flexible-shaft bodies under `club` to draw the
bending shaft. Playback is for drawing only. Reports saved before it still load.

## Limitations

- Grip and stance sensitivity has a format but no producer in this repository yet.
  Ball-flight dispersion needs converting to `shots_m`.
- Captures hold motion only, so Forces and Torques explains its absence. Shaft
  deflection is known at Impact, not as a curve.
- The desktop app does not allow embedded video and shows a message instead. The
  offline page plays it in a browser.
- The web app accepts 10 MiB of reports in total. The command has no such limit.
- Checked with synthetic swings only.

## Reproduction

```bash
python3 -m pytest tests/shared/reporting/swing_report/test_portfolio.py
cd ui && npx vitest run src/components/analysis/swingReport
cd ui && npx playwright test e2e/swing-portfolio.spec.ts
```
