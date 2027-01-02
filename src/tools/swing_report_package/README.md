# Swing Report Package

One command regenerates every chart and video of an analysed swing from its
kinetic-match bundle (epic #15725). A **package** is a set of catalog items:
force videos rendered by `native_viewer_export`, grids of the ZTCF, ZVCF and
Total videos side by side, key-phase freeze-frame sheets, and the swing
report chart set and summary.

```bash
python3 -m src.tools.swing_report_package --list     # items and packages
python3 -m src.tools.swing_report_package --bundle swing.npz --out package --dry-run
python3 -m src.tools.swing_report_package --bundle swing.npz --out package
```

`--dry-run` prints the planned manifest as JSON — every job with its output
names — and renders nothing. A rerun into the same folder reuses a finished
output only while its recorded settings and inputs hash still match; changed
settings or a replaced bundle re-render.

## Rate-of-Closure Build

`--rw3 swing.rw3 --out package` writes the report data and a viewer page of one
capture's handle twist, swing plane and closing velocities. See
[Rate-of-Closure Measures](../../../docs/biomechanics/rate_of_closure.md).

## Capture Jobs and Coverage

From a checkout with the pinned Tools submodule, NumPy, SciPy, Pillow, matplotlib and an MP4 writer, run

```bash
PYTHONPATH=vendor/ud-tools/src python -m src.tools.swing_report_package --capture swing.c3d --job local.json --out package
```

Use a dedicated empty folder, then repeat the command to resume. Add `--include sway` for one item or use `--list` for names.
Open `report.html` and click a chart to play its video. Read `manifest.json` for the current selection, status, reasons and SHA-256 hashes.
Exit 1 means incomplete, 2 means invalid invocation or I/O error. Old unlisted files are outside the report. Keep the folder private.

**Only use trusted job files.** The five values are Python argument lists executed locally from the current directory.
This template names adapters you supply for your capture format and model. The package does not ship a markerless fitter.

```json
{
  "ingest": ["local/decode.py"],
  "fit": ["local/fit.py"],
  "gates": ["local/evaluate.py"],
  "dynamics": ["local/solve.py"],
  "checks": ["local/qualify.py"]
}
```

The command appends input and output paths for ingest, fit and dynamics. Each produces one NPZ for the next stage.
Gates and checks receive only the fit and dynamics paths respectively and print JSON to stdout. Send diagnostics to stderr.
Gates must return `{"verdict":"pass"}` after checking position, grip, delivery and held-out landmarks. Anything else withholds all views.
Checks must return `{"inertia":"pass","force_balance":"pass"}` for kinetic views. Use qualified model inertia and independent balance evidence.
Never use estimated foot forces as validation. The package trusts adapter verdicts and retains their JSON.
Use a kinetic match for loads. A kinematic replay cannot supply efforts.

Both NPZs need increasing seconds `t`. In `package_catalog.json`, `showcase` maps panel titles to finite time-major arrays
(one column per component, XY pairs for COP and COM, XYZ for screw axes). Empty mappings use `scripts.kinetics_showcase.videos.VIDEOS`.
Use the fit for kinematic rows below, dynamics for the rest. Supply precomputed series in the indicated units.
Record the sway origin, target direction, handedness, reference cohort, phase alignment and settings in adapter evidence.
Resume always reruns fit gates and dynamics checks when their inputs are available.
Downstream artifacts are reusable only when fresh passing evidence and upstream hashes match.
Before reusing a chart or video, the job checks its input arrays and applies the current closure limits.
If a check fails, the report withholds the item and the manifest records the reason.
For ingest, fit and dynamics, use a new output folder if untracked dependencies such as model weights or imported helpers change.
Resume checks hashes for the capture, job, catalog, artifacts and every adapter argument naming an existing file.
It also hashes the Python entry point for scripts, directories (`__main__.py`) and modules,
including bundled flags such as `-um local.stage` and `-Bmlocal.stage`.
The job hash covers inline `-c` code. Each adapter has a one-hour timeout.
Use one writer per folder.

### Coverage Matrix

| Feature                                           | Implemented          | In Catalog | Validated                            |
| ------------------------------------------------- | -------------------- | ---------- | ------------------------------------ |
| Grip impulse                                      | Integral and chart   | Yes        | Synthetic momentum closure           |
| Hand-path force, ZTCF and ZVCF                    | Projection and chart | Yes        | Synthetic additivity                 |
| Intersegment forces                               | Magnitudes and chart | Yes        | Synthetic action and reaction        |
| Joint power and energy flow                       | Supplied series      | Yes        | Synthetic rendering                  |
| GRF impulse, COP and COM                          | Component traces     | Yes        | Synthetic rendering                  |
| Drift/control ratio and swing plane force         | Supplied series      | Yes        | Synthetic rendering                  |
| Instantaneous centre, closure rate and screw axes | Kinematic traces     | Yes        | Synthetic rendering                  |
| Sway and X-factor stretch                         | Kinematic traces     | Yes        | Sportsbox convention unverified      |
| Segment inertia                                   | Moment traces        | Yes        | No 3D view or physical qualification |
| Tour average                                      | Kinematic comparison | Yes        | No reference cohort supplied         |
| Side-by-side golfer and plots                     | Pending              | No         | No                                   |

Synthetic rendering exercises chart videos and stills only. It does not establish capture fit or dynamics accuracy.

## Choosing and Customising

The default package renders both views at 0.25x: the `case_ztcf`,
`case_zvcf`, `case_total`, `tip_to_tail` and `midhands_total` videos, the
`case_grid` and the `phase_sheet`. `--package NAME` starts from `default`,
`midhands` or `full`; `--include ITEM` and `--exclude ITEM` (repeatable;
aliases `--add`/`--drop`) change it; `--config FILE` is a custom request
with the fields of `PackageRequest`:

```json
{
  "default": false,
  "include": ["case_total", "midhands_grid"],
  "exclude": ["midhands_ztcf"],
  "views": ["face_on"],
  "speeds": [0.25, 1.0],
  "render_overrides": { "size": "3840x2160" },
  "item_overrides": { "case_total": { "ztcf_arrow_gain": 3 } }
}
```

A composite pulls in the videos it needs. Unknown item ids, packages and
request keys, override options that the exporter does not take, unknown
views and non-positive speeds are refused with the list of valid choices.
`bundle`, `out`, `swing`, `club`, `views`, `speeds` and `impact_time` belong
to the runner and may not be overridden. Render options apply catalog
`render_defaults`, then `render_overrides`, the item's `args`, then
`item_overrides`.

## Adding an Item to the Catalog

Add an entry under `items` in `package_catalog.json` with a `kind` (`video`,
`grid`, `phase_sheet`, `chart_set` or `summary`) and a `title`. A video
lists `native_viewer_export` options in `args` (underscored names, `true`
for a bare flag); a composite lists its videos in `needs`. Add it to
`default_package` or `packages`.

## Charts and Summary

`report_charts` and `swing_summary` call the existing swing report
(`reporting/swing_report`). Pass `--results FILE`, the results document that
report already accepts: a capture (id and visibility) and one object per
engine run. `--timestamp-utc` fixes the report timestamp. Without
`--results` both jobs are `unavailable`. A chart job is `done` only when the
report has a renderable plot, which needs comparable series from at least
two engines; one engine stays `unavailable` and writes no chart folder. The
summary is still written from that report. A rerun skips either output while
its settings and the results file's hash still match.

## Advanced Plots

`report_plots.write_plots(data, folder)` draws the kinematic
sequence, energy and power flow, work and impulse, forces along the hand path,
ground reaction, drift and control, screw axis, phase plots and a comparison
with the reference. Each plot
is an SVG, a PNG and a JSON file with the same numbers for interactive charts,
listed in `index.json`. `PlotData` takes the channels under their report data
dictionary names, on one clock. Time runs from impact when that event is given.

A plot with missing channels is `unavailable` and names them. At most six lines
are drawn per panel; the rest are named under the plot. The line under each plot
also states the source class of its data and marks made-up data. Work and
impulse use the grip force at the midhands and leave out the grip couple.

The reference band appears only when `tour_low_deg` and `tour_high_deg` are
given. Without them the plot says so and draws no band. The swing, reference
mean and supplied band edges must have matching raw shapes, one scalar per
angle, and identical labels in the same order. Incompatible shapes, resolved
axes or labels make only the comparison unavailable and name the channel;
other plots still export. Unlabelled band edges do not inherit angle labels.

## Report Data

`report_data.write_report_data` writes the numbers behind a report as one folder, and `validate_report_data` checks it (#18229). For a made-up example, write `report_data_fixture.synthetic_report_data()`.

- `manifest.json` follows `report_data.schema.json`, which allows no other keys. It lists every table with its SHA-256 and row count, every channel and, per showcase video, the channels it needs, those missing and why.
- `club`, `joints`, `ground`, `kinematics`, `reference` and `segments` hold time series as CSV and Parquet (`pip install -e ".[data]"`). `events` and `metrics` are CSV and JSON.
- `report_data_dictionary.csv` fixes units, frame, sign and derivation. Its channel names are the array names of `scripts/kinetics_showcase`.
- Columns are `channel__label__axis`, such as `joint_F__pelvis__x`. An empty cell is a missing sample.
- `source_class` is `measured`, `fitted` or `estimated`. `uncertainty` is one standard deviation, or null when unknown. `note` and `assumption` state what was assumed.
- For a 3D viewer, `segment_quat_wxyz` turns segment axes into world axes and `segment_position_m` is the segment origin.
- Every channel a showcase video needs and the data lacks must have a reason in `ReportData.missing`.

`validate_report_data` does not trust a recorded hash alone. It also requires that each table has only its own columns, that CSV, JSON and Parquet hold the same values in the stated number of rows, that the series tables share `time_s`, that `data_dictionary.csv` and the coverage list match the channels, and that no data file is left off the manifest. Someone who edits every copy consistently is not detected.

No file paths or names of people go into a folder. Input files are recorded by hash under one of the roles listed in the schema. Ids and labels are lower-case identifiers. Titles, units, notes, assumptions and reasons are refused if they look like they hold a path or a data file name. **A person's name written in that prose, or used as a label or id, cannot be detected: the producer must leave it out.** Settings are recorded by `settings_sha256` only, so keep the settings file to read what a derivation refers to.

To get the same bytes from the same data, pass `generated_utc`; otherwise the manifest holds the time of writing. Checking a folder needs `jsonschema` (the `dev` extra) and, for Parquet, `pyarrow`. Real packages are private: keep them out of the repository. A new channel raises the minor schema version. A changed name, unit or sign raises the major version.

## Metric Flags

`metric_flags.check_metrics(metrics, club)` gives one finding per metric and
`write_flags` saves them as JSON. The statuses are:

- `implausible`: breaks a physical limit, so suspect the data or an assumption
  first. Examples are a carry too long for the clubhead speed, a smash factor
  above the collision limit, or a speed that looks like mph. An `assumption`
  given with the metric is repeated in the finding.
- `outside_reference` and `within_reference`: compared with a 95% prediction
  interval for one new golfer, which widens for a small sample.
- `average_only`: the source publishes no spread, so nothing is flagged.
- `no_reference`: there is no population data for this metric and club.

`reference_ranges.csv` holds the published values and `reference_sources.json`
the citation, sample size, population, confidence and the date each source was
opened. Loading refuses a row without a known source, citation and sample
statement, a spread without the number of golfers, and a repeated metric and
club. The only ranges with a spread are 5-iron swings by 10 or 11
professional golfers from one laboratory. They describe elite players, not
amateurs, and are never applied to another club. Driver, 7-iron and wedge rows
are tour averages only. The physical limits carry engineering allowances (5% on
smash factor, 10% on carry) that are named in the module.

## Outputs and Statuses

Videos go to `<item>/<view>/`, grids and sheets to `<item>/<view>_0p25x/`.
A phase sheet job writes the combined sheet `<item>.png`, one sheet per key
phase `<item>_<phase id>.png` (phase title, every case under its banner) and
each case still `<case>_<phase id>.png`. Tile gutters (`gutter_px`) and the
typeface (`font_path`, a `.ttf`/`.otf` relative to the settings file, `null`
for the default) live in `composite_settings.json`.
Charts land in `<item>/<view>_<speed>/plots/` and the summary at
`<item>/<view>_<speed>/summary.md`. Their inputs hash is the results file.
`manifest.json` records each job's key, settings, inputs hash, status,
outputs and error, and the key phases. A video's inputs hash is its bundle's
SHA-256; a composite's covers the clips and frame-time sidecars it was built
from, so a re-run can tell a finished output is still current.
Statuses: `planned` (dry run), `done`, `failed`, `blocked` (an
input video did not finish), `unavailable` (the exporter does not accept its
options yet, or a chart has no renderable plot). Exit status: 1 when a job
failed, 2 on bad input or low disk.
