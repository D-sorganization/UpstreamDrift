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
