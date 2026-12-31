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

## Report Data

`report_data.write_report_data` writes the numbers behind a report as one folder, and `validate_report_data` checks it (#18229). For a made-up example, write `report_data_fixture.synthetic_report_data()`.

- `manifest.json` follows `report_data.schema.json`. It lists every table with its SHA-256, every channel and, per showcase video, the channels it needs and those missing.
- `club`, `joints`, `ground`, `kinematics`, `reference` and `segments` hold time series as CSV and Parquet (`pip install -e ".[data]"`). `events` and `metrics` are CSV and JSON.
- `report_data_dictionary.csv` fixes units, frame, sign and derivation. Its channel names are the array names of `scripts/kinetics_showcase`.
- Columns are `channel__label__axis`, such as `joint_F__pelvis__x`. An empty cell is a missing sample.
- `source_class` is `measured`, `fitted` or `estimated`. `uncertainty` is one standard deviation, or null when unknown. `note` and `assumption` state what was assumed.
- For a 3D viewer, `segment_quat_wxyz` turns segment axes into world axes and `segment_position_m` is the segment origin.

Input files are recorded by role and hash, never by path. Settings are recorded by `settings_sha256` only, so keep the settings file to read what a derivation refers to. To get the same bytes from the same data, pass `generated_utc`; otherwise the manifest holds the time of writing. Checking a folder needs `jsonschema` (the `dev` extra) and, for Parquet, `pyarrow`. Real packages are private: keep them out of the repository. A new channel raises the minor schema version. A changed name, unit or sign raises the major version.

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
