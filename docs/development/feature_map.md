# Production-Path Feature Map

The [feature map](../../src/config/feature_map.json) names, for each mapped entry
point, the functions a production call must pass through and the outcomes a user
can observe (issue #17438). When a pull request fixes a bug on a mapped entry
point, cite the entry's `id` and show the outcome on that path. Every console
script in `pyproject.toml` must be mapped or listed under `external_scripts`.

Run the advisory probes with `python3 -m scripts.production_probes`. A probe calls
the entry point, checks that every mapped function ran, and compares the result
with an independent reference. A failure is reported but exits 0.

`showpiece-golfer-model` steps the shipped MuJoCo model and requires the Bruno
2015 thoracic-to-lumbar split on three trunk axes, within 1 % of peak thoracic
motion (measured: under 0.1 %). It checks that the coupling is enforced, not that
the split describes a given golfer.
