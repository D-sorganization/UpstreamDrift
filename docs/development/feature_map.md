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

## Flat-Green Roll

`putting-green-simulate` sends an in-process POST to
`/tools/putting-green/simulate` through the production router. The trace must see
the handler, friction conversion, struck-ball state and trajectory solver. The
response must name `usga-stimp-roll/1`. Run `python3 -m scripts.production_probes`
with the API dependencies installed. The result remains advisory.

A 2 m/s putter strikes along +Y from (5, 3) m toward a flat, windless green at
Stimp 12 ft. The cup at (10, 19) m is off the line. The reference begins at the
first rolling sample, after flight and skid. With constant deceleration, stopping
distance scales as speed squared. Using the [ADR-0045 release
speed](../adr/0045-putting-integration-one-experience-two-preserved-stacks.md),
the predicted remaining distance is `12 × 0.3048 × (v / 1.83)²` metres for
rolling speed `v` in m/s. Neither the solver nor its friction conversion supplies
the reference. The solver stops at 0.005 m/s, leaving at most 0.0000274 m of
roll. The absolute error limit is 0.000030 m.

The synthetic check gave 5.389810 m along +Y against 5.389835 m predicted.
Horizontal speed may increase by at most 1e-12 times the initial speed per
sample for rounding. This checks horizontal translational kinetic energy for
a fixed mass. The response does not expose spin or vertical energy. This
calibration check makes no claim about turf or measured player performance.

Run `python3 -m pytest tests/config/feature_map/test_feature_map.py` to check
that a bypassed conversion with correct numbers fails the trace and a solver
given the wrong green speed fails the distance check even with a complete trace.
