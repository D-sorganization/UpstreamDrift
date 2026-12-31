# Verified Speed Continuation Reports

The SHOW-C5 runner writes `report.md` and `summary.json` from one
`summarise_ladder` result. The target stays at 125 mph. A lower accepted
speed records progress toward that target.

## Evidence and Units

The search holds the unselected joints at the baseline and optimizes torques
on the controlled subset. It uses four substeps with closure projection off.
Every replay applies the same solved torques to the same initial state
with the default integration policy. Bind each replay to its target and
search speed before reporting. Both speeds come from the same search
point, so this comparison is exact.

A rung requires a feasible search, replay agreement within the angular and
speed tolerances and no replay range-of-motion or velocity breach.
Angle errors in the target frame are observed minus requested, in degrees.
Speed is in mph. Missing angles and a diverged replay speed appear as
`null` in JSON and `n/a` in the replay table. A nonfinite speed cannot
qualify a rung. An assumed limit remains a hard bound. Its provenance
does not establish a physical limit for a golfer.

- **Highest Accepted Target** is the largest target among accepted rungs.
- **Max Feasible Replay Speed** is the largest speed on the accepted
  Pareto front. A point is dominated if another is at least as fast with
  no greater deviation and improves one of those two measures. Deviation
  is the weighted RMS joint-angle difference from the fit in radians,
  evaluated in the search. The separate search cost is unitless.

## Reproduction and Limits

Run `python3 -m pytest tests/unit/impact_optimization/test_ladder_pareto_summary_14561.py`.
The synthetic slower replay reads 90% of the search speed and rejects
both targets. The earlier Markdown report advertised the search maximum
even when the JSON contained no accepted rung. The tests also cover an
assumed ROM breach observed only on replay.

A real run needs an accepted matched bundle with a physical baseline
and recorded efforts inside the envelope. Use the embedded model with
`python3 -m src.shared.python.impact_optimization.full_body_ladder_run --bundle <local.npz> --out <outside-repo>`.
The reporting change leaves the reference, limits and trust region intact.
