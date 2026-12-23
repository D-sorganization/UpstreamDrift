# UD-N-11: Give the "PGA Tour Average" Strategy Baseline Verifiable Provenance

| Field                    | Value                                                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-N-11`                                                                                                        |
| Severity                 | Medium                                                                                                           |
| Category                 | validation-gap                                                                                                   |
| Auditor Confidence       | Confirmed-By-Reading                                                                                             |
| Independent Verification | Not independently re-verified                                                                                    |
| Domain                   | [UD-N](../domains/UD-N.md) — Analytics Tools: Shot Patterns, Launch Monitors, Putting, Strokes Gained, Reporting |
| Suggested Issue Template | Bug                                                                                                              |
| Suggested Labels         | `bug`, `needs-triage`                                                                                            |
| Size                     | S                                                                                                                |
| Suggested Assignee       | Low-level agent                                                                                                  |
| Wave                     | 2                                                                                                                |
| Depends On               | None                                                                                                             |
| Related                  | None                                                                                                             |
| Shares Files With        | None                                                                                                             |
| Owner Decision Needed    | No                                                                                                               |
| Prior Coverage           | none                                                                                                             |
| Baseline Commit          | `06eb3654b6e3`                                                                                                   |

## Locations

- `data/sg_optimizer/baselines/pga_tour.yaml` (lines 1-14, 17-94, 3-5)
- `docs/sg_optimizer/data_sources.md` (lines 25-26, 3-5, 41-42, 9-13)
- `src/shared/python/sg_optimizer/shot_model/baseline.py` (lines 4)
- `src/shared/python/sg_optimizer/strategy_view.py` (lines 147-151)

## Problem

The hole-strategy optimizer's default shot model is a per-club table named "PGA Tour Average" whose source
line cites "Broadie, Every Shot Counts (2014), Tables A.1–A.4" and Decade Golf. The data-sources page
promises that "All numeric values used by the optimizer trace back to a citation here" and that anything
interpolated or estimated carries an inline tag. The cited tables are described by the same file as
"driving accuracy, GIR by distance, proximity to hole by distance" — none of which tabulates per-club carry
means or longitudinal/lateral standard deviations. All 26 σ values and all 26 carry/total values are
untagged round integers with no derivation; five clubs from 9-iron to lob wedge share the identical
(σ_long, σ_lat) = (4, 5) yd. Two further coefficients are described as "matches USGA Tour-prep data" and
"calibrated from PGA Tour ShotLink putting tables published 2018–2022" with no table, script or reference.

## Evidence

`pga_tour.yaml:3-5, 13-14`: "Source: Broadie, _Every Shot Counts_ (2014), Tables A.1–A.4 (driving accuracy, GIR by distance, proximity to hole by distance). Wedge proximity data also from Fawcett's Decade Golf publicly-shared distributions." / `name: PGA Tour Average`.
`baseline.py:4`: "Numerical values **must** be sourced; do not invent."
`data_sources.md:3-5`: "All numeric values used by the optimizer trace back to a citation here. If a value is interpolated or estimated it carries an inline `# INTERPOLATED:` or `# ESTIMATE:` tag in the YAML."
Derived table (`../evidence/UD-N/t10_baseline_implied.py.txt`, 200,000 samples per club from the file's own Gaussian):

```
club      carry_yd  sigma_long  sigma_lat  rho   mean radial miss [ft]  % of carry
driver       275     14.0        18.0     0.25     60.0                 7.3%
7_iron       172      5.0         7.0     0.20     22.7                 4.4%
9_iron       148      4.0         5.0     0.18     16.9                 3.8%
pw           136      4.0         5.0     0.15     17.0                 4.2%
gw           118      4.0         5.0     0.15     17.0                 4.8%
sw           102      4.0         5.0     0.15     16.9                 5.5%
lw            78      4.0         5.0     0.15     17.0                 7.3%
lines tagged ESTIMATE/INTERPOLATED: 6 of 94
sigma lines tagged: 0 of 26
```

(rows for 3-wood to 8-iron omitted here; full output in the work directory.) The model therefore has a tour
player no more accurate from 78 yd than from 148 yd.
Refutation attempts: looked for a derivation script or notebook (`grep -rn "pga_tour.yaml"` finds loaders and
tests only), for a test comparing the bag with any published tour statistic (none under
`tests/unit/sg_optimizer` or `tests/integration/sg_optimizer`), and for a proximity-to-σ conversion in
`shot_model/` (none).

## Why It Is Wrong

Per-club σ cannot be read from by-distance proximity tables without a stated mapping (club ↔ distance band,
proximity ↔ bivariate σ, e.g. mean radial error of a bivariate normal). Without that mapping in the
repository the numbers are estimates, and the file's own convention requires estimates to be tagged. The
label "PGA Tour Average" plus the UI wording "tour: X strokes" presents them as tour data.

## Impact

Every `sg_optimizer` output for the default profile: "tour" expected strokes, the personal-minus-tour
delta, and aim recommendations (which depend directly on σ_lat). Size of error unknown — that is the point.

## Fix Specification

1. Add `scripts/derive_sg_baseline.py` and `data/sg_optimizer/baselines/pga_tour_sources.yaml`. The sources file holds the published inputs actually used, each with citation, table/page, retrieval date and transcriber: by-distance proximity (ft), fairway-hit %, GIR %. If a value cannot be sourced by someone with the publication in hand, it does not go in this file.
2. The script maps each club to a distance band (use the bag's `carry_mean`), converts mean proximity `r̄` to σ with the stated assumption `σ_lat/σ_long = c_club` and `E[r] = f(σ_long, σ_lat, rho)` (numerical expectation of the bivariate normal radius, as in `t10`), solves for σ, and writes `pga_tour.yaml` with a header naming the script, its git hash and the sources-file SHA-256.
3. Until step 1–2 are done by someone with the sources: rename `name:` to `"Tour-like reference bag (engineering estimate)"`, tag every `sigma_*`, `carry_mean`, `total_mean` line `# ESTIMATE`, change `source:` to say "engineering estimates informed by …; not a transcription", and change UI/CLI labels from "tour" to "reference" where the baseline name is shown (`strategy_view.py:147-151, 169-194`).
4. `data_sources.md`: remove the blanket traceability sentence or make it true; for `RoughModel` ("matches USGA Tour-prep data") and `GreenModel` α = 0.015 ("calibrated from PGA Tour ShotLink putting tables published 2018–2022") either cite the specific table and add the fit script, or retag as `# ESTIMATE` like the neighbouring lines.
5. Add a loader check in `shot_model/baseline.py`: a baseline YAML whose `source` claims a publication must carry `derivation_script` and `sources_sha256` keys; otherwise its `name` must contain "estimate".
6. Record the unsourced state in the deferred-validation catalog (it needs a person with the book/data).

## Tests to Add

- `tests/unit/sg_optimizer/shot_model/test_baseline_provenance.py::test_baseline_declares_provenance_or_estimate` — loader check of step 5 on the shipped file.
- `tests/unit/sg_optimizer/shot_model/test_baseline_provenance.py::test_proximity_increases_with_distance` — implied mean radial miss is non-decreasing in carry across the bag (fails today: flat 17 ft from LW to 9-iron is allowed, a decrease is not; make it strict once derived data are in).
- (after step 2) `test_derived_bag_reproduces_source_proximity` — implied mean radial miss per club equals the sourced proximity for its band within 2 %.

## Acceptance Criteria

- [ ] Every number in the default baseline is either produced by a committed script from a committed, cited sources file, or tagged `# ESTIMATE` in a file whose name says "estimate".
- [ ] `docs/sg_optimizer/data_sources.md` makes no claim that the files do not satisfy.
- [ ] UI/CLI does not print "tour" for an estimated bag.

## Size and Dependencies

Step 3–5: S (≈80 lines). Steps 1–2: M and blocked on access to the publications (deferred validation).

## Reproduction Scripts

- [`t10_baseline_implied.py.txt`](../evidence/UD-N/t10_baseline_implied.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
