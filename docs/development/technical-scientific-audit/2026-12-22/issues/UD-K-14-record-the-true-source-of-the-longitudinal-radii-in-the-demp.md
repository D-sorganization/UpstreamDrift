# UD-K-14: Record the True Source of the Longitudinal Radii in the Dempster Table

| Field                    | Value                                                                                               |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-14`                                                                                           |
| Severity                 | Low                                                                                                 |
| Category                 | docs-vs-code                                                                                        |
| Auditor Confidence       | Confirmed-By-Reading                                                                                |
| Independent Verification | Not independently re-verified                                                                       |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting |
| Suggested Issue Template | Bug                                                                                                 |
| Suggested Labels         | `bug`, `needs-triage`                                                                               |
| Size                     | S                                                                                                   |
| Suggested Assignee       | Low-level agent                                                                                     |
| Wave                     | 3                                                                                                   |
| Depends On               | None                                                                                                |
| Related                  | `UD-K-01`                                                                                           |
| Shares Files With        | None                                                                                                |
| Owner Decision Needed    | No                                                                                                  |
| Prior Coverage           | none                                                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                                                      |

## Locations

- `src/shared/python/anthropometrics/estimators/from_dempster.py` (lines 1-7)
- `src/shared/python/anthropometrics/estimators/ratios/dempster_1955.json` (lines 4, 8-16)
- `src/shared/python/body_segment_parameters/data/de_leva_1996_table4.json`

## Problem

The table's citation is Dempster (1955) only, and the estimator docstring says it "Loads the published Dempster ratios". Dempster's data, as tabulated by Winter, give one radius of gyration per segment, about a transverse axis through the centre of mass. They contain no longitudinal radii. The JSON nevertheless has a longitudinal radius for every class. Five of them equal the de Leva (1996) male values to three decimals (upper arm 0.158, forearm 0.121, thigh 0.149, shank 0.103, foot 0.124); the other three (head 0.298, trunk 0.38, hand 0.297) have no stated origin. The sagittal and transverse radii are set equal, which is the correct reading of a single transverse value.

## Evidence

`dempster_1955.json:4`: `"citation": "Dempster, W.T. (1955). Space requirements of the seated operator. WADC Technical Report 55-159.",`

`dempster_1955.json:8-16` (head class): `"sagittal": 0.495, "transverse": 0.495, "longitudinal": 0.298`.

De Leva male longitudinal radii in `body_segment_parameters/data/de_leva_1996_table4.json`: upper arm SJC–EJC 15.8 %, forearm EJC–WJC 12.1 %, thigh HJC–KJC 14.9 %, shank KJC–LMAL 10.3 %, foot HEEL–TTIP 12.4 %.

## Why It Is Wrong

A table cited to one source must not silently contain another source's numbers. The longitudinal moment of the trunk decides axial rotation dynamics; a trunk longitudinal radius of 0.38 of trunk length with no provenance is a modelling choice that should be visible. Mixing de Leva's longitudinal radii (fractions of de Leva lengths) with Dempster lengths repeats the length mismatch described in UD-K-01.

## Impact

Provenance only, plus the Dempster estimator's longitudinal inertias (thorax `Izz` 1.29 times, head 1.43 times, hand 2.57 times the de Leva value for the reference subject; see the UD-K-01 output).

## Fix Specification

1. Add a field per class, `"gyration_sources": {"sagittal": "...", "transverse": "...", "longitudinal": "..."}`, with one of: `"Winter (2009) Table 4.1 (after Dempster 1955), radius about a transverse axis"`, `"de Leva (1996) Table 4 male, row <id>"`, or `"model assumption, no published source"`.
2. Add a top-level `"longitudinal_radius_citation"` string summarising the above, next to the existing `"length_ratio_citation"`.
3. Rewrite the `from_dempster.py` docstring: "Mass and centre-of-mass fractions and the transverse radius follow Dempster (1955) as tabulated by Winter (2009); longitudinal radii are borrowed from de Leva (1996) or assumed, as recorded per class".
4. For the three unsourced values either replace them with the de Leva male row value (and record it) or keep them and label them `"model assumption"`. Do not invent a citation.
5. Extend `_json_loader` to accept and expose the new optional fields; no numeric change is required in this PR.

## Tests to Add

- `tests/unit/anthropometrics/estimators/test_dempster.py::test_every_radius_has_declared_source` — every class with radii has all three `gyration_sources` entries, each non-empty.
- `::test_declared_de_leva_values_match_table4` — where the source names a de Leva row, the JSON value equals that row's value within 5e-4.

## Acceptance Criteria

- [ ] Every radius in `dempster_1955.json` has a recorded source or is labelled an assumption.
- [ ] The estimator docstring no longer says all ratios are published Dempster values.

## Size and Dependencies

S (about 60 lines). Same file as UD-K-01; land after it.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
