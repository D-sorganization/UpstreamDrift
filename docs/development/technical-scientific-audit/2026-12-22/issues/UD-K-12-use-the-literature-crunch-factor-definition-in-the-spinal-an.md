# UD-K-12: Use the Literature Crunch-Factor Definition in the Spinal Analyzer and Fix Its Citation

| Field                    | Value                                                                                               |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-12`                                                                                           |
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
| Related                  | `UD-K-05`                                                                                           |
| Shares Files With        | `UD-K-05`, `UD-K-09`, `UD-K-15`                                                                     |
| Owner Decision Needed    | No                                                                                                  |
| Prior Coverage           | referenced in code as issue #12737 (primary source for the rate definition unverified)              |
| Baseline Commit          | `06eb3654b6e3`                                                                                      |

## Locations

- `src/shared/python/analysis/dataclasses.py` (lines 84-91)
- `src/shared/python/injury/spinal_load_analysis.py` (lines 104, 24, 530-535)
- `src/shared/python/spine/golf_terms.py` (lines 190-198, 367)

## Problem

The golf-term registry holds two crunch-factor terms. `crunch_factor_rate` is the literature definition (lateral flexion angle times axial rotation angular velocity, attributed in the registry to Sugaya et al. 1999). `crunch_factor_legacy_v1` is `|lateral angle| * |rotation angle| / 100`, described in the registry only as "existing analyzer". `SpinalLoadAnalyzer` computes the legacy product, attaches a literature citation to it, and triggers a "High crunch factor" recommendation above 20 with no stated basis.

## Evidence

`spinal_load_analysis.py:530-535`:

```python
        # |lateral| * |rotation| / 100 (legacy model) via the golf-term registry
        crunch_factor = golf_terms.evaluate(
            "crunch_factor_legacy_v1",
            {"lateral_bend_rad": lateral_bend, "axial_rotation_rad": rotation},
            handedness="right",
        )
```

`spinal_load_analysis.py:104`: `methodology: MethodCitation = CITATION_CRUNCH_FACTOR`; `:24`: `- McHardy & Pollard (2005) described the crunch-factor construct`; `:751`: `if result.crunch_factor and result.crunch_factor.peak_crunch > 20:`.

`dataclasses.py:84-91`:

```python
CITATION_CRUNCH_FACTOR = MethodCitation(
    name="Crunch Factor",
    authors="McHardy & Pollard",
    year=2005,
    title="Muscle activity during the golf swing",
    doi="10.1136/bjsm.2004.014514",
    notes="Lateral bend + axial rotation coupling metric.",
)
```

`golf_terms.py:367`, `:376-377`: `description="Lateral flexion angle times axial rotation angular velocity"` … `reference="Sugaya, Tsuchiya & Moriya 1999, Science and Golf III; cited "` / `"via Cole & Grimshaw 2014 (primary unverified, #12737)"`.

## Why It Is Wrong

The crunch factor in the golf literature is the instantaneous product of lumbar lateral-bending angle and axial rotation velocity; it peaks shortly after impact because rotation velocity is high there. A product of two angles has different units (`deg^2 / 100` against `deg * deg/s`), peaks at a different time (wherever both angles are large, usually the finish), and cannot be compared with any published crunch-factor value. The cited title, "Muscle activity during the golf swing", is a review of electromyography studies; the repository's own registry attributes the construct to a different source. The citation and the formula therefore do not belong together. (The DOI was not checked.)

## Impact

`CrunchFactorMetrics.peak_crunch`, its time, the "> 20" recommendation, and any report that prints the methodology citation. No caller of the analyzer exists in `src/` outside `injury/`.

## Fix Specification

1. In `_compute_crunch_factor`, compute both: `crunch_factor_rate` via `golf_terms.evaluate("crunch_factor_rate", {"trunk_lateral_flexion_jcs": lateral_deg, "x_factor_jcs_axial": rotation_deg, "time_s": time})` and the legacy series. Store the rate series as `crunch_factor` with new fields `crunch_factor_units = "deg*deg/s"` and `definition_id = "crunch_factor_rate"`; keep the legacy series in `crunch_factor_legacy` for one release. Check with the registry owner that passing lumbar joint angles to the JCS-named inputs is acceptable, or add a thin registry term that takes `lateral_bend_rad`, `axial_rotation_rad`, `time_s`.
2. Replace `CITATION_CRUNCH_FACTOR` content with the source the registry names (Sugaya, Tsuchiya and Moriya 1999, with the "primary unverified, #12737" note) or mark the legacy metric `MethodCitation(name="Crunch Factor (legacy product, no literature source)", ...)`. Do not keep a literature citation on the legacy formula.
3. Remove the `> 20` trigger or re-express it for the new units as a named constant documented as an unvalidated screening value, and add it to `SPINAL_LOAD_HEURISTIC_LIMITATIONS`.
4. Correct line 24 of the module docstring.

## Tests to Add

- `tests/unit/injury/test_unit_spinal_load_analysis.py::test_crunch_factor_is_angle_times_velocity` — lateral bend constant 10°, rotation ramp of 100 deg/s: `crunch_factor` is 1000 deg·deg/s on interior samples (closed form).
- `::test_crunch_factor_zero_when_rotation_static` — constant angles of any size give 0.
- `tests/unit/injury/test_injury_heuristic_honesty.py::test_crunch_citation_matches_definition` — `methodology` names the same source as the registry term in use.

## Acceptance Criteria

- [ ] The analyzer's primary crunch-factor series has units of angle times angular velocity.
- [ ] No literature citation is attached to `crunch_factor_legacy_v1`.
- [ ] `crunch_factor_legacy_v1` registry output is unchanged.

## Size and Dependencies

S (about 80 lines). Independent; touches the same file as UD-K-05.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
