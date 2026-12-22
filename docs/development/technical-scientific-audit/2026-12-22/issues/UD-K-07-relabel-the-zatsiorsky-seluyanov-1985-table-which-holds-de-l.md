# UD-K-07: Relabel the "Zatsiorsky–Seluyanov 1985" Table, Which Holds de Leva-Adjusted Male Values

| Field                    | Value                                                                                               |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-07`                                                                                           |
| Severity                 | Medium                                                                                              |
| Category                 | docs-vs-code                                                                                        |
| Auditor Confidence       | Confirmed-Reproduced                                                                                |
| Independent Verification | Not independently re-verified                                                                       |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting |
| Suggested Issue Template | Bug                                                                                                 |
| Suggested Labels         | `bug`, `needs-triage`                                                                               |
| Size                     | S                                                                                                   |
| Suggested Assignee       | Low-level agent                                                                                     |
| Wave                     | 2                                                                                                   |
| Depends On               | None                                                                                                |
| Related                  | `UD-K-01`                                                                                           |
| Shares Files With        | None                                                                                                |
| Owner Decision Needed    | No                                                                                                  |
| Prior Coverage           | none                                                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                                                      |

## Locations

- `src/config/spine_coupling_laws.json`
- `src/shared/python/anthropometrics/estimators/from_zatsiorsky.py` (lines 1-10, 8-10)
- `src/shared/python/anthropometrics/estimators/ratios/zatsiorsky_seluyanov_1985.json` (lines 3-4)
- `src/shared/python/anthropometrics/ui/calibration_dialog.py`

## Problem

The estimator says its table holds the raw 1985 Zatsiorsky–Seluyanov values "before de Leva's 1996 adjustments". Every one of the eight rows is identical to a row of de Leva's Table 4 for males, and six of the eight are rows that de Leva adjusted to joint-centre endpoints. The single (male) table is also used for female subjects. The length fractions (0.186, 0.146, 0.108, 0.245, 0.246, 0.152) are Drillis–Contini values, not Zatsiorsky's.

## Evidence

`from_zatsiorsky.py:8-10`:

```python
These are the *raw* 1985 values, before de Leva's 1996
adjustments. If you want the de Leva-adjusted version, use
:class:`from_de_leva.DeLevaEstimator` instead.
```

Row matching with the repository's own `body_segment_parameters.de_leva_1996.match_row` (`../evidence/UD-K/anthro_check.py.txt`):

```
=== zatsiorsky_seluyanov_1985.json rows matched against de Leva Table 4 (male)
head       -> de Leva row head_vert_cerv       adjusted=False
trunk      -> de Leva row trunk_cerv_midh      adjusted=True
upper_arm  -> de Leva row upper_arm_sjc_ejc    adjusted=True
forearm    -> de Leva row forearm_ejc_wjc      adjusted=True
hand       -> de Leva row hand_wjc_met3        adjusted=True
thigh      -> de Leva row thigh_hjc_kjc        adjusted=True
shank      -> de Leva row shank_kjc_lmal       adjusted=True
foot       -> de Leva row foot_heel_ttip       adjusted=False
```

Example row: upper arm mass 0.0271, centre of mass 0.5772, radii 0.285/0.269/0.158 — de Leva male SJC–EJC exactly.

## Why It Is Wrong

The original Zatsiorsky–Seluyanov parameters are referenced to bony landmarks (for example acromion to radiale for the upper arm). de Leva's contribution was to re-express them relative to joint centres; values such as "57.72 % from the shoulder joint centre" exist only after that adjustment. Offering this table as an alternative to the de Leva estimator gives the user two names for one data source and a false statement of provenance. Applying male fractions to a female subject contradicts the sex argument the estimator accepts.

## Impact

A user who picks "zatsiorsky" to check sensitivity to the choice of BSIP source is comparing de Leva with de Leva (plus the expansion errors of UD-K-01). Published results that cite "Zatsiorsky & Seluyanov (1985), unadjusted" on the strength of this module would be mis-cited.

## Fix Specification

1. Choose one of two options and record the decision in the PR.
   - Option A (recommended): remove the false claim. Rename the method id to `de_leva_1996_coarse_male` (keep `zatsiorsky_seluyanov_1985` as a deprecated alias that emits `DeprecationWarning` for one release), set `"citation"` to de Leva (1996) Table 4 with the row ids listed above, add `"sex": "male"` and `"length_ratio_citation": "Drillis & Contini (1966) via Winter (2009)"`, and rewrite the module docstring.
   - Option B: replace the eight rows with the genuinely unadjusted values copied from a primary source, with page and table recorded per row and `verified_from_primary: true`, following the pattern of `src/config/spine_coupling_laws.json`. Only do this with the source in hand; do not reconstruct numbers from memory.
2. In either option, make the estimator raise `ValueError` for `sex == "F"` unless a female table is present, or add the female rows of de Leva Table 4 through `body_segment_parameters.de_leva_1996` and select by sex.
3. Add a provenance test (below) so the label cannot drift again.
4. Update `anthropometrics/ui/calibration_dialog.py` labels and any help text naming the estimator.

## Tests to Add

- `tests/unit/anthropometrics/estimators/test_zatsiorsky.py::test_table_provenance_matches_declared_source` — for each class, `match_row` against de Leva Table 4 returns the row id recorded in the JSON (Option A), or returns no adjusted row (Option B).
- `::test_female_subject_uses_female_rows_or_raises`.

## Acceptance Criteria

- [ ] No docstring or JSON field describes de Leva-adjusted numbers as raw 1985 values.
- [ ] Each class row names its source row or page.
- [ ] Female subjects either get female parameters or a clear error.

## Size and Dependencies

S (about 80 lines). Same JSON file as UD-K-01; land after it or in one series.

## Reproduction Scripts

- [`anthro_check.py.txt`](../evidence/UD-K/anthro_check.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
