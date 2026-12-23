# UD-Q-11: Source or Retire the "Ground Truth" Ball-Flight Table in `validation_pkg`

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-Q-11`                                                                                                            |
| Severity                 | Low                                                                                                                  |
| Category                 | provenance                                                                                                           |
| Auditor Confidence       | Confirmed-By-Reading                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                        |
| Domain                   | [UD-Q](../domains/UD-Q.md) — Scientific Governance: Design Manual, SPEC, Ledgers and Validation Evidence Versus Code |
| Suggested Issue Template | Bug                                                                                                                  |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 3                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | None                                                                                                                 |
| Shares Files With        | None                                                                                                                 |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | New.                                                                                                                 |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Locations

- `src/shared/python/validation_pkg/validation_data.py`
- `tests/unit/physics/reference_bands.py`
- `tests/unit/physics/reference_shots_15443.json`
- `tests/unit/physics/test_reference_shots_15443.py`

## Problem

`validation_data.py` exports a table described as "Ground truth validation data … from published sources" and
labelled "PGA Tour average 2024, trackman.com". It gives no URL or access date, mixes values from different tables,
and disagrees with the repository's own sourced fixture. No model is validated against it.

## Evidence

| Club   | `validation_data.py` (ball speed, carry) | Sourced fixture (Trackman 2019 table) |
| ------ | ---------------------------------------- | ------------------------------------- |
| Driver | 174.36 mph, 282 yd (`:94-97`)            | 167 mph, 275 yd                       |
| 5-iron | 135 mph, 199 yd (`:122-125`)             | 132 mph, 194 yd                       |
| 7-iron | 123 mph, 176 yd (`:136-139`)             | 120 mph, 172 yd                       |
| PW     | 102 mph, 142 yd (`:150-153`)             | 102 mph, 136 yd                       |

Launch angles and spins for 5-iron, 7-iron and PW (12.1°/5361, 16.3°/7097, 24.2°/9304) are identical to the 2019
table, while speeds and carries are not. Comments mark several values as estimates ("~102 mph estimated",
"~105 ft typical"). The sourced fixture notes that the later Trackman averages "are published only as images and
are not used".

Usage: the only consumers are structural tests. `test_is_valid_carry` checks the band against multiples of the
table's own carry (`:839-841`).

## Why It Is Wrong

A table named ground truth with a named publisher and year should be traceable. This one is not, and it is
internally a blend. Its ±5 % band would accept or reject a model against numbers nobody can check.

## Impact

Low today because nothing gates on it. The risk is that it is picked up as the validation reference in place of the
sourced fixture.

## Fix Specification

1. Delete `PGA_TOUR_2024` and `AMATEUR_AVERAGES`, and make `get_validation_data_for_club` read
   `tests/unit/physics/reference_shots_15443.json` moved to a shared data location (for example
   `src/shared/python/validation_pkg/data/reference_shots.json`) with its `tour_table_source` block.
2. Keep `ValidationDataPoint` but add required `source_url`, `accessed` and `confidence` fields.
3. If amateur rows are wanted, add them only with a citable source; otherwise omit them.
4. Update `tests/unit/physics/reference_bands.py` and `test_reference_shots_15443.py` to the new path.
5. Follow the public-API deprecation rule: keep the two removed names importable for one release with a
   `DeprecationWarning`.

## Tests to Add

- Every row exposed by `validation_pkg` has a non-empty `source_url` and `accessed`.
- `validation_pkg` rows equal the fixture rows (one source of truth).

## Acceptance Criteria

- [ ] No ball-flight reference value in `src/` lacks a source URL and access date.
- [ ] One file holds the reference shots and both the package and the tests read it.

## Size and Dependencies

S. None.

---

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
