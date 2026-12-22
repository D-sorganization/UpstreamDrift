# UD-K-17: Parse C3D Point Units Explicitly Instead of by String Prefix

| Field                    | Value                                                                                               |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-17`                                                                                           |
| Severity                 | Low                                                                                                 |
| Category                 | units                                                                                               |
| Auditor Confidence       | Confirmed-By-Reading                                                                                |
| Independent Verification | Not independently re-verified                                                                       |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting |
| Suggested Issue Template | Physics                                                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                                                           |
| Size                     | S                                                                                                   |
| Suggested Assignee       | Low-level agent                                                                                     |
| Wave                     | 3                                                                                                   |
| Depends On               | None                                                                                                |
| Related                  | None                                                                                                |
| Shares Files With        | None                                                                                                |
| Owner Decision Needed    | No                                                                                                  |
| Prior Coverage           | none                                                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                                                      |

## Locations

- `src/shared/python/anthropometrics/pipeline.py` (lines 351-353)

## Problem

The marker loader decides the length scale from the first letters of the C3D `POINT:UNITS` string: anything starting with "m" but not "mm" is metres, everything else is millimetres. Centimetres and inches are therefore read as millimetres, and the spelled-out "millimeters" or "millimetres" is read as metres.

## Evidence

`pipeline.py:351-353`:

```python
    units_raw = params["POINT"]["UNITS"]["value"]
    units = str(units_raw[0]).strip().lower() if units_raw else "mm"
    scale = 1.0 if units.startswith("m") and not units.startswith("mm") else 1.0e-3
```

The same expression evaluated for common unit strings (`../evidence/UD-K/small_checks.py.txt`):

```
POINT:UNITS='m'            -> scale to metres = 1.0
POINT:UNITS='mm'           -> scale to metres = 0.001
POINT:UNITS='cm'           -> scale to metres = 0.001
POINT:UNITS='millimeters'  -> scale to metres = 1.0
POINT:UNITS='meters'       -> scale to metres = 1.0
POINT:UNITS='in'           -> scale to metres = 0.001
```

## Why It Is Wrong

Centimetre data come out 10 times too small, inch data 25.4 times too small, and "millimeters" data 1000 times too large. The function was not run against a real C3D file in this audit; the finding rests on the expression.

## Impact

`_estimate_mocap_lengths_safely` feeds the "Length (m)" table of the anthropometrics validation report (`pipeline.py:570-574`). The docstring says the values are informational and the regression estimator owns the canonical lengths, so the error reaches a report, not the model. A reviewer comparing mocap-derived lengths with estimated lengths would see nonsense for such files.

## Fix Specification

1. Add a module-level mapping `_C3D_UNIT_TO_M = {"m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0, "mm": 1e-3, "millimeter": 1e-3, "millimeters": 1e-3, "millimetre": 1e-3, "millimetres": 1e-3, "cm": 1e-2, "centimeter": 1e-2, "centimeters": 1e-2, "centimetre": 1e-2, "centimetres": 1e-2, "in": 0.0254, "inch": 0.0254, "inches": 0.0254}`.
2. Look the stripped, lower-cased string up in the mapping. For an empty string keep the C3D default of millimetres and log it at INFO. For an unknown string raise `ValueError(f"unsupported C3D POINT:UNITS {units!r}")`; `_estimate_mocap_lengths_safely` already catches `ValueError` and returns an empty mapping.
3. Check whether the readers under `anthropometrics/readers/` and `marker_mapping/` have a shared unit helper (`rg "POINT.*UNITS" src`); if so, use it instead of a second table.

## Tests to Add

- `tests/unit/anthropometrics/test_pipeline.py::test_c3d_unit_scale[units, expected]` — parametrised over the six strings above with expected 1.0, 1e-3, 1e-2, 1e-3, 1.0, 0.0254.
- `::test_unknown_c3d_units_yield_no_lengths` — units "furlong": the safe wrapper returns `{}` and logs a warning.

## Acceptance Criteria

- [ ] "cm", "in" and "millimeters" are scaled correctly.
- [ ] An unknown unit never produces lengths.

## Size and Dependencies

S (about 40 lines). Independent.

## Reproduction Scripts

- [`small_checks.py.txt`](../evidence/UD-K/small_checks.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
