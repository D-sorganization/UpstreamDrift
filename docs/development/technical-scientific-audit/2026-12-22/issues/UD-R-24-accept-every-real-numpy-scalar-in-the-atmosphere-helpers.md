# UD-R-24: Accept Every Real NumPy Scalar in the Atmosphere Helpers

| Field                    | Value                                                                       |
| ------------------------ | --------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-24`                                                                   |
| Severity                 | Low                                                                         |
| Category                 | implementation-bug                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                        |
| Independent Verification | Not independently re-verified                                               |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review |
| Suggested Issue Template | Bug                                                                         |
| Suggested Labels         | `bug`, `needs-triage`                                                       |
| Size                     | S                                                                           |
| Suggested Assignee       | Low-level agent                                                             |
| Wave                     | 3                                                                           |
| Depends On               | None                                                                        |
| Related                  | None                                                                        |
| Shares Files With        | `UD-A-10`, `UD-A-15`                                                        |
| Owner Decision Needed    | No                                                                          |
| Prior Coverage           | F-UD-041 (Low) — **still present**, unchanged                               |
| Baseline Commit          | `06eb3654b6e3`                                                              |

## Locations

- `src/engines/common/physics.py` (lines 79)
- `src/shared/python/physics/atmosphere.py` (lines 155-156, 84-85, 84-91)

## Problem

The input checks use `isinstance(x, (int, float))`. `np.float64` passes because it subclasses `float`;
`np.float32`, `np.float16` and every NumPy integer are rejected with "must be a real number", which is untrue.

## Evidence

`atmosphere.py:84-85`:

```python
    if not isinstance(altitude_m, (int, float)) or isinstance(altitude_m, bool):
        raise TypeError("altitude_m must be a real number")
```

`../evidence/UD-R/repro_f041.py.txt`:

```text
air_density(float64) -> 1.2132947704134638
air_density(float32) -> TypeError: altitude_m must be a real number
air_density(int64) -> TypeError: altitude_m must be a real number
cd_dimpled_sphere(float32) -> TypeError: reynolds must be a real number
```

## Why It Is Wrong

NumPy registers its floating and integer scalars with `numbers.Real` and `numbers.Integral`; they are real
numbers by Python's own definition.

## Impact

A caller indexing a `float32` or integer array crashes with a misleading message. No wrong number is produced.

## Fix Specification

1. Add to `atmosphere.py`:

   ```text
   def _require_real(value: object, name: str) -> float:
       if isinstance(value, bool) or not isinstance(value, numbers.Real):
           raise TypeError(f"{name} must be a real number")
       return float(value)
   ```

   `np.bool_` is not registered with `numbers.Real`, so it is rejected without importing NumPy.

2. Replace each check in the locations above by `altitude_m = _require_real(altitude_m, "altitude_m")` and so on.
   Keep `None` allowed for `pressure_pa`, and keep the message "pressure_pa must be a real number or None".
3. Make the same change at `src/engines/common/physics.py:79`.

## Tests to Add

In `tests/unit/physics/test_atmosphere_3504.py`: `test_numpy_scalars_accepted`, parametrised over `np.float16`,
`np.float32`, `np.int64` and `np.uint16` for `air_density` (altitude 100) and `cd_dimpled_sphere` (Reynolds 50000), result
equal to the call with `float(value)`;
`test_bools_rejected` for `True` and `np.bool_(True)`.

## Acceptance Criteria

- [ ] `repro_f041.py` prints numbers on every line.
- [ ] Strings, booleans and `None` still raise `TypeError`.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`repro_f041.py.txt`](../evidence/UD-R/repro_f041.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
