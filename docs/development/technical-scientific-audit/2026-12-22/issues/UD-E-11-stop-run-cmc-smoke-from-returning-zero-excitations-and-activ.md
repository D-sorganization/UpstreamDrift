# UD-E-11: Stop `run_cmc_smoke` From Returning Zero Excitations and Activations as CMC Results

| Field                    | Value                                                               |
| ------------------------ | ------------------------------------------------------------------- |
| Audit ID                 | `UD-E-11`                                                           |
| Severity                 | Medium                                                              |
| Category                 | implementation-bug                                                  |
| Auditor Confidence       | Confirmed-By-Reading                                                |
| Independent Verification | Not independently re-verified                                       |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models |
| Suggested Issue Template | Bug                                                                 |
| Suggested Labels         | `bug`, `needs-triage`                                               |
| Size                     | S                                                                   |
| Suggested Assignee       | Low-level agent                                                     |
| Wave                     | 2                                                                   |
| Depends On               | None                                                                |
| Related                  | None                                                                |
| Shares Files With        | `UD-E-04`, `UD-E-16`                                                |
| Owner Decision Needed    | No                                                                  |
| Prior Coverage           | none                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                      |

## Locations

- `src/engines/physics_engines/opensim/python/muscle_analysis.py` (lines 878-961)
- `tests/opensim/test_muscle_cmc.py` (lines 281-306, 298-304)

## Problem

`run_cmc_smoke` runs `CMCTool`, reads only the force storage, and fills the `excitations` and `activations`
fields of the returned `CMCResult` with zeros. Its documented postcondition and its acceptance test require
only that the arrays have the right shape and are finite, which an all-zero array satisfies. Force columns
are assigned to muscles by position (`first n_muscles columns`), not by label.

## Evidence

`muscle_analysis.py:947-951`:

```
        for j in range(min(data.getSize(), n_muscles)):
            forces[i, j] = float(data.get(j))

    excitations = np.zeros_like(forces)  # pragma: no cover — integration only
    activations = np.zeros_like(forces)
```

`tests/opensim/test_muscle_cmc.py:298-304`:

```
    assert result.excitations.shape == (n_time, RAJAGOPAL2015_MUSCLE_COUNT)
    assert result.activations.shape == (n_time, RAJAGOPAL2015_MUSCLE_COUNT)
    assert result.forces.shape == (n_time, RAJAGOPAL2015_MUSCLE_COUNT)
    assert np.all(np.isfinite(result.time))
    assert np.all(np.isfinite(result.excitations))
    assert np.all(np.isfinite(result.activations))
    assert np.all(np.isfinite(result.forces))
```

No run was possible: the function needs the Rajagopal model and a mocap kinematics fixture that are not in
the checkout (the test is gated on `requires_mocap_fixtures`). The zero fill is unconditional in the source.
`grep -rn run_cmc_smoke src scripts` shows no caller outside the module and its test.

## Why It Is Wrong

Computed Muscle Control produces excitations (controls) and activations (states); returning zeros in fields
with those names presents placeholder data as a computed result. A force storage also contains reserve and
residual actuators, so positional mapping is only correct if all muscles precede every other actuator in
the force set.

## Impact

Anything that consumes `CMCResult.excitations` or `.activations` receives zeros that pass the function's own
contract. Today the blast radius is small (no production caller), which is why this is Medium and not High.

## Fix Specification

1. Read the real outputs. After `tool.run()`, CMC writes `<results_dir>/<name>_controls.sto` (excitations)
   and `<name>_states.sto` (states, including `/forceset/<muscle>/activation`). Set an explicit
   `tool.setResultsDir(tmp_dir)` and `tool.setName("cmc_smoke")`, then load both with
   `opensim.TimeSeriesTable` and select columns **by muscle name** (`<muscle>` in the controls table,
   `/forceset/<muscle>/activation` in the states table). Resample onto the force-storage time base with
   `np.interp` if the row counts differ.
2. Map forces by label as well: `storage.getColumnLabels()` and pick the column whose label equals the muscle
   name; raise `TrajectorySchemaError` if a muscle has no column.
3. If either table or any column is missing, raise `RuntimeError` naming it. Never fill with zeros.
4. Extend the documented postcondition: "excitations and activations lie in [0, 1] and are not identically zero
   over the window".

## Tests to Add

- In `tests/opensim/test_muscle_cmc.py`:
  - `test_cmc_smoke_outputs_are_not_placeholders` (same gating as the existing integration test): `result.activations.max() > 0.01`, all values in `[0, 1]`, and `result.excitations` not identically zero.
  - `test_cmc_result_columns_follow_labels` (no OpenSim): feed a stub storage whose labels are permuted relative to the muscle order and assert the mapping follows labels.

## Acceptance Criteria

- [ ] `grep -n "np.zeros_like(forces)" muscle_analysis.py` returns nothing.
- [ ] The integration test fails if excitations or activations are all zero.

## Size and Dependencies

S–M. Independent. Needs the mocap fixture to run the integration test; if it is unavailable in CI, record that in the deferred-validation catalog rather than weakening the assertion.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
