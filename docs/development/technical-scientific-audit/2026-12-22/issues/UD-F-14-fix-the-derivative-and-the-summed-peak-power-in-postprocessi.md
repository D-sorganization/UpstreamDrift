# UD-F-14: Fix the Derivative and the Summed Peak Power in `PostProcessingModule`

| Field                    | Value                                                                           |
| ------------------------ | ------------------------------------------------------------------------------- |
| Audit ID                 | `UD-F-14`                                                                       |
| Severity                 | Low                                                                             |
| Category                 | numerical-method                                                                |
| Auditor Confidence       | Confirmed-Reproduced                                                            |
| Independent Verification | Not independently re-verified                                                   |
| Domain                   | [UD-F](../domains/UD-F.md) — Simscape Multibody Models and MATLAB Analysis Code |
| Suggested Issue Template | Physics                                                                         |
| Suggested Labels         | `physics`, `needs-triage`                                                       |
| Size                     | S                                                                               |
| Suggested Assignee       | Low-level agent                                                                 |
| Wave                     | 3                                                                               |
| Depends On               | None                                                                            |
| Related                  | None                                                                            |
| Shares Files With        | None                                                                            |
| Owner Decision Needed    | No                                                                              |
| Prior Coverage           | none                                                                            |
| Baseline Commit          | `06eb3654b6e3`                                                                  |

## Locations

- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/functions/dataset_generator/PostProcessingModule.m` (lines 255, 255-257)

## Problem

Velocity is a forward difference with the last sample forced to 0, and `total_peak_power` adds each
joint's own maximum `|power|`, which occur at different times.

## Evidence

`PostProcessingModule.m:255`: `vx = [diff(x_data) ./ diff(time_data); 0];`

`:357-359`:

```matlab
                    peak_power = max(abs(power));
                    processed_trial.joint_data.(joint_name).peak_power = peak_power;
                    total_power = total_power + peak_power;
```

Numpy check on `x = 3t²`, `dt = 1 ms` (`../evidence/UD-F/repro_3d_formulas.py.txt`): last sample 0 vs true 12.0; interior bias
`a·dt/2`.

## Why It Is Wrong

A forward difference is first-order and time-shifted by half a step; the appended 0 is a false value at
the end of the record, which for a golf swing is near impact where speed is highest. The peak of a sum is
at most the sum of peaks; they are equal only if all joints peak together.

## Impact

Derived speed at the last sample is 0; exported feature `total_peak_power` overstates the simultaneous
peak. Any model trained on these features inherits both.

## Fix Specification

1. Replace the three difference lines with `gradient(x_data, time_data)` (central, one-sided at the ends).
2. Compute `total_power_series = sum of per-joint power series` and set
   `total_peak_power = max(abs(total_power_series))`. If the sum of individual peaks is wanted as well,
   export it under a distinct name `sum_of_joint_peak_powers`.

## Tests to Add

- MATLAB: quadratic position → last-sample velocity within 1 % of analytic.
- MATLAB: two joints with peaks at different times → `total_peak_power` < sum of peaks.

## Acceptance Criteria

- [ ] No appended zero in any derivative.
- [ ] Feature name matches its definition.

## Size and Dependencies

S.

## Reproduction Scripts

- [`repro_3d_formulas.py.txt`](../evidence/UD-F/repro_3d_formulas.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
