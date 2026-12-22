# UD-F-04: Rewrite or Remove the 3D Granular Work/Power/Impulse Function

| Field                    | Value                                                                           |
| ------------------------ | ------------------------------------------------------------------------------- |
| Audit ID                 | `UD-F-04`                                                                       |
| Severity                 | Medium                                                                          |
| Category                 | implementation-bug                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                            |
| Independent Verification | Partially confirmed by independent verifier (see Verification Notes)            |
| Domain                   | [UD-F](../domains/UD-F.md) — Simscape Multibody Models and MATLAB Analysis Code |
| Suggested Issue Template | Bug                                                                             |
| Suggested Labels         | `bug`, `needs-triage`                                                           |
| Size                     | M                                                                               |
| Suggested Assignee       | Senior agent or interactive session                                             |
| Wave                     | 2                                                                               |
| Depends On               | `UD-F-13`                                                                       |
| Related                  | None                                                                            |
| Shares Files With        | `UD-F-09`                                                                       |
| Owner Decision Needed    | No                                                                              |
| Prior Coverage           | none                                                                            |
| Baseline Commit          | `06eb3654b6e3`                                                                  |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

All the coding defects are present: `isfield` applied to tables (always false), a two-argument call to a three-argument work function, column names that the data does not contain, and options without defaults. The reach is narrower than stated. `PostProcessingModule.processTrialData` copies only named fields and never passes `ZTCFQ` or `DELTAQ`, so that branch cannot be reached through folder processing. The call in `Dataset_GUI.m` sits inside a `try/catch` that only warns, so the dataset is still written, without the extra columns. The function therefore fails instead of returning wrong numbers, and the bad work call runs only when `calculate_work` is switched on (default off). That is a broken optional feature, so Medium. Judged by reading; MATLAB was not available.

## Locations

- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/functions/calculateWorkAndImpulse3D.m`
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/functions/dataset_generator/calculateWorkPowerAndGranularAngularImpulse3D.m` (lines 59-66, 60-66)
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/model/mdl_reference/GolfSwing3D_Kinetic.mdl`
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/tests/dataset_generator/test_granular_angular_impulse.m` (lines 14-15)

## Problem

This is the function `PostProcessingModule.calculateWorkAndPowerEnhanced` calls when `ZTCFQ`/`DELTAQ` are
present. It has five independent defects, any one of which stops it or makes its output meaningless:

1. `isfield(ZTCFQ,'Time')` is used on a table. `isfield` returns false for tables, so the function always
   reaches `error('Time column not found in input tables')`. All later column checks have the same flaw.
2. Every "total" is defined as proximal plus distal with `distal = -proximal`, so `*_Power_Total`,
   work totals and impulse totals are identically zero.
3. `calculateWork(power_data, time_data)` is called with two arguments; the function takes three.
4. The joint set is hip/knee/ankle/shoulder/elbow/wrist with columns like `Knee_Torque_X`. The model has
   no knees or ankles and the dataset columns are `<Group>Logs_<Signal>_<n>`.
5. `options.calculate_hip_calculations` (and knee, ankle) are read but never defaulted, so the default
   option set errors in the linear-impulse branch.

## Evidence

`calculateWorkPowerAndGranularAngularImpulse3D.m:59-66`:

```matlab
    % Extract time data
    if isfield(ZTCFQ, 'Time')
        time_data = ZTCFQ.Time;
    elseif isfield(DELTAQ, 'Time')
        time_data = DELTAQ.Time;
    else
        error('Time column not found in input tables');
    end
```

`:247` and `:387-391`:

```matlab
        torque_data.distal = -torque_data.proximal; % Equal and opposite
```

```matlab
        % Distal power (equal and opposite)
        power_data.distal = -power_data.proximal;

        % Total power
        power_data.total = power_data.proximal + power_data.distal;
```

`:197` calls `calculateWork(power_data, time_data)`; `:399` declares
`function work_data = calculateWork(torque_data, angular_velocity_data, time_data)`.

Numpy check (`../evidence/UD-F/repro_3d_formulas.py.txt`):
`granular: max|Power_Total| = 0.0e+00 with max|Power_Proximal| = 7.500  (total is identically zero)`.

The MATLAB tests for this function (`tests/dataset_generator/test_granular_angular_impulse.m:14-15`) build
`ZTCFQ = table(); ZTCFQ.Time = time_data;` — a table — so they would hit defect 1 on the first call.

## Why It Is Wrong

MATLAB documents `isfield` as returning false when the first input is not a structure array; table
variables must be tested with `ismember(name, T.Properties.VariableNames)`. Joint power is `τ·ω_rel` with
`ω_rel` the relative angular velocity of the two segments; the power on the proximal and distal segments is
`−τ·ω_prox` and `+τ·ω_dist`, which do not cancel. Using one `ω` for both ends ("Same angular velocity",
line 254) forces the sum to zero.

## Impact

Any post-processing run that supplies `ZTCFQ`/`DELTAQ` errors out; if defect 1 were patched alone, the
exported `*_Total` columns would be all zeros and look like data. The GUI path has the same call.

## Fix Specification

1. Decide whether this function is needed. `calculateWorkAndImpulse3D.m` already computes work and impulse
   correctly for the real column names. If nothing else is required, delete this function, its two tests,
   and the two call sites, and route `PostProcessingModule` to `calculateWorkAndImpulse3D`.
2. If it is kept: replace every `isfield(<table>, name)` with a local helper
   `hasVar = @(T,n) ismember(n, T.Properties.VariableNames)`.
3. Replace the joint list with the model's joints and real column names taken from
   `mdl_reference/GolfSwing3D_Kinetic.mdl` (for example `LSLogs_…`, `LELogs_…`); remove knee and ankle.
4. Compute joint power as `τ · (ω_distal − ω_proximal)` using the two segments' global angular velocities;
   report proximal and distal segment powers separately; remove every `total = proximal + distal`.
5. Fix the `calculateWork` call to pass power and time, and integrate with `cumtrapz(time, power)`.
6. Default the three missing option fields or delete them with the branch.
7. Store impulses as time series (`cumtrapz`) rather than broadcasting a scalar into a column.

Do not wrap the body in a `try/catch` that returns the inputs unchanged.

## Tests to Add

- MATLAB: single hinge, constant torque 10 N·m, proximal at rest, distal at 2 rad/s for 1 s → joint work
  20 J, not 0. Input must be a `table`.
- Python (no MATLAB): static check that no `.m` file under `dataset_generator/` calls `isfield(` on a
  variable named `ZTCFQ`, `DELTAQ`, `BASEQ` or `*_table`.

## Acceptance Criteria

- [ ] Function runs on `table` inputs without error, or is removed together with its callers.
- [ ] No output column is identically zero for non-zero inputs.
- [ ] No knee/ankle names remain.

## Size and Dependencies

M (S if removed). Depends on UD-F-13 for the MATLAB test to ever execute.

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
