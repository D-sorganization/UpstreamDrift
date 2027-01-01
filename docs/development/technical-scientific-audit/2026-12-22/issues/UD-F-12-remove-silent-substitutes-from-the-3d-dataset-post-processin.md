# UD-F-12: Remove Silent Substitutes From the 3D Dataset Post-Processing Helpers

| Field                    | Value                                                                           |
| ------------------------ | ------------------------------------------------------------------------------- |
| Audit ID                 | `UD-F-12`                                                                       |
| Severity                 | Medium                                                                          |
| Category                 | implementation-bug                                                              |
| Auditor Confidence       | Confirmed-By-Reading                                                            |
| Independent Verification | Not independently re-verified                                                   |
| Domain                   | [UD-F](../domains/UD-F.md) — Simscape Multibody Models and MATLAB Analysis Code |
| Suggested Issue Template | Bug                                                                             |
| Suggested Labels         | `bug`, `needs-triage`                                                           |
| Size                     | M                                                                               |
| Suggested Assignee       | Low-level agent                                                                 |
| Wave                     | 2                                                                               |
| Depends On               | None                                                                            |
| Related                  | None                                                                            |
| Shares Files With        | None                                                                            |
| Owner Decision Needed    | No                                                                              |
| Prior Coverage           | none                                                                            |
| Baseline Commit          | `06eb3654b6e3`                                                                  |

## Locations

- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/functions/dataset_generator/calculateForceMoments.m` (lines 313-315)
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/functions/dataset_generator/calculateJointPowerWork.m` (lines 134)
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/functions/dataset_generator/extractFromCombinedSignalBus.m` (lines 100)
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/functions/dataset_generator/resampleDataToFrequency.m` (lines 66-69)
- `src/engines/simscape/force_channels.py` (lines 8)

## Problem

Several helpers replace missing or failed inputs with plausible defaults and carry on:

- `extractFromCombinedSignalBus.m` (used by `runSimulation.m` and `Dataset_GUI.m`): when a signal has no
  time vector, it invents one at 1 ms spacing.
- `resampleDataToFrequency.m` (same callers): any error returns the **original** table, so a dataset
  labelled with the requested rate can hold the native rate. Rotation-matrix elements are resampled
  linearly element by element, which does not keep the matrix orthonormal.
- `calculateForceMoments.m`: missing forces → zeros; missing joint position → zeros; missing centre of
  mass → zeros; missing rotation → identity. The "net moment" is a sum of `r × F` only (no joint couples).
- `calculateJointPowerWork.m`: treats joint-axis actuator torques as global-frame vectors; for two-axis
  joints multiplies a 3×3 rotation by a 2-vector (dimension error at run time); integrates with
  `cumtrapz(power) * mean(diff(time))` instead of `cumtrapz(time, power)`.

The last two files have no MATLAB caller, but `force_channels.py` cites them as its convention reference.

## Evidence

`extractFromCombinedSignalBus.m:100`:

```matlab
                        time_data = (0:size(signal_data.Values, 1)-1)' * 0.001; % Default 1ms sampling
```

`resampleDataToFrequency.m:66-69`:

```matlab
    catch ME
        fprintf('Error resampling data: %s\n', ME.message);
        fprintf('Returning original data\n');
        resampled_table = data_table;
```

`calculateForceMoments.m:313-315`:

```matlab
    warning('Rotation matrices not found for %s', joint_name);
    n_samples = length(sim_data.time);
    R_matrices = repmat(eye(3), [1, 1, n_samples]);
```

`calculateJointPowerWork.m:134` "% Assuming actuator torques are in global coordinates" and `:185`
`tau_global(i, :) = (R * tau_local(i, :)')';`.

## Why It Is Wrong

A moment computed with `r = 0` or `R = I` is a number, not a measurement. A fabricated time base changes
every derivative and integral downstream. `cumtrapz(y)*mean(dt)` equals `cumtrapz(t, y)` only for uniform
spacing; variable-step solver output is not uniform.

## Impact

Datasets can contain columns computed from substituted inputs, distinguishable from real data only by a
console warning that batch runs do not keep. The Python `force_channels.py` documentation points readers
to two MATLAB files whose torque-frame treatment is wrong.

## Fix Specification

1. `extractFromCombinedSignalBus.m:100,106`: skip the signal and add its name to a returned
   `skipped_signals` list (already the pattern for length mismatches); do not invent a time base.
2. `resampleDataToFrequency.m`: remove the outer `try/catch`; let errors propagate. Resample rotation
   matrices by converting to quaternions, interpolating with `slerp`, converting back; or exclude the
   `_I11…_I33` columns and state that in the dataset metadata. Write the achieved sample rate into
   `resampled_table.Properties.UserData`.
3. `calculateForceMoments.m` and `calculateJointPowerWork.m`: delete both files (no callers), and change
   the two references in `force_channels.py:8,104` to point to `extractFromCombinedSignalBus.m` (the code
   that actually defines the `I<row><col>` layout).
4. If either file is kept instead: every `zeros(...)`/`eye(3)` fallback becomes an `error`, hinge torques
   are multiplied by the hinge axis in the global frame, and work uses `cumtrapz(time, power)`.

## Tests to Add

- MATLAB: `extractFromCombinedSignalBus` on a bus with a time-less signal → signal absent from the table
  and named in `skipped_signals`.
- MATLAB: `resampleDataToFrequency` with a non-monotonic time column → error, not the input table.
- Python static test: no `.m` file under `dataset_generator/` contains `Default 1ms sampling`.

## Acceptance Criteria

- [ ] No fabricated time base, zero position, zero force or identity rotation is written to a dataset.
- [ ] A failed resample cannot return the unresampled table.
- [ ] `force_channels.py` cites a file that exists and defines the convention.

## Size and Dependencies

M. Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
